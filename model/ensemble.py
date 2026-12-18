"""Six ranking signals averaged over three partitions."""

import gc
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRanker, Pool

from model.blend import combine_base, znorm_by_search
from model.config import (
    FEATURES,
    META_KEYS,
    RANKER_PARAMS,
    SALTS,
    SEED,
)
from preprocessing.pipeline import (
    build_features,
    refresh_partition_features,
)


def make_focal_dcg_hit_objective(
    y_train: np.ndarray,
    group_sizes: np.ndarray,
    dcg_share: float = 0.70,
    beta_hit: float = 1.0,
    gamma_focal: float = 1.5,
    tau: float = 0.85,
):
    # Give each search equal mass and discount its ideal top ten.
    g_sz = np.asarray(group_sizes, dtype=np.int64)
    starts = np.r_[0, np.cumsum(g_sz)[:-1]].astype(np.int64)
    gid = np.repeat(np.arange(len(g_sz), dtype=np.int64), g_sz)
    rk_in_g = np.arange(len(y_train), dtype=np.int64) - np.repeat(starts, g_sz)

    y64 = np.asarray(y_train, dtype=np.float64)
    is_pos = (y64 > 0.0).astype(np.float64)

    q_unit = y64 / np.maximum(np.bincount(gid, weights=y64)[gid], 1e-12)

    ord_ideal = np.lexsort((-y64, gid))
    disc_ideal = np.where(rk_in_g < 10, 1.0 / np.log2(rk_in_g + 2.0), 0.0)
    c_ideal = np.zeros_like(y64)
    c_ideal[ord_ideal] = y64[ord_ideal] * disc_ideal
    q_idcg10 = c_ideal / np.maximum(np.bincount(gid, weights=c_ideal)[gid], 1e-12)

    q_dcg = dcg_share * q_idcg10 + (1.0 - dcg_share) * q_unit

    def focal_dcg_hit_obj(preds: np.ndarray, train_data):
        s = preds / tau
        mx = np.maximum.reduceat(s, starts)[gid]
        e = np.exp((s - mx).clip(-25.0, 0.0))
        p = e / (np.bincount(gid, weights=e)[gid] + 1e-12)

        p_pos_sum = np.maximum(np.bincount(gid, weights=p * is_pos)[gid], 1e-12)
        q_self = (p * is_pos) / p_pos_sum

        # Increase pressure on searches where positives get little probability.
        focal_w = beta_hit * ((1.0 - np.clip(p_pos_sum, 0.0, 1.0)) ** gamma_focal)

        grad = ((p - q_dcg) + focal_w * (p - q_self)) / tau
        hess = ((1.0 + focal_w) * p * (1.0 - p)) / (tau * tau) + 1e-6
        return grad, hess

    return focal_dcg_hit_obj


def fit_rankers(
    X_tr, y_tr, g_tr, qid_tr, X_ev, pool_ev, scale_it: float, seed: int, device: str
) -> dict:
    preds = {}

    own_obj = make_focal_dcg_hit_objective(
        y_tr, g_tr, dcg_share=0.70, beta_hit=1.0, gamma_focal=1.5, tau=0.85
    )
    ds_tr = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
    m = lgb.train(
        {
            "objective": own_obj,
            "metric": "None",
            "learning_rate": 0.035,
            "num_leaves": 31,
            "min_data_in_leaf": 180,
            "feature_fraction": 0.68,
            "bagging_fraction": 0.80,
            "bagging_freq": 1,
            "lambda_l1": 0.5,
            "lambda_l2": 8.0,
            "seed": seed + 11,
            "n_jobs": -1,
            "verbose": -1,
        },
        ds_tr,
        num_boost_round=int(round(340 * scale_it)),
    )
    preds["lgb_focal_own"] = m.predict(X_ev, raw_score=True)
    del m, ds_tr

    p_x = RANKER_PARAMS["lgb_xendcg"]
    m = lgb.LGBMRanker(
        objective="rank_xendcg",
        metric="ndcg",
        label_gain=[0, 1, 2, 3],
        n_estimators=int(round(320 * scale_it)),
        subsample_freq=1,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
        **p_x,
    ).fit(X_tr, y_tr.astype(np.int32), group=g_tr)
    preds["lgb_xendcg"] = m.predict(X_ev)
    del m

    pq = Pool(X_tr, y_tr, group_id=qid_tr)
    m = CatBoostRanker(
        loss_function="QuerySoftMax",
        iterations=int(round(1050 * scale_it)),
        learning_rate=0.045,
        depth=6,
        l2_leaf_reg=6.0,
        task_type=device.upper(),
        random_seed=seed + 2,
        logging_level="Silent",
        allow_writing_files=False,
    ).fit(pq)
    preds["cb_qsm_3s"] = m.predict(pool_ev)
    del m, pq

    py = Pool(X_tr, y_tr / 3.0, group_id=qid_tr)
    m = CatBoostRanker(
        loss_function="YetiRank",
        iterations=int(round(1600 * scale_it)),
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=6.0,
        bootstrap_type="Bernoulli",
        subsample=0.8,
        task_type=device.upper(),
        random_seed=seed + 3,
        logging_level="Silent",
        allow_writing_files=False,
    ).fit(py)
    preds["cb_yeti"] = m.predict(pool_ev)
    del m, py

    p_xgb = RANKER_PARAMS["xgb_ndcg"]
    m = xgb.XGBRanker(
        objective="rank:ndcg",
        eval_metric="ndcg@10",
        ndcg_exp_gain=False,
        n_estimators=int(round(280 * scale_it)),
        tree_method="hist",
        device="cuda" if device == "gpu" else "cpu",
        random_state=seed + 4,
        n_jobs=-1,
        **p_xgb,
    ).fit(X_tr, y_tr, qid=qid_tr)
    preds["xgb_ndcg"] = m.predict(X_ev)
    del m

    m1 = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=int(round(340 * scale_it)),
        learning_rate=0.035,
        num_leaves=47,
        min_child_samples=150,
        colsample_bytree=0.65,
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=1.5,
        reg_lambda=8.0,
        random_state=seed + 21,
        n_jobs=-1,
        verbose=-1,
    ).fit(X_tr, (y_tr >= 1).astype(np.int8))
    p1 = m1.predict_proba(X_ev)[:, 1]
    del m1

    m3 = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=int(round(280 * scale_it)),
        learning_rate=0.025,
        num_leaves=31,
        min_child_samples=180,
        colsample_bytree=0.65,
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=2.0,
        reg_lambda=12.0,
        random_state=seed + 22,
        n_jobs=-1,
        verbose=-1,
    ).fit(X_tr, (y_tr == 3).astype(np.int8))
    p3 = m3.predict_proba(X_ev)[:, 1]
    del m3

    preds["lgb_egain"] = p1 + 2.0 * p3
    gc.collect()
    return preds


def train_base(train_df, test_df, device):

    train_features, test_features, vec_c_5d = build_features(
        train_df,
        test_df,
        n_buckets_tr=3,
        n_buckets_eval=1,
        eval_pos_only=False,
        is_test_eval=True,
    )

    y_5d = train_features["target"].to_numpy(dtype=np.float32)
    g_5d = (
        train_features.groupby("search_id", sort=False).size().to_numpy(dtype=np.int64)
    )
    qid_5d = pd.factorize(train_features["search_id"], sort=False)[0].astype(np.int32)

    X_te = test_features[FEATURES].to_numpy(dtype=np.float32)
    qid_te = pd.factorize(test_features["search_id"], sort=False)[0].astype(np.int32)
    pool_te = Pool(X_te, group_id=qid_te)
    te_ref = test_features[["search_id", "item_id"]].reset_index(drop=True)

    agg_z_te = {k: np.zeros(len(test_features), dtype=np.float64) for k in META_KEYS}

    for s_i, salt in enumerate(SALTS):
        ts = time.time()
        if s_i > 0:
            refresh_partition_features(train_df, train_features, vec_c_5d, salt)
        X_5d = train_features[FEATURES].to_numpy(dtype=np.float32)
        p_fold = fit_rankers(
            X_5d,
            y_5d,
            g_5d,
            qid_5d,
            X_te,
            pool_te,
            scale_it=1.30,
            device=device,
            seed=SEED + 200 * s_i,
        )
        for k in META_KEYS:
            agg_z_te[k] += znorm_by_search(te_ref, p_fold[k])
        del X_5d, p_fold
        gc.collect()
        print(
            f"  [Base partition {s_i + 1}/3 ({salt})] finished in {time.time() - ts:.1f}s"
        )

    te_preds = {k: agg_z_te[k] / len(SALTS) for k in META_KEYS}

    return te_ref, combine_base(te_ref, te_preds)
