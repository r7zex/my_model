"""Estimate the incremental effect of repeat and paired impressions."""

import gc
import time

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier

from model.config import ALLOW_INTRADAY_BATCH, SALTS, SEED
from preprocessing.dataset import add_cols_checked
from preprocessing.features.core import (
    BASE_CTX_FAST,
    build_fast_ctx_only,
    filter_pos_searches,
)
from preprocessing.features.dynamics import (
    DYN_BATCH_COLS,
    DYN_V2_COLS,
    PAST_DT_COLS,
    add_logit_and_interval_features,
    add_past_median_interval,
    compute_intraday_pctr_features,
)
from preprocessing.features.pairs import build_pair_context
from preprocessing.features.sessions import F1_BATCH_COLS, add_query_item_history


def _log_odds(prob: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def predict_increment(
    X_tr_full,
    X_tr_base,
    y_tr_bin,
    sw_tr,
    X_ev_full,
    X_ev_base,
    num_leaves: int,
    n_est: int,
    cb_it: int,
    seed: int,
    device: str,
) -> np.ndarray:

    # Subtract a context-only model from each full model on the logit scale.
    p_lgb = dict(
        objective="binary",
        n_estimators=n_est,
        learning_rate=0.04,
        num_leaves=num_leaves,
        min_child_samples=85,
        colsample_bytree=0.75,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    m_lf = lgb.LGBMClassifier(**p_lgb).fit(X_tr_full, y_tr_bin, sample_weight=sw_tr)
    m_lb = lgb.LGBMClassifier(**p_lgb).fit(X_tr_base, y_tr_bin, sample_weight=sw_tr)
    d_lgb = np.asarray(
        m_lf.predict(X_ev_full, raw_score=True)
        - m_lb.predict(X_ev_base, raw_score=True),
        dtype=np.float64,
    )
    del m_lf, m_lb

    p_cb = dict(
        loss_function="Logloss",
        iterations=cb_it,
        learning_rate=0.05,
        depth=5,
        l2_leaf_reg=8.0,
        task_type=device.upper(),
        random_seed=seed + 7,
        logging_level="Silent",
        allow_writing_files=False,
    )
    m_cf = CatBoostClassifier(**p_cb).fit(X_tr_full, y_tr_bin, sample_weight=sw_tr)
    m_cb = CatBoostClassifier(**p_cb).fit(X_tr_base, y_tr_bin, sample_weight=sw_tr)
    d_cb = np.asarray(
        m_cf.predict(X_ev_full, prediction_type="RawFormulaVal")
        - m_cb.predict(X_ev_base, prediction_type="RawFormulaVal"),
        dtype=np.float64,
    )
    del m_cf, m_cb

    p_x = dict(
        objective="binary:logistic",
        n_estimators=n_est,
        learning_rate=0.04,
        max_depth=4,
        min_child_weight=50.0,
        colsample_bytree=0.75,
        subsample=0.8,
        reg_lambda=6.0,
        tree_method="hist",
        device="cuda" if device == "gpu" else "cpu",
        random_state=seed + 13,
        n_jobs=-1,
    )
    m_xf = xgb.XGBClassifier(**p_x).fit(X_tr_full, y_tr_bin, sample_weight=sw_tr)
    m_xb = xgb.XGBClassifier(**p_x).fit(X_tr_base, y_tr_bin, sample_weight=sw_tr)
    d_xgb = _log_odds(m_xf.predict_proba(X_ev_full)[:, 1]) - _log_odds(
        m_xb.predict_proba(X_ev_base)[:, 1]
    )
    del m_xf, m_xb

    return np.clip(0.40 * d_lgb + 0.35 * d_cb + 0.25 * d_xgb, -4.0, 4.0)


def train_specialists(train_df, te_ord, device):
    keys = te_ord[["search_id", "item_id"]]
    tr_pos_raw = filter_pos_searches(train_df)
    tr_pos_5d = build_fast_ctx_only(tr_pos_raw, is_test=False)
    tr_pos_5d["target"] = tr_pos_raw["target"].to_numpy(dtype=np.float32)
    del tr_pos_raw

    te_rep_fe = build_fast_ctx_only(te_ord, is_test=True)
    add_cols_checked(
        te_rep_fe,
        compute_intraday_pctr_features(
            te_ord, n_buckets=1, allow_batch=ALLOW_INTRADAY_BATCH
        ),
        DYN_BATCH_COLS,
    )
    add_logit_and_interval_features(te_ord, te_rep_fe, n_buckets=1)

    rp_te_tbl = build_pair_context(te_ord, n_buckets=1)
    RP_COLS_V2 = [c for c in rp_te_tbl.columns if c not in ["search_id", "item_id"]]
    te_rp = te_rep_fe[["search_id", "item_id"] + BASE_CTX_FAST].merge(
        rp_te_tbl, on=["search_id", "item_id"], how="left", sort=False
    )
    has_repeat = te_rep_fe["item_day_cnt"].fillna(1).to_numpy() >= 2
    has_pair = te_rp["rp_matches_max"].notna().to_numpy()

    d_rep_te_sum = np.zeros(len(keys), dtype=np.float64)
    d_pair_te_sum = np.zeros(len(keys), dtype=np.float64)

    for s_i, salt in enumerate(SALTS):
        ts = time.time()
        tr_rep_s = tr_pos_5d.copy()
        te_rep_s = te_rep_fe.copy()
        add_cols_checked(
            tr_rep_s,
            compute_intraday_pctr_features(
                train_df, n_buckets=3, allow_batch=ALLOW_INTRADAY_BATCH, salt_tag=salt
            ),
            DYN_BATCH_COLS,
        )
        add_logit_and_interval_features(train_df, tr_rep_s, n_buckets=3, salt_tag=salt)
        add_past_median_interval(
            train_df,
            tr_rep_s,
            eval_full=te_ord,
            ev_fe=te_rep_s,
            n_buckets_tr=3,
            n_buckets_eval=1,
            salt_tag=salt,
        )
        add_query_item_history(
            train_df,
            tr_rep_s,
            eval_full=te_ord,
            ev_fe=te_rep_s,
            n_buckets_tr=3,
            n_buckets_eval=1,
            allow_batch=ALLOW_INTRADAY_BATCH,
            salt_tag=salt,
        )

        rep_cols = [
            c
            for c in (DYN_BATCH_COLS + DYN_V2_COLS + PAST_DT_COLS + F1_BATCH_COLS)
            if c in tr_rep_s.columns and c in te_rep_s.columns
        ]

        mr_tr = tr_rep_s["item_day_cnt"].fillna(1).to_numpy() >= 2
        y_r_tr = tr_rep_s.loc[mr_tr, "target"].to_numpy()
        d_r_tr = tr_rep_s.loc[mr_tr, "day"].to_numpy()
        sw_r = (
            np.where(y_r_tr == 3, 2.5, 1.0) * np.where(d_r_tr >= 3, 2.0, 1.0)
        ).astype(np.float32)

        d_rep_te_sum[has_repeat] += predict_increment(
            tr_rep_s.loc[mr_tr, BASE_CTX_FAST + rep_cols].to_numpy(np.float32),
            tr_rep_s.loc[mr_tr, BASE_CTX_FAST].to_numpy(np.float32),
            (y_r_tr > 0).astype(np.int8),
            sw_r,
            te_rep_s.loc[has_repeat, BASE_CTX_FAST + rep_cols].to_numpy(np.float32),
            te_rep_s.loc[has_repeat, BASE_CTX_FAST].to_numpy(np.float32),
            num_leaves=21,
            n_est=220,
            cb_it=500,
            device=device,
            seed=SEED + 300 + 30 * s_i,
        )
        del tr_rep_s, te_rep_s

        rp_tr_s = build_pair_context(train_df, n_buckets=3, salt_tag=salt)
        tr_rp_s = tr_pos_5d.merge(rp_tr_s, on=["search_id", "item_id"], how="inner")
        y_p_tr = tr_rp_s["target"].to_numpy()
        d_p_tr = tr_rp_s["day"].to_numpy()
        sw_p = (
            np.where(y_p_tr == 3, 2.5, 1.0) * np.where(d_p_tr >= 3, 2.0, 1.0)
        ).astype(np.float32)

        d_pair_te_sum[has_pair] += predict_increment(
            tr_rp_s[BASE_CTX_FAST + RP_COLS_V2].to_numpy(np.float32),
            tr_rp_s[BASE_CTX_FAST].to_numpy(np.float32),
            (y_p_tr > 0).astype(np.int8),
            sw_p,
            te_rp.loc[has_pair, BASE_CTX_FAST + RP_COLS_V2].to_numpy(np.float32),
            te_rp.loc[has_pair, BASE_CTX_FAST].to_numpy(np.float32),
            num_leaves=17,
            n_est=210,
            cb_it=480,
            device=device,
            seed=SEED + 400 + 30 * s_i,
        )
        del rp_tr_s, tr_rp_s
        gc.collect()
        print(
            f"  [Specialist partition {s_i + 1}/3 ({salt})] finished in {time.time() - ts:.1f}s"
        )

    repeat_delta = d_rep_te_sum / len(SALTS)
    pair_delta = d_pair_te_sum / len(SALTS)

    return repeat_delta, pair_delta, has_repeat, has_pair
