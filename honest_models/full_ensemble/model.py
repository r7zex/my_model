"""Fit the original base ranking ensemble on request-time features."""

import numpy as np
from catboost import Pool

from honest_models.full_ensemble.features import REQUEST_FEATURES, build_feature_pair
from model.blend import combine_base
from model.config import SEED
from model.ensemble import fit_rankers


def fit_predict(train, candidates, device):
    print(f"Building {len(REQUEST_FEATURES)} request-time features", flush=True)
    train_features, eval_features = build_feature_pair(train, candidates)
    y = train_features["target"].to_numpy(dtype=np.float32)
    groups = train_features.groupby("search_id", sort=False).size().to_numpy(np.int64)
    group_id = np.repeat(np.arange(len(groups), dtype=np.int32), groups)
    x_train = train_features[list(REQUEST_FEATURES)].to_numpy(dtype=np.float32)
    x_eval = eval_features.to_numpy(dtype=np.float32)
    del train_features, eval_features

    print(f"Fitting the base ensemble on {len(groups):,} searches", flush=True)
    predictions = fit_rankers(
        x_train,
        y,
        groups,
        group_id,
        x_eval,
        Pool(x_eval),
        scale_it=1.30,
        seed=SEED,
        device=device,
    )
    return combine_base(candidates, predictions)
