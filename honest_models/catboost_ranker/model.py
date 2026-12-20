"""Compact CatBoost QuerySoftMax ranker."""

import numpy as np
from catboost import CatBoostRanker, Pool

from model.config import SEED


def fit(features, target, group_sizes, device):
    group_ids = np.repeat(np.arange(len(group_sizes)), group_sizes)
    return CatBoostRanker(
        loss_function="QuerySoftMax",
        iterations=950,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=6.0,
        task_type=device.upper(),
        random_seed=SEED + 5,
        logging_level="Silent",
        allow_writing_files=False,
    ).fit(Pool(features, target, group_id=group_ids))


def predict(model, candidates, features):
    return model.predict(features)
