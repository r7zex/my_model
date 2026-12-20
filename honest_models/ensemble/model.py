"""Equal-weight blend of CatBoost and focal LightGBM on the same features."""

import lightgbm as lgb

from honest_models.catboost_ranker import model as catboost_ranker
from model.blend import znorm_by_search
from model.config import SEED
from model.ensemble import make_focal_dcg_hit_objective


def fit(features, target, group_sizes, device):
    catboost = catboost_ranker.fit(features, target, group_sizes, device)
    lightgbm = lgb.train(
        {
            "objective": make_focal_dcg_hit_objective(target, group_sizes),
            "metric": "None",
            "learning_rate": 0.04,
            "num_leaves": 31,
            "min_data_in_leaf": 180,
            "feature_fraction": 0.75,
            "bagging_fraction": 0.80,
            "bagging_freq": 1,
            "lambda_l1": 0.5,
            "lambda_l2": 8.0,
            "seed": SEED + 500,
            "n_jobs": -1,
            "verbose": -1,
        },
        lgb.Dataset(features, label=target),
        num_boost_round=300,
    )
    return catboost, lightgbm


def predict(models, candidates, features):
    catboost, lightgbm = models
    catboost_scores = znorm_by_search(candidates, catboost.predict(features))
    lightgbm_scores = znorm_by_search(
        candidates, lightgbm.predict(features, raw_score=True)
    )
    return 0.5 * (catboost_scores + lightgbm_scores)
