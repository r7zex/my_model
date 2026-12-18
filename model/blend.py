"""Within-search normalization and adaptive corrections."""

import numpy as np
import pandas as pd

from model.config import META_KEYS


def znorm_by_search(df_ref: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    s = pd.Series(scores, index=df_ref.index, dtype=np.float64)
    g = s.groupby(df_ref["search_id"])
    return (
        (s - g.transform("mean")) / (g.transform("std").fillna(0.0) + 1e-6)
    ).to_numpy()


REPEAT_ONLY_WEIGHT, REPEAT_IN_PAIR_WEIGHT, PAIR_WEIGHT = 1.30, 0.50, 2.20


def combine_base(keys, predictions):
    scores = [znorm_by_search(keys, predictions[k]) for k in META_KEYS]
    return znorm_by_search(keys, np.mean(scores, axis=0))


def blend(keys, base_scores, repeat_delta, pair_delta, has_repeat, has_pair):
    repeat_std = float(repeat_delta[has_repeat].std()) if has_repeat.any() else 0.0
    pair_std = float(pair_delta[has_pair].std()) if has_pair.any() else 0.0
    repeat_scale = min(1.0, 0.42 / max(repeat_std, 1e-6))
    pair_scale = min(1.0, 0.72 / max(pair_std, 1e-6))
    repeat_only_weight = REPEAT_ONLY_WEIGHT * repeat_scale
    repeat_in_pair_weight = REPEAT_IN_PAIR_WEIGHT * repeat_scale
    pair_weight = PAIR_WEIGHT * pair_scale

    repeat_only = np.where(has_pair, 0.0, repeat_delta)
    repeat_in_pair = np.where(has_pair, repeat_delta, 0.0)
    scores = znorm_by_search(
        keys,
        base_scores
        + repeat_only_weight * repeat_only
        + repeat_in_pair_weight * repeat_in_pair
        + pair_weight * pair_delta,
    )

    return scores
