"""Prepare feature matrices for the compact ranking models."""

import numpy as np

from honest_models.features import FEATURES, build_request_features, fit_feature_state
from preprocessing.features.core import filter_pos_searches


def feature_matrix(candidates, state, group_sizes):
    # Bound temporary text matrices without splitting a search across chunks.
    result = np.empty((len(candidates), len(FEATURES)), dtype=np.float32)
    ends = np.cumsum(group_sizes)
    first_group = start = 0
    while start < len(candidates):
        last_group = max(
            first_group, np.searchsorted(ends, start + 50_000, side="right") - 1
        )
        end = ends[last_group]
        result[start:end] = build_request_features(candidates.iloc[start:end], *state)
        first_group = last_group + 1
        start = end
    return result


def _group_sizes(candidates):
    return candidates.groupby("search_id", sort=False).size().to_numpy()


def prepare_matrices(train, candidates):
    positive = filter_pos_searches(train)
    if positive.empty or candidates.empty:
        raise ValueError("Expected positive training searches and non-empty candidates")
    state = fit_feature_state(train, positive)
    group_sizes = _group_sizes(positive)
    return (
        feature_matrix(positive, state, group_sizes),
        positive["target"].to_numpy(dtype=np.float32),
        group_sizes,
        feature_matrix(candidates, state, _group_sizes(candidates)),
    )
