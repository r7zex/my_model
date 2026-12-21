"""Use the original ensemble's features that are available at request time."""

import pandas as pd

from model.config import FEATURES
from preprocessing.dataset import add_cols_checked
from preprocessing.features.core import (
    add_recency_and_coherence,
    add_search_comparisons,
    build_candidate_features,
    filter_pos_searches,
    fit_candidate_stats,
)
from preprocessing.features.dynamics import DYN_BATCH_COLS, DYN_V2_COLS, PAST_DT_COLS
from preprocessing.features.encoding import add_catloc_forward_te, add_forward_encodings
from preprocessing.features.pairs import PAIR_S2_COLS
from preprocessing.features.relevance import add_bm25_and_price_features
from preprocessing.features.sessions import F1_BATCH_COLS, F2_BATCH_COLS
from preprocessing.features.text import (
    T1_COLS,
    T2_COLS,
    add_accessory_features,
    compute_text_features,
    fit_text_vectorizers,
)

# The logs have no reliable event-time ordering across searches.
OTHER_SEARCH_FEATURES = set(
    DYN_BATCH_COLS
    + DYN_V2_COLS
    + PAST_DT_COLS
    + F1_BATCH_COLS
    + F2_BATCH_COLS
    + PAIR_S2_COLS
)
REQUEST_FEATURES = tuple(name for name in FEATURES if name not in OTHER_SEARCH_FEATURES)
LABEL_GAP_DAYS = 1


def build_feature_pair(train: pd.DataFrame, candidates: pd.DataFrame):
    if train.empty or candidates.empty:
        raise ValueError("Expected training rows and candidate rows.")
    if train["day"].max() + LABEL_GAP_DAYS >= candidates["day"].min():
        raise ValueError("Leave a full day for training labels to mature.")

    positive = filter_pos_searches(train)
    if positive.empty:
        raise ValueError("No training searches with a positive action.")
    unlabelled = candidates.drop(columns="target", errors="ignore")
    stats = fit_candidate_stats(train)
    train_features = build_candidate_features(positive, stats)
    eval_features = build_candidate_features(unlabelled, stats)
    word, char = fit_text_vectorizers(positive)

    for frame in (train_features, eval_features):
        lexical = compute_text_features(frame, None, word, char)
        add_cols_checked(frame, lexical, T1_COLS + T2_COLS)
    del word, char, lexical

    for build in (
        add_bm25_and_price_features,
        add_forward_encodings,
        add_catloc_forward_te,
    ):
        build(
            train,
            train_features,
            unlabelled,
            eval_features,
            label_gap_days=LABEL_GAP_DAYS,
        )
    for raw, frame in ((positive, train_features), (unlabelled, eval_features)):
        add_recency_and_coherence(raw, frame)
        add_accessory_features(raw, frame)
        add_search_comparisons(raw, frame)

    return (
        train_features[["search_id", "target", *REQUEST_FEATURES]],
        eval_features[list(REQUEST_FEATURES)],
    )
