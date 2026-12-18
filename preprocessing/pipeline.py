"""Build the full feature matrix once and refresh bucket-dependent columns."""

import gc

import pandas as pd

from model.config import ALLOW_INTRADAY_BATCH, FEATURES
from preprocessing.dataset import add_cols_checked
from preprocessing.features.core import (
    add_recency_and_coherence,
    add_search_comparisons,
    build_candidate_features,
    filter_pos_searches,
    fit_candidate_stats,
)
from preprocessing.features.dynamics import (
    DYN_BATCH_COLS,
    DYN_CAUSAL_COLS,
    add_logit_and_interval_features,
    add_past_median_interval,
    compute_intraday_pctr_features,
)
from preprocessing.features.encoding import add_catloc_forward_te, add_forward_encodings
from preprocessing.features.pairs import add_pair_features
from preprocessing.features.relevance import add_bm25_and_price_features
from preprocessing.features.sessions import add_query_item_history, add_session_features
from preprocessing.features.text import (
    ALL_TEXT_COLS,
    add_accessory_features,
    compute_text_features,
    fit_query_pool_and_tfidf,
)


def build_core_features(
    train_full: pd.DataFrame,
    eval_full: pd.DataFrame | None = None,
    n_buckets_tr: int = 3,
    n_buckets_eval: int = 3,
    eval_pos_only: bool = True,
    allow_batch: bool = ALLOW_INTRADAY_BATCH,
    salt_tag: str = "orig",
):

    tr_pos_df = filter_pos_searches(train_full)
    v1_stats = fit_candidate_stats(train_full)
    tr_fe = build_candidate_features(tr_pos_df, v1_stats)

    ev_fe = None
    if eval_full is not None:
        ev_base = (
            filter_pos_searches(eval_full)
            if eval_pos_only
            else eval_full.sort_values(["search_id", "item_id"]).reset_index(drop=True)
        )
        ev_fe = build_candidate_features(ev_base, v1_stats)
        del ev_base

    dyn_cols = DYN_BATCH_COLS if allow_batch else DYN_CAUSAL_COLS
    dyn_tr = compute_intraday_pctr_features(
        train_full, n_buckets=n_buckets_tr, allow_batch=allow_batch, salt_tag=salt_tag
    )
    add_cols_checked(tr_fe, dyn_tr, dyn_cols)
    del dyn_tr
    if eval_full is not None:
        dyn_ev = compute_intraday_pctr_features(
            eval_full,
            n_buckets=n_buckets_eval,
            allow_batch=allow_batch,
            salt_tag=salt_tag,
        )
        add_cols_checked(ev_fe, dyn_ev, dyn_cols)
        del dyn_ev

    q_pool_map, vec_w, vec_c = fit_query_pool_and_tfidf(train_full, tr_pos_df)
    txt_tr = compute_text_features(tr_fe, q_pool_map, vec_w, vec_c)
    add_cols_checked(tr_fe, txt_tr, ALL_TEXT_COLS)
    del txt_tr
    if ev_fe is not None:
        txt_ev = compute_text_features(ev_fe, q_pool_map, vec_w, vec_c)
        add_cols_checked(ev_fe, txt_ev, ALL_TEXT_COLS)
        del txt_ev

    add_query_item_history(
        train_full,
        tr_fe,
        eval_full=eval_full,
        ev_fe=ev_fe,
        n_buckets_tr=n_buckets_tr,
        n_buckets_eval=n_buckets_eval,
        allow_batch=allow_batch,
        salt_tag=salt_tag,
    )

    add_session_features(
        train_full,
        tr_fe,
        vec_c,
        n_buckets=n_buckets_tr,
        allow_batch=allow_batch,
        salt_tag=salt_tag,
    )
    if eval_full is not None and ev_fe is not None:
        add_session_features(
            eval_full,
            ev_fe,
            vec_c,
            n_buckets=n_buckets_eval,
            allow_batch=allow_batch,
            salt_tag=salt_tag,
        )

    add_bm25_and_price_features(train_full, tr_fe, eval_full=eval_full, ev_fe=ev_fe)

    add_forward_encodings(train_full, tr_fe, eval_full=eval_full, ev_fe=ev_fe)

    drop_raw_txt = [c for c in ["query", "title"] if c in tr_fe.columns]
    if drop_raw_txt:
        tr_fe.drop(columns=drop_raw_txt, inplace=True)
    if ev_fe is not None:
        drop_ev_txt = [c for c in ["query", "title"] if c in ev_fe.columns]
        if drop_ev_txt:
            ev_fe.drop(columns=drop_ev_txt, inplace=True)

    return tr_fe, ev_fe, vec_c


def build_context_features(
    train_full: pd.DataFrame,
    eval_full: pd.DataFrame | None = None,
    n_buckets_tr: int = 3,
    n_buckets_eval: int = 3,
    eval_pos_only: bool = True,
    is_test_eval: bool = False,
    salt_tag: str = "orig",
):

    tr_fe, ev_fe, char_vectorizer = build_core_features(
        train_full,
        eval_full,
        n_buckets_tr=n_buckets_tr,
        n_buckets_eval=n_buckets_eval,
        eval_pos_only=eval_pos_only,
        allow_batch=ALLOW_INTRADAY_BATCH,
        salt_tag=salt_tag,
    )
    add_recency_and_coherence(train_full, tr_fe, is_test=False)
    add_logit_and_interval_features(
        train_full, tr_fe, n_buckets=n_buckets_tr, salt_tag=salt_tag
    )
    add_accessory_features(train_full, tr_fe)
    add_search_comparisons(train_full, tr_fe)

    if eval_full is not None and ev_fe is not None:
        add_recency_and_coherence(eval_full, ev_fe, is_test=is_test_eval)
        add_logit_and_interval_features(
            eval_full, ev_fe, n_buckets=n_buckets_eval, salt_tag=salt_tag
        )
        add_accessory_features(eval_full, ev_fe)
        add_search_comparisons(eval_full, ev_fe)

    add_past_median_interval(
        train_full,
        tr_fe,
        eval_full=eval_full,
        ev_fe=ev_fe,
        n_buckets_tr=n_buckets_tr,
        n_buckets_eval=n_buckets_eval,
        salt_tag=salt_tag,
    )
    gc.collect()

    return tr_fe, ev_fe, char_vectorizer


def build_features(
    train_full: pd.DataFrame,
    eval_full: pd.DataFrame | None = None,
    n_buckets_tr: int = 3,
    n_buckets_eval: int = 3,
    eval_pos_only: bool = True,
    is_test_eval: bool = False,
    salt_tag: str = "orig",
):
    tr_fe, ev_fe, char_vectorizer = build_context_features(
        train_full,
        eval_full,
        n_buckets_tr=n_buckets_tr,
        n_buckets_eval=n_buckets_eval,
        eval_pos_only=eval_pos_only,
        is_test_eval=is_test_eval,
        salt_tag=salt_tag,
    )
    add_catloc_forward_te(train_full, tr_fe, eval_full=eval_full, ev_fe=ev_fe)
    add_pair_features(train_full, tr_fe, n_buckets=n_buckets_tr, salt_tag=salt_tag)
    if eval_full is not None and ev_fe is not None:
        add_pair_features(eval_full, ev_fe, n_buckets=n_buckets_eval, salt_tag=salt_tag)

    assert all(c in tr_fe.columns for c in FEATURES), "Missing FEATURES in tr_fe!"
    if ev_fe is not None:
        assert all(c in ev_fe.columns for c in FEATURES), "Missing FEATURES in ev_fe!"
    gc.collect()
    return tr_fe, ev_fe, char_vectorizer


def refresh_partition_features(
    full_tr: pd.DataFrame, tr_fe: pd.DataFrame, vec_c_ref, salt_tag: str
) -> None:
    # Text and historical encodings are invariant to the partition seed.
    dyn_new = compute_intraday_pctr_features(
        full_tr, n_buckets=3, allow_batch=ALLOW_INTRADAY_BATCH, salt_tag=salt_tag
    )
    add_cols_checked(tr_fe, dyn_new, DYN_BATCH_COLS)
    del dyn_new
    add_query_item_history(
        full_tr,
        tr_fe,
        eval_full=None,
        ev_fe=None,
        n_buckets_tr=3,
        allow_batch=ALLOW_INTRADAY_BATCH,
        salt_tag=salt_tag,
    )
    add_session_features(
        full_tr,
        tr_fe,
        vec_c_ref,
        n_buckets=3,
        allow_batch=ALLOW_INTRADAY_BATCH,
        salt_tag=salt_tag,
    )
    add_logit_and_interval_features(full_tr, tr_fe, n_buckets=3, salt_tag=salt_tag)
    add_past_median_interval(
        full_tr, tr_fe, eval_full=None, ev_fe=None, n_buckets_tr=3, salt_tag=salt_tag
    )
    add_pair_features(full_tr, tr_fe, n_buckets=3, salt_tag=salt_tag)
    gc.collect()
