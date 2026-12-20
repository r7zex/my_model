"""Build the 25 ranking features from one search and fixed training statistics."""

import numpy as np
import pandas as pd
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing.dataset import KEYS, add_cols_checked
from preprocessing.features.core import (
    add_search_comparisons,
    build_candidate_features,
    fit_candidate_stats,
)
from preprocessing.features.relevance import _bm25_single
from preprocessing.features.text import add_accessory_features, normalize_text_expr

FEATURES = (
    "pctr_logit_z",
    "pctr_ratio_mean",
    "abs_pvu_diff_search",
    "pctr_z",
    "bm25_z_s",
    "cos_char_z_s",
    "uiv_diff_search",
    "bm25_in_search",
    "q_first_pos_diff_s",
    "log_price_diff_bm25_weighted",
    "lp_z_search",
    "abs_price_vs_user",
    "q_pre3_diff_s",
    "t_len",
    "lp_diff_search_med",
    "price",
    "la_z_search",
    "price_pct_rank",
    "pctr",
    "qt_len_ratio",
    "uiv_share_of_logcat",
    "item_age_days",
    "log_price_diff_pctr_weighted",
    "cos_char34",
    "pctr_logit",
)


def fit_feature_state(
    train: pd.DataFrame, positive_searches: pd.DataFrame
) -> tuple[dict, TfidfVectorizer]:
    stats = fit_candidate_stats(train)
    text = pl.from_pandas(positive_searches[["query", "title"]]).select(
        normalize_text_expr("query").alias("query"),
        normalize_text_expr("title").alias("title"),
    )
    corpus = pl.concat([text["query"], text["title"]]).unique().sort().head(350_000)
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        min_df=5,
        max_features=70_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    return stats, vectorizer.fit(corpus.to_list())


def _text_features(
    candidates: pd.DataFrame, vectorizer: TfidfVectorizer
) -> pd.DataFrame:
    text = pl.from_pandas(candidates[KEYS + ["query", "title"]]).with_columns(
        normalize_text_expr("query").alias("query"),
        normalize_text_expr("title").alias("title"),
    )
    queries, query_index = np.unique(text["query"].to_numpy(), return_inverse=True)
    titles, title_index = np.unique(text["title"].to_numpy(), return_inverse=True)
    query_vectors = vectorizer.transform(queries)
    title_vectors = vectorizer.transform(titles)
    cosine = np.empty(len(candidates), dtype=np.float32)
    for start in range(0, len(candidates), 10_000):
        rows = slice(start, start + 10_000)
        cosine[rows] = np.asarray(
            query_vectors[query_index[rows]]
            .multiply(title_vectors[title_index[rows]])
            .sum(axis=1)
        ).ravel()

    return (
        text.with_columns(
            pl.Series("cos_char34", cosine),
            pl.col("title").str.len_chars().cast(pl.Int16).alias("t_len"),
            pl.col("query").str.len_chars().cast(pl.Int16).alias("q_len"),
            *(
                pl.col(col)
                .str.split(" ")
                .list.eval(pl.element().filter(pl.element() != ""))
                .alias(f"_{col}_tokens")
                for col in ("query", "title")
            ),
        )
        .with_columns(
            (pl.col("q_len") / (pl.col("t_len") + 1.0))
            .cast(pl.Float32)
            .alias("qt_len_ratio"),
            (
                pl.col("_query_tokens")
                .list.eval(pl.element().str.slice(0, 3))
                .list.set_intersection(
                    pl.col("_title_tokens").list.eval(pl.element().str.slice(0, 3))
                )
                .list.len()
                / pl.col("_query_tokens").list.len().clip(lower_bound=1)
            )
            .cast(pl.Float32)
            .alias("_prefix_coverage"),
        )
        .with_columns(
            (
                pl.col("_prefix_coverage")
                - pl.col("_prefix_coverage").mean().over("search_id")
            )
            .cast(pl.Float32)
            .alias("q_pre3_diff_s"),
            (
                (pl.col("cos_char34") - pl.col("cos_char34").mean().over("search_id"))
                / (pl.col("cos_char34").std().over("search_id").fill_null(0) + 1e-6)
            )
            .cast(pl.Float32)
            .alias("cos_char_z_s"),
        )
        .select(
            KEYS
            + ["cos_char34", "cos_char_z_s", "t_len", "qt_len_ratio", "q_pre3_diff_s"]
        )
        .to_pandas()
    )


def build_request_features(
    candidates: pd.DataFrame, stats: dict, vectorizer: TfidfVectorizer
) -> pd.DataFrame:
    features = build_candidate_features(candidates, stats)
    add_cols_checked(
        features, _bm25_single(candidates).to_pandas(), ["bm25_in_search", "bm25_z_s"]
    )
    add_search_comparisons(candidates, features)
    add_accessory_features(candidates, features)
    text = _text_features(candidates, vectorizer)
    add_cols_checked(features, text, [col for col in text.columns if col not in KEYS])
    return features[list(FEATURES)]
