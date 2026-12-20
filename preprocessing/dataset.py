"""Input schema and the search-level evaluation metric."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

SCHEMA_OVERRIDES = {
    "search_id": pl.String,
    "item_id": pl.String,
    "query": pl.String,
    "title": pl.String,
    "user_item_hours_since_view": pl.Float64,
    "user_logcat_view_share_7d": pl.Float64,
    "user_logcat_hours_since_view": pl.Float64,
    "user_logcat_median_view_price_7d": pl.Float64,
    "price_vs_user_logcat_median_7d": pl.Float64,
}


def calc_ndcg10(df: pd.DataFrame, scores, k: int = 10) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != len(df):
        raise ValueError("Expected one score per candidate")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")

    tmp = (
        pl.from_pandas(df[["search_id", "item_id", "target"]])
        .with_columns(pl.Series("score", scores))
        .filter(pl.col("target").max().over("search_id") > 0)
    )

    dcg = (
        tmp.sort(["search_id", "score", "item_id"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("search_id").alias("rank"))
        .filter(pl.col("rank") <= k)
        .group_by("search_id")
        .agg((pl.col("target") / (pl.col("rank") + 1).log(2)).sum().alias("dcg"))
    )

    idcg = (
        tmp.sort(["search_id", "target"], descending=[False, True])
        .with_columns(pl.int_range(1, pl.len() + 1).over("search_id").alias("rank"))
        .filter(pl.col("rank") <= k)
        .group_by("search_id")
        .agg((pl.col("target") / (pl.col("rank") + 1).log(2)).sum().alias("idcg"))
    )

    res = dcg.join(idcg, on="search_id", how="inner")
    return float((res["dcg"] / res["idcg"]).mean())


KEYS = ["search_id", "item_id"]


def table_path(directory: Path, name: str) -> Path:
    for suffix in (".csv", ".csv.gz"):
        path = directory / f"{name}{suffix}"
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {name}.csv or {name}.csv.gz in {directory}")


def read_table(directory: Path, name: str) -> pd.DataFrame:
    path = table_path(directory, name)
    df = pl.read_csv(path, schema_overrides=SCHEMA_OVERRIDES).to_pandas()
    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError(f"Missing or duplicate candidate keys in {path}")
    return df


def add_cols_checked(
    target_df: pd.DataFrame, feat_df: pd.DataFrame, cols: list[str]
) -> None:
    assert not target_df.duplicated(["search_id", "item_id"]).any(), (
        "Duplicate keys in target_df!"
    )
    assert not feat_df.duplicated(["search_id", "item_id"]).any(), (
        "Duplicate keys in feat_df!"
    )
    m = target_df[["search_id", "item_id"]].merge(
        feat_df[["search_id", "item_id"] + cols],
        on=["search_id", "item_id"],
        how="left",
        sort=False,
        validate="one_to_one",
    )
    assert (m["search_id"].to_numpy() == target_df["search_id"].to_numpy()).all(), (
        "search_id misalignment!"
    )
    assert (m["item_id"].to_numpy() == target_df["item_id"].to_numpy()).all(), (
        "item_id misalignment!"
    )
    for c in cols:
        target_df[c] = m[c].to_numpy()
