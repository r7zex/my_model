"""Expanding-day target statistics for items, text, category and location."""

import gc

import pandas as pd
import polars as pl

from preprocessing.dataset import add_cols_checked
from preprocessing.features.text import normalize_text_expr

F4_COLS = [
    "title_te_cnt",
    "title_te_click",
    "title_te_gain",
    "title_te_diff_s",
    "item_te_cnt",
    "item_te_click",
    "item_te_gain",
    "item_te_diff_s",
    "qt_te_cnt",
    "qt_te_click",
    "qt_te_gain",
    "qt_te_diff_s",
]


def _forward_te_group(
    dst_tr_pl: pl.DataFrame,
    src_pl: pl.DataFrame,
    day_priors_pl: pl.DataFrame,
    keys: list[str],
    prefix: str,
    prior: float,
    dst_ev_pl: pl.DataFrame | None = None,
    ev_g_click: float = 0.0,
    ev_g_gain: float = 0.0,
):
    per_d = (
        src_pl.group_by(keys + ["day"])
        .agg(
            [
                pl.col("y_click").sum().alias("_sc_d"),
                pl.col("y_gain").sum().alias("_sg_d"),
                pl.len().cast(pl.Float32).alias("_c_d"),
            ]
        )
        .sort(keys + ["day"])
    )

    uniq_days = day_priors_pl.select(["day", "_g_click", "_g_gain"])
    dst_keys_d = dst_tr_pl.select(keys + ["day"]).unique()
    hist_tr = (
        per_d.join(dst_keys_d, on=keys + ["day"], how="full", coalesce=True)
        .with_columns(
            [
                pl.col("_sc_d").fill_null(0.0),
                pl.col("_sg_d").fill_null(0.0),
                pl.col("_c_d").fill_null(0.0),
            ]
        )
        .sort(keys + ["day"])
        .with_columns(
            [
                pl.col("_sc_d")
                .cum_sum()
                .shift(1)
                .over(keys)
                .fill_null(0.0)
                .alias("_sc_past"),
                pl.col("_sg_d")
                .cum_sum()
                .shift(1)
                .over(keys)
                .fill_null(0.0)
                .alias("_sg_past"),
                pl.col("_c_d")
                .cum_sum()
                .shift(1)
                .over(keys)
                .fill_null(0.0)
                .alias(f"{prefix}_te_cnt"),
            ]
        )
        .join(uniq_days, on="day", how="left")
        .select(
            keys
            + ["day", "_sc_past", "_sg_past", f"{prefix}_te_cnt", "_g_click", "_g_gain"]
        )
    )
    out_tr = (
        dst_tr_pl.join(hist_tr, on=keys + ["day"], how="left")
        .with_columns(
            [
                pl.col(f"{prefix}_te_cnt").fill_null(0.0),
                pl.when(pl.col("_g_click").is_not_null())
                .then(
                    (pl.col("_sc_past").fill_null(0.0) + prior * pl.col("_g_click"))
                    / (pl.col(f"{prefix}_te_cnt").fill_null(0.0) + prior)
                )
                .otherwise(None)
                .cast(pl.Float32)
                .alias(f"{prefix}_te_click"),
                pl.when(pl.col("_g_gain").is_not_null())
                .then(
                    (pl.col("_sg_past").fill_null(0.0) + prior * pl.col("_g_gain"))
                    / (pl.col(f"{prefix}_te_cnt").fill_null(0.0) + prior)
                )
                .otherwise(None)
                .cast(pl.Float32)
                .alias(f"{prefix}_te_gain"),
            ]
        )
        .with_columns(
            (
                pl.col(f"{prefix}_te_gain")
                - pl.col(f"{prefix}_te_gain").mean().over("search_id")
            )
            .cast(pl.Float32)
            .alias(f"{prefix}_te_diff_s")
        )
        .drop(["_sc_past", "_sg_past", "_g_click", "_g_gain"])
    )

    out_ev = None
    if dst_ev_pl is not None:
        agg_all = src_pl.group_by(keys).agg(
            [
                pl.col("y_click").sum().alias("_sc"),
                pl.col("y_gain").sum().alias("_sg"),
                pl.len().cast(pl.Float32).alias(f"{prefix}_te_cnt"),
            ]
        )
        out_ev = (
            dst_ev_pl.join(agg_all, on=keys, how="left")
            .with_columns(
                [
                    pl.col(f"{prefix}_te_cnt").fill_null(0.0),
                    (
                        (pl.col("_sc").fill_null(0.0) + prior * ev_g_click)
                        / (pl.col(f"{prefix}_te_cnt").fill_null(0.0) + prior)
                    )
                    .cast(pl.Float32)
                    .alias(f"{prefix}_te_click"),
                    (
                        (pl.col("_sg").fill_null(0.0) + prior * ev_g_gain)
                        / (pl.col(f"{prefix}_te_cnt").fill_null(0.0) + prior)
                    )
                    .cast(pl.Float32)
                    .alias(f"{prefix}_te_gain"),
                ]
            )
            .with_columns(
                (
                    pl.col(f"{prefix}_te_gain")
                    - pl.col(f"{prefix}_te_gain").mean().over("search_id")
                )
                .cast(pl.Float32)
                .alias(f"{prefix}_te_diff_s")
            )
            .drop(["_sc", "_sg"])
        )
    return out_tr, out_ev


def add_forward_encodings(
    train_full: pd.DataFrame,
    tr_fe: pd.DataFrame,
    eval_full: pd.DataFrame | None = None,
    ev_fe: pd.DataFrame | None = None,
) -> None:

    src_pl = (
        pl.from_pandas(train_full[["day", "item_id", "query", "title", "target"]])
        .with_columns(
            [
                normalize_text_expr("query").alias("q_norm"),
                normalize_text_expr("title").alias("t_norm"),
                (pl.col("target") > 0).cast(pl.Float32).alias("y_click"),
                pl.col("target").cast(pl.Float32).alias("y_gain"),
            ]
        )
        .drop(["query", "title", "target"])
    )

    day_priors_pl = (
        src_pl.group_by("day")
        .agg(
            [
                pl.col("y_click").sum().alias("_dc"),
                pl.col("y_gain").sum().alias("_dg"),
                pl.len().cast(pl.Float64).alias("_dn"),
            ]
        )
        .sort("day")
        .with_columns(
            [
                pl.col("_dc").cum_sum().shift(1).fill_null(0.0).alias("_pc"),
                pl.col("_dg").cum_sum().shift(1).fill_null(0.0).alias("_pg"),
                pl.col("_dn").cum_sum().shift(1).fill_null(0.0).alias("_pn"),
            ]
        )
        .with_columns(
            [
                pl.when(pl.col("_pn") > 0)
                .then(pl.col("_pc") / pl.col("_pn"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("_g_click"),
                pl.when(pl.col("_pn") > 0)
                .then(pl.col("_pg") / pl.col("_pn"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("_g_gain"),
            ]
        )
        .select(["day", "_g_click", "_g_gain"])
    )
    ev_g_click = float(src_pl["y_click"].mean())
    ev_g_gain = float(src_pl["y_gain"].mean())

    dst_tr_pl = (
        pl.from_pandas(tr_fe[["search_id", "item_id", "day", "query", "title"]])
        .with_columns(
            [
                normalize_text_expr("query").alias("q_norm"),
                normalize_text_expr("title").alias("t_norm"),
            ]
        )
        .drop(["query", "title"])
    )

    dst_ev_pl = None
    if eval_full is not None and ev_fe is not None:
        dst_ev_pl = (
            pl.from_pandas(ev_fe[["search_id", "item_id", "day", "query", "title"]])
            .with_columns(
                [
                    normalize_text_expr("query").alias("q_norm"),
                    normalize_text_expr("title").alias("t_norm"),
                ]
            )
            .drop(["query", "title"])
        )

    for keys, prefix, prior in [
        (["t_norm"], "title", 20.0),
        (["item_id"], "item", 10.0),
        (["q_norm", "t_norm"], "qt", 10.0),
    ]:
        dst_tr_pl, dst_ev_pl = _forward_te_group(
            dst_tr_pl,
            src_pl,
            day_priors_pl,
            keys,
            prefix,
            prior,
            dst_ev_pl=dst_ev_pl,
            ev_g_click=ev_g_click,
            ev_g_gain=ev_g_gain,
        )

    tr_f4_pd = dst_tr_pl.select(["search_id", "item_id"] + F4_COLS).to_pandas()
    add_cols_checked(tr_fe, tr_f4_pd, F4_COLS)
    del tr_f4_pd, dst_tr_pl

    if dst_ev_pl is not None and ev_fe is not None:
        ev_f4_pd = dst_ev_pl.select(["search_id", "item_id"] + F4_COLS).to_pandas()
        add_cols_checked(ev_fe, ev_f4_pd, F4_COLS)
        del ev_f4_pd, dst_ev_pl

    del src_pl, day_priors_pl
    gc.collect()


CATLOC_TE_COLS = [
    "cat_te_gain",
    "cat_te_diff_s",
    "loc_te_gain",
    "loc_te_diff_s",
    "catloc_te_gain",
    "catloc_te_diff_s",
]


def add_catloc_forward_te(
    train_full: pd.DataFrame,
    tr_fe: pd.DataFrame,
    eval_full: pd.DataFrame | None = None,
    ev_fe: pd.DataFrame | None = None,
) -> None:
    src_pl = (
        pl.from_pandas(train_full[["day", "category", "location_id", "target"]])
        .with_columns(
            [
                pl.col("category").cast(pl.Int32),
                pl.col("location_id").cast(pl.Int32),
                (pl.col("target") > 0).cast(pl.Float32).alias("y_click"),
                pl.col("target").cast(pl.Float32).alias("y_gain"),
            ]
        )
        .drop("target")
    )

    day_priors_pl = (
        src_pl.group_by("day")
        .agg(
            [
                pl.col("y_click").sum().alias("_dc"),
                pl.col("y_gain").sum().alias("_dg"),
                pl.len().cast(pl.Float64).alias("_dn"),
            ]
        )
        .sort("day")
        .with_columns(
            [
                pl.col("_dc").cum_sum().shift(1).fill_null(0.0).alias("_pc"),
                pl.col("_dg").cum_sum().shift(1).fill_null(0.0).alias("_pg"),
                pl.col("_dn").cum_sum().shift(1).fill_null(0.0).alias("_pn"),
            ]
        )
        .with_columns(
            [
                pl.when(pl.col("_pn") > 0)
                .then(pl.col("_pc") / pl.col("_pn"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("_g_click"),
                pl.when(pl.col("_pn") > 0)
                .then(pl.col("_pg") / pl.col("_pn"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("_g_gain"),
            ]
        )
        .select(["day", "_g_click", "_g_gain"])
    )
    ev_gc, ev_gg = float(src_pl["y_click"].mean()), float(src_pl["y_gain"].mean())

    dst_tr = pl.from_pandas(
        tr_fe[["search_id", "item_id", "day", "category", "location_id"]]
    ).with_columns(
        [
            pl.col("category").cast(pl.Int32),
            pl.col("location_id").cast(pl.Int32),
        ]
    )
    dst_ev = None
    if eval_full is not None and ev_fe is not None:
        dst_ev = pl.from_pandas(
            ev_fe[["search_id", "item_id", "category", "location_id"]]
        ).with_columns(
            [
                pl.col("category").cast(pl.Int32),
                pl.col("location_id").cast(pl.Int32),
            ]
        )

    for keys, prefix, prior in [
        (["category"], "cat", 50.0),
        (["location_id"], "loc", 50.0),
        (["category", "location_id"], "catloc", 30.0),
    ]:
        dst_tr, dst_ev = _forward_te_group(
            dst_tr,
            src_pl,
            day_priors_pl,
            keys,
            prefix,
            prior,
            dst_ev_pl=dst_ev,
            ev_g_click=ev_gc,
            ev_g_gain=ev_gg,
        )

    add_cols_checked(
        tr_fe,
        dst_tr.select(["search_id", "item_id"] + CATLOC_TE_COLS).to_pandas(),
        CATLOC_TE_COLS,
    )
    if dst_ev is not None and ev_fe is not None:
        add_cols_checked(
            ev_fe,
            dst_ev.select(["search_id", "item_id"] + CATLOC_TE_COLS).to_pandas(),
            CATLOC_TE_COLS,
        )
    del src_pl, day_priors_pl, dst_tr, dst_ev
