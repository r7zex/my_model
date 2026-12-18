"""Query and item history, inferred sessions and repeat exposures."""

import gc

import numpy as np
import pandas as pd
import polars as pl

from preprocessing.dataset import add_cols_checked
from preprocessing.features.dynamics import make_bucket_map
from preprocessing.features.text import normalize_text_expr

F1_BATCH_COLS = [
    "qi_day_cnt",
    "qi_d_pctr_rel_next",
    "qi_d_pctr_rel_after",
    "qi_d_pctr_after_diff_s",
    "item_past_cnt",
    "item_pctr_vs_past_mean",
    "d_pctr_rel_prev_day",
    "pctr_vel_next",
    "pctr_vel_prev",
]
F1_CAUSAL_COLS = [
    "item_past_cnt",
    "item_pctr_vs_past_mean",
    "d_pctr_rel_prev_day",
    "pctr_vel_prev",
]
F2_BATCH_COLS = [
    "u_sess_n_searches",
    "u_item_cnt",
    "u_item_idx",
    "u_item_is_first",
    "u_item_is_last",
    "u_item_d_pctr_after",
    "u_item_dt_next_min",
    "u_sess_price_diff",
    "u_sess_q_cos_char",
    "u_sess_q_cos_z_s",
]
F2_CAUSAL_COLS = [
    "u_item_idx",
    "u_item_is_first",
    "u_sess_price_diff",
    "u_sess_q_cos_char",
    "u_sess_q_cos_z_s",
]


def _f1_single_part(
    full_df: pd.DataFrame,
    target_fe: pd.DataFrame,
    n_buckets: int,
    allow_batch: bool,
    salt_tag: str,
) -> pl.DataFrame:
    base_pl = (
        pl.from_pandas(
            full_df[["search_id", "item_id", "day", "pctr", "item_age_days", "query"]]
        )
        .with_columns(
            [
                normalize_text_expr("query").alias("q_norm"),
                (pl.col("pctr") - pl.col("pctr").mean().over("search_id"))
                .cast(pl.Float32)
                .alias("pctr_rel"),
            ]
        )
        .drop("query")
    )
    uniq_s = base_pl["search_id"].unique().to_list()
    base_pl = base_pl.join(
        make_bucket_map(uniq_s, n_buckets, salt_tag), on="search_id", how="left"
    )

    if allow_batch:
        grp_qi = ["day", "bucket", "q_norm", "item_id"]
        qi_pl = (
            base_pl.sort(
                ["day", "bucket", "q_norm", "item_id", "item_age_days", "search_id"]
            )
            .with_columns(
                [
                    pl.len().over(grp_qi).cast(pl.Int16).alias("qi_day_cnt"),
                    pl.int_range(0, pl.len()).over(grp_qi).alias("_idx"),
                    pl.col("pctr_rel").shift(-1).over(grp_qi).alias("_next_rel"),
                    pl.col("pctr_rel").cum_sum().over(grp_qi).alias("_csum"),
                    pl.col("pctr_rel").sum().over(grp_qi).alias("_tot"),
                ]
            )
            .with_columns(
                [
                    (pl.col("_next_rel") - pl.col("pctr_rel"))
                    .cast(pl.Float32)
                    .alias("qi_d_pctr_rel_next"),
                    pl.when(pl.col("qi_day_cnt") - 1 - pl.col("_idx") > 0)
                    .then(
                        (pl.col("_tot") - pl.col("_csum"))
                        / (pl.col("qi_day_cnt") - 1 - pl.col("_idx"))
                        - pl.col("pctr_rel")
                    )
                    .cast(pl.Float32)
                    .alias("qi_d_pctr_rel_after"),
                ]
            )
            .with_columns(
                (
                    pl.col("qi_d_pctr_rel_after")
                    - pl.col("qi_d_pctr_rel_after").mean().over("search_id")
                )
                .cast(pl.Float32)
                .alias("qi_d_pctr_after_diff_s")
            )
            .select(
                [
                    "search_id",
                    "item_id",
                    "qi_day_cnt",
                    "qi_d_pctr_rel_next",
                    "qi_d_pctr_rel_after",
                    "qi_d_pctr_after_diff_s",
                ]
            )
            .to_pandas()
        )
        add_cols_checked(
            target_fe,
            qi_pl,
            [
                "qi_day_cnt",
                "qi_d_pctr_rel_next",
                "qi_d_pctr_rel_after",
                "qi_d_pctr_after_diff_s",
            ],
        )
        del qi_pl
    return base_pl


def add_query_item_history(
    train_full: pd.DataFrame,
    tr_fe: pd.DataFrame,
    eval_full: pd.DataFrame | None = None,
    ev_fe: pd.DataFrame | None = None,
    n_buckets_tr: int = 3,
    n_buckets_eval: int = 3,
    allow_batch: bool = True,
    salt_tag: str = "orig",
) -> None:

    tr_b = _f1_single_part(train_full, tr_fe, n_buckets_tr, allow_batch, salt_tag)

    daily_tr = (
        tr_b.group_by(["bucket", "item_id", "day"])
        .agg(
            [
                pl.len().cast(pl.Float32).alias("_cnt_d"),
                pl.col("pctr_rel").sum().cast(pl.Float64).alias("_sum_d"),
            ]
        )
        .sort(["bucket", "item_id", "day"])
        .with_columns(
            [
                pl.col("_cnt_d")
                .cum_sum()
                .shift(1)
                .over(["bucket", "item_id"])
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("item_past_cnt"),
                pl.col("_sum_d")
                .cum_sum()
                .shift(1)
                .over(["bucket", "item_id"])
                .fill_null(0.0)
                .alias("_past_sum"),
                (pl.col("_sum_d") / pl.col("_cnt_d"))
                .shift(1)
                .over(["bucket", "item_id"])
                .alias("_prev_day_mean"),
            ]
        )
        .with_columns(
            pl.when(pl.col("item_past_cnt") > 0)
            .then(pl.col("_past_sum") / pl.col("item_past_cnt"))
            .otherwise(None)
            .alias("_past_mean")
        )
        .select(
            [
                "bucket",
                "item_id",
                "day",
                "item_past_cnt",
                "_past_mean",
                "_prev_day_mean",
            ]
        )
    )

    tr_hist = (
        tr_b.select(["search_id", "item_id", "bucket", "day", "pctr_rel"])
        .join(daily_tr, on=["bucket", "item_id", "day"], how="left")
        .with_columns(
            [
                pl.col("item_past_cnt").fill_null(0.0).cast(pl.Float32),
                (pl.col("pctr_rel") - pl.col("_past_mean"))
                .cast(pl.Float32)
                .alias("item_pctr_vs_past_mean"),
                (pl.col("pctr_rel") - pl.col("_prev_day_mean"))
                .cast(pl.Float32)
                .alias("d_pctr_rel_prev_day"),
            ]
        )
        .select(
            [
                "search_id",
                "item_id",
                "item_past_cnt",
                "item_pctr_vs_past_mean",
                "d_pctr_rel_prev_day",
            ]
        )
        .to_pandas()
    )
    add_cols_checked(
        tr_fe,
        tr_hist,
        ["item_past_cnt", "item_pctr_vs_past_mean", "d_pctr_rel_prev_day"],
    )
    del tr_hist, daily_tr

    tr_fe["pctr_vel_prev"] = (
        tr_fe["d_pctr_rel_prev"]
        / np.log1p(np.clip(tr_fe["dt_prev_hours"], 0, None) + 1e-3)
    ).astype(np.float32)
    if allow_batch:
        tr_fe["pctr_vel_next"] = (
            tr_fe["d_pctr_rel_next"]
            / np.log1p(np.clip(tr_fe["dt_next_hours"], 0, None) + 1e-3)
        ).astype(np.float32)

    if eval_full is not None and ev_fe is not None:
        ev_b = _f1_single_part(eval_full, ev_fe, n_buckets_eval, allow_batch, salt_tag)
        if n_buckets_eval == n_buckets_tr and n_buckets_tr > 1:
            hist_ref = (
                tr_b.group_by(["bucket", "item_id", "day"])
                .agg(
                    [
                        pl.len().cast(pl.Float32).alias("_c"),
                        pl.col("pctr_rel").sum().cast(pl.Float64).alias("_s"),
                    ]
                )
                .sort(["bucket", "item_id", "day"])
                .group_by(["bucket", "item_id"])
                .agg(
                    [
                        pl.col("_c").sum().cast(pl.Float32).alias("item_past_cnt"),
                        (pl.col("_s").sum() / pl.col("_c").sum()).alias("_past_mean"),
                        (pl.col("_s").last() / pl.col("_c").last()).alias(
                            "_prev_day_mean"
                        ),
                    ]
                )
            )
            ev_hist = ev_b.select(["search_id", "item_id", "bucket", "pctr_rel"]).join(
                hist_ref, on=["bucket", "item_id"], how="left"
            )
        else:
            hist_ref = (
                tr_b.group_by(["item_id", "day"])
                .agg(
                    [
                        pl.len().cast(pl.Float32).alias("_c"),
                        pl.col("pctr_rel").sum().cast(pl.Float64).alias("_s"),
                    ]
                )
                .sort(["item_id", "day"])
                .group_by("item_id")
                .agg(
                    [
                        (pl.col("_c").sum() / float(n_buckets_tr))
                        .cast(pl.Float32)
                        .alias("item_past_cnt"),
                        (pl.col("_s").sum() / pl.col("_c").sum()).alias("_past_mean"),
                        (pl.col("_s").last() / pl.col("_c").last()).alias(
                            "_prev_day_mean"
                        ),
                    ]
                )
            )
            ev_hist = ev_b.select(["search_id", "item_id", "pctr_rel"]).join(
                hist_ref, on="item_id", how="left"
            )

        ev_hist_pd = (
            ev_hist.with_columns(
                [
                    pl.col("item_past_cnt").fill_null(0.0).cast(pl.Float32),
                    (pl.col("pctr_rel") - pl.col("_past_mean"))
                    .cast(pl.Float32)
                    .alias("item_pctr_vs_past_mean"),
                    (pl.col("pctr_rel") - pl.col("_prev_day_mean"))
                    .cast(pl.Float32)
                    .alias("d_pctr_rel_prev_day"),
                ]
            )
            .select(
                [
                    "search_id",
                    "item_id",
                    "item_past_cnt",
                    "item_pctr_vs_past_mean",
                    "d_pctr_rel_prev_day",
                ]
            )
            .to_pandas()
        )
        add_cols_checked(
            ev_fe,
            ev_hist_pd,
            ["item_past_cnt", "item_pctr_vs_past_mean", "d_pctr_rel_prev_day"],
        )
        ev_fe["pctr_vel_prev"] = (
            ev_fe["d_pctr_rel_prev"]
            / np.log1p(np.clip(ev_fe["dt_prev_hours"], 0, None) + 1e-3)
        ).astype(np.float32)
        if allow_batch:
            ev_fe["pctr_vel_next"] = (
                ev_fe["d_pctr_rel_next"]
                / np.log1p(np.clip(ev_fe["dt_next_hours"], 0, None) + 1e-3)
            ).astype(np.float32)
        del ev_b, hist_ref, ev_hist, ev_hist_pd

    del tr_b
    gc.collect()


def add_session_features(
    full_df: pd.DataFrame,
    target_fe: pd.DataFrame,
    vec_c,
    n_buckets: int = 3,
    allow_batch: bool = True,
    salt_tag: str = "orig",
) -> None:
    u_pl = (
        pl.from_pandas(
            full_df[
                [
                    "search_id",
                    "item_id",
                    "day",
                    "location_id",
                    "pctr",
                    "price",
                    "query",
                    "title",
                    "user_views_7d",
                    "user_logcat_views_7d",
                    "user_logcat_median_view_price_7d",
                    "user_logcat_hours_since_view",
                ]
            ]
        )
        .with_columns(
            [
                normalize_text_expr("query").alias("q_norm"),
                normalize_text_expr("title").alias("t_norm"),
                (pl.col("pctr") - pl.col("pctr").mean().over("search_id"))
                .cast(pl.Float32)
                .alias("pctr_rel"),
                pl.col("price")
                .clip(lower_bound=0)
                .log1p()
                .cast(pl.Float32)
                .alias("log_price"),
            ]
        )
        .drop(["query", "title"])
    )

    uniq_s = u_pl["search_id"].unique().to_list()
    u_pl = u_pl.join(
        make_bucket_map(uniq_s, n_buckets, salt_tag), on="search_id", how="left"
    )

    valid_u = pl.col("user_logcat_median_view_price_7d").is_not_null() & (
        pl.col("user_views_7d") > 5
    )
    u_pl = u_pl.with_columns(
        pl.when(valid_u)
        .then(
            pl.concat_str(
                [
                    pl.col("day").cast(pl.String),
                    pl.col("bucket").cast(pl.String),
                    pl.col("location_id").cast(pl.String),
                    pl.col("user_views_7d").cast(pl.Int64).cast(pl.String),
                    pl.col("user_logcat_views_7d").cast(pl.Int64).cast(pl.String),
                    pl.col("user_logcat_median_view_price_7d").round(1).cast(pl.String),
                ],
                separator="_",
            )
        )
        .otherwise(pl.col("search_id"))
        .alias("pseudo_user")
    )

    keep_s = set(target_fe["search_id"].unique().tolist())

    if allow_batch:
        u_pl = (
            u_pl.sort(
                ["pseudo_user", "item_id", "user_logcat_hours_since_view", "search_id"]
            )
            .with_columns(
                [
                    pl.col("search_id")
                    .n_unique()
                    .over("pseudo_user")
                    .cast(pl.Int16)
                    .alias("u_sess_n_searches"),
                    pl.len()
                    .over(["pseudo_user", "item_id"])
                    .cast(pl.Int16)
                    .alias("u_item_cnt"),
                    pl.int_range(0, pl.len())
                    .over(["pseudo_user", "item_id"])
                    .cast(pl.Int16)
                    .alias("u_item_idx"),
                    pl.col("pctr_rel")
                    .shift(-1)
                    .over(["pseudo_user", "item_id"])
                    .alias("_u_next_rel"),
                    pl.col("user_logcat_hours_since_view")
                    .shift(-1)
                    .over(["pseudo_user", "item_id"])
                    .alias("_u_next_hr"),
                    (
                        pl.col("log_price")
                        - pl.col("log_price").median().over("pseudo_user")
                    )
                    .cast(pl.Float32)
                    .alias("u_sess_price_diff"),
                ]
            )
            .with_columns(
                [
                    (pl.col("u_item_idx") == 0).cast(pl.Int8).alias("u_item_is_first"),
                    (pl.col("u_item_idx") == pl.col("u_item_cnt") - 1)
                    .cast(pl.Int8)
                    .alias("u_item_is_last"),
                    (pl.col("_u_next_rel") - pl.col("pctr_rel"))
                    .cast(pl.Float32)
                    .alias("u_item_d_pctr_after"),
                    (
                        (pl.col("_u_next_hr") - pl.col("user_logcat_hours_since_view"))
                        * 60.0
                    )
                    .cast(pl.Float32)
                    .alias("u_item_dt_next_min"),
                ]
            )
            .drop(["_u_next_rel", "_u_next_hr"])
        )
        u_queries = u_pl.group_by("pseudo_user").agg(
            pl.col("q_norm").unique().head(8).str.join(" ").alias("u_sess_q")
        )
        u_sub = u_pl.join(u_queries, on="pseudo_user", how="left").filter(
            pl.col("search_id").is_in(keep_s)
        )
        del u_pl, u_queries
        cols_out = F2_BATCH_COLS
    else:
        u_sub = (
            u_pl.sort(
                ["pseudo_user", "item_id", "user_logcat_hours_since_view", "search_id"]
            )
            .with_columns(
                [
                    pl.int_range(0, pl.len())
                    .over(["pseudo_user", "item_id"])
                    .cast(pl.Int16)
                    .alias("u_item_idx"),
                    (
                        pl.col("log_price")
                        - pl.col("log_price").cum_sum().over("pseudo_user")
                        / (pl.int_range(1, pl.len() + 1).over("pseudo_user"))
                    )
                    .cast(pl.Float32)
                    .alias("u_sess_price_diff"),
                    pl.col("q_norm").alias("u_sess_q"),
                ]
            )
            .with_columns(
                (pl.col("u_item_idx") == 0).cast(pl.Int8).alias("u_item_is_first")
            )
            .filter(pl.col("search_id").is_in(keep_s))
        )
        del u_pl
        cols_out = F2_CAUSAL_COLS

    uq_s, qi_s = np.unique(u_sub["u_sess_q"].to_list(), return_inverse=True)
    ut_s, ti_s = np.unique(u_sub["t_norm"].to_list(), return_inverse=True)
    Qm_s = vec_c.transform(uq_s)
    Tm_s = vec_c.transform(ut_s)
    del uq_s, ut_s

    cos_u_sess = np.zeros(len(u_sub), dtype=np.float32)
    for i in range(0, len(u_sub), 50_000):
        sl = slice(i, min(i + 50_000, len(u_sub)))
        cos_u_sess[sl] = np.asarray(
            Qm_s[qi_s[sl]].multiply(Tm_s[ti_s[sl]]).sum(axis=1)
        ).ravel()
    del Qm_s, Tm_s, qi_s, ti_s

    u_sub = u_sub.with_columns(pl.Series("u_sess_q_cos_char", cos_u_sess)).with_columns(
        (
            (
                pl.col("u_sess_q_cos_char")
                - pl.col("u_sess_q_cos_char").mean().over("search_id")
            )
            / (pl.col("u_sess_q_cos_char").std().over("search_id").fill_null(0) + 1e-6)
        )
        .cast(pl.Float32)
        .alias("u_sess_q_cos_z_s")
    )
    f2_pd = u_sub.select(["search_id", "item_id"] + cols_out).to_pandas()
    del u_sub
    add_cols_checked(target_fe, f2_pd, cols_out)
    del f2_pd
    gc.collect()
