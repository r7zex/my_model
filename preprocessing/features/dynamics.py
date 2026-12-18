"""Intraday exposures, relative logits and time gaps."""

import zlib

import numpy as np
import pandas as pd
import polars as pl

from preprocessing.dataset import add_cols_checked

DYN_BATCH_COLS = [
    "item_day_cnt",
    "item_day_idx",
    "item_day_rel_pos",
    "item_has_after",
    "item_has_before",
    "dt_next_hours",
    "dt_prev_hours",
    "d_pctr_next",
    "d_pctr_prev",
    "d_pctr_rel_next",
    "d_pctr_rel_prev",
    "d_pctr_rel_max_after",
    "d_pctr_rel_max_before",
    "d_pctr_rel_after_mean",
    "d_pctr_rel_before_mean",
    "d_pctr_rel_other_mean",
    "d_pctr_raw_after_mean",
    "d_pctr_raw_other_mean",
    "d_pctr_rel_after_diff_search",
    "d_pctr_rel_other_diff_search",
]
DYN_CAUSAL_COLS = [
    "item_day_idx",
    "item_has_before",
    "dt_prev_hours",
    "d_pctr_prev",
    "d_pctr_rel_prev",
    "d_pctr_rel_max_before",
    "d_pctr_rel_before_mean",
]


def make_bucket_map(
    search_ids: list[str], n_buckets: int, salt_tag: str = "orig"
) -> pl.DataFrame:
    if n_buckets <= 1:
        return pl.DataFrame(
            {
                "search_id": search_ids,
                "bucket": np.zeros(len(search_ids), dtype=np.int8),
            }
        )
    if salt_tag == "orig":
        buckets = [zlib.crc32(s.encode("utf-8")) % n_buckets for s in search_ids]
    else:
        buckets = [
            zlib.crc32(f"{s}_{salt_tag}".encode("utf-8")) % n_buckets
            for s in search_ids
        ]
    return pl.DataFrame(
        {"search_id": search_ids, "bucket": np.asarray(buckets, dtype=np.int8)}
    )


def compute_intraday_pctr_features(
    full_df: pd.DataFrame,
    n_buckets: int = 3,
    allow_batch: bool = True,
    salt_tag: str = "orig",
) -> pd.DataFrame:

    base_pl = pl.from_pandas(
        full_df[["search_id", "item_id", "day", "pctr", "item_age_days"]]
    )
    uniq_s = base_pl["search_id"].unique().to_list()
    base_pl = base_pl.join(
        make_bucket_map(uniq_s, n_buckets, salt_tag), on="search_id", how="left"
    )

    grp = ["day", "bucket", "item_id"]
    work = (
        base_pl.with_columns(
            (pl.col("pctr") - pl.col("pctr").mean().over("search_id"))
            .cast(pl.Float32)
            .alias("pctr_rel")
        )
        .sort(["day", "bucket", "item_id", "item_age_days", "search_id"])
        .with_columns(
            [
                pl.int_range(0, pl.len())
                .over(grp)
                .cast(pl.Int16)
                .alias("item_day_idx"),
                pl.col("pctr").shift(1).over(grp).alias("pctr_prev"),
                pl.col("pctr_rel").shift(1).over(grp).alias("pctr_rel_prev"),
                pl.col("item_age_days").shift(1).over(grp).alias("age_prev"),
                pl.col("pctr_rel").cum_sum().over(grp).alias("csum_rel"),
                pl.col("pctr_rel").cum_max().shift(1).over(grp).alias("max_before_rel"),
            ]
        )
        .with_columns(
            [
                (pl.col("item_day_idx") > 0).cast(pl.Int8).alias("item_has_before"),
                ((pl.col("item_age_days") - pl.col("age_prev")) * 24.0)
                .cast(pl.Float32)
                .alias("dt_prev_hours"),
                (pl.col("pctr") - pl.col("pctr_prev"))
                .cast(pl.Float32)
                .alias("d_pctr_prev"),
                (pl.col("pctr_rel") - pl.col("pctr_rel_prev"))
                .cast(pl.Float32)
                .alias("d_pctr_rel_prev"),
                (pl.col("pctr_rel") - pl.col("max_before_rel"))
                .cast(pl.Float32)
                .alias("d_pctr_rel_max_before"),
                pl.when(pl.col("item_day_idx") > 0)
                .then(
                    pl.col("pctr_rel")
                    - (pl.col("csum_rel") - pl.col("pctr_rel")) / pl.col("item_day_idx")
                )
                .cast(pl.Float32)
                .alias("d_pctr_rel_before_mean"),
            ]
        )
    )

    if not allow_batch:
        return work.select(["search_id", "item_id"] + DYN_CAUSAL_COLS).to_pandas()

    feat_pl = (
        work.with_columns(
            [
                pl.len().over(grp).cast(pl.Int16).alias("item_day_cnt"),
                pl.col("pctr").shift(-1).over(grp).alias("pctr_next"),
                pl.col("pctr_rel").shift(-1).over(grp).alias("pctr_rel_next"),
                pl.col("item_age_days").shift(-1).over(grp).alias("age_next"),
                pl.col("pctr_rel").sum().over(grp).alias("tot_rel"),
                pl.col("pctr").sum().over(grp).alias("tot_raw"),
                pl.col("pctr").cum_sum().over(grp).alias("csum_raw"),
                pl.col("pctr_rel")
                .reverse()
                .cum_max()
                .reverse()
                .shift(-1)
                .over(grp)
                .alias("max_after_rel"),
            ]
        )
        .with_columns(
            [
                (
                    pl.col("item_day_idx")
                    / (pl.col("item_day_cnt") - 1).clip(lower_bound=1)
                )
                .cast(pl.Float32)
                .alias("item_day_rel_pos"),
                (pl.col("item_day_idx") < pl.col("item_day_cnt") - 1)
                .cast(pl.Int8)
                .alias("item_has_after"),
                ((pl.col("age_next") - pl.col("item_age_days")) * 24.0)
                .cast(pl.Float32)
                .alias("dt_next_hours"),
                (pl.col("pctr_next") - pl.col("pctr"))
                .cast(pl.Float32)
                .alias("d_pctr_next"),
                (pl.col("pctr_rel_next") - pl.col("pctr_rel"))
                .cast(pl.Float32)
                .alias("d_pctr_rel_next"),
                (pl.col("max_after_rel") - pl.col("pctr_rel"))
                .cast(pl.Float32)
                .alias("d_pctr_rel_max_after"),
                pl.when(pl.col("item_day_cnt") - 1 - pl.col("item_day_idx") > 0)
                .then(
                    (pl.col("tot_rel") - pl.col("csum_rel"))
                    / (pl.col("item_day_cnt") - 1 - pl.col("item_day_idx"))
                    - pl.col("pctr_rel")
                )
                .cast(pl.Float32)
                .alias("d_pctr_rel_after_mean"),
                pl.when(pl.col("item_day_cnt") > 1)
                .then(
                    pl.col("pctr_rel")
                    - (pl.col("tot_rel") - pl.col("pctr_rel"))
                    / (pl.col("item_day_cnt") - 1)
                )
                .cast(pl.Float32)
                .alias("d_pctr_rel_other_mean"),
                pl.when(pl.col("item_day_cnt") - 1 - pl.col("item_day_idx") > 0)
                .then(
                    (pl.col("tot_raw") - pl.col("csum_raw"))
                    / (pl.col("item_day_cnt") - 1 - pl.col("item_day_idx"))
                    - pl.col("pctr")
                )
                .cast(pl.Float32)
                .alias("d_pctr_raw_after_mean"),
                pl.when(pl.col("item_day_cnt") > 1)
                .then(
                    pl.col("pctr")
                    - (pl.col("tot_raw") - pl.col("pctr"))
                    / (pl.col("item_day_cnt") - 1)
                )
                .cast(pl.Float32)
                .alias("d_pctr_raw_other_mean"),
            ]
        )
        .with_columns(
            [
                (
                    pl.col("d_pctr_rel_after_mean")
                    - pl.col("d_pctr_rel_after_mean").mean().over("search_id")
                )
                .cast(pl.Float32)
                .alias("d_pctr_rel_after_diff_search"),
                (
                    pl.col("d_pctr_rel_other_mean")
                    - pl.col("d_pctr_rel_other_mean").mean().over("search_id")
                )
                .cast(pl.Float32)
                .alias("d_pctr_rel_other_diff_search"),
            ]
        )
    )
    return feat_pl.select(["search_id", "item_id"] + DYN_BATCH_COLS).to_pandas()


DYN_V2_COLS = [
    "d_logit_next",
    "d_logit_prev",
    "d_logit_after_mean",
    "d_logit_other_mean",
    "d_logit_after_diff_s",
    "d_logit_next_diff_s",
    "d_pctr_next_diff_s",
    "d_logit_vel_next",
    "item_day_med_dt_h",
    "dt_next_vs_med_ratio",
    "dt_prev_vs_med_ratio",
]
PAST_DT_COLS = ["item_past_med_dt_h", "dt_next_vs_past_med"]


def add_logit_and_interval_features(
    full_df: pd.DataFrame,
    target_fe: pd.DataFrame,
    n_buckets: int = 3,
    salt_tag: str = "orig",
) -> None:
    base_pl = pl.from_pandas(
        full_df[["search_id", "item_id", "day", "pctr", "item_age_days"]]
    )
    uniq_s = base_pl["search_id"].unique().to_list()
    base_pl = base_pl.join(
        make_bucket_map(uniq_s, n_buckets, salt_tag), on="search_id", how="left"
    )

    grp = ["day", "bucket", "item_id"]
    out_pl = (
        base_pl.with_columns(
            [
                (
                    pl.col("pctr").clip(1e-6, 1.0 - 1e-6)
                    / (1.0 - pl.col("pctr").clip(1e-6, 1.0 - 1e-6))
                )
                .log()
                .cast(pl.Float32)
                .alias("_l"),
                (pl.col("pctr") - pl.col("pctr").mean().over("search_id"))
                .cast(pl.Float32)
                .alias("_pr"),
            ]
        )
        .with_columns(
            (pl.col("_l") - pl.col("_l").mean().over("search_id"))
            .cast(pl.Float32)
            .alias("_lr")
        )
        .sort(["day", "bucket", "item_id", "item_age_days", "search_id"])
        .with_columns(
            [
                pl.len().over(grp).alias("_cnt"),
                pl.int_range(0, pl.len()).over(grp).alias("_idx"),
                pl.col("_lr").shift(-1).over(grp).alias("_lr_next"),
                pl.col("_lr").shift(1).over(grp).alias("_lr_prev"),
                pl.col("_pr").shift(-1).over(grp).alias("_pr_next"),
                pl.col("_lr").cum_sum().over(grp).alias("_csum_l"),
                pl.col("_lr").sum().over(grp).alias("_tot_l"),
                (
                    (
                        pl.col("item_age_days").shift(-1).over(grp)
                        - pl.col("item_age_days")
                    )
                    * 24.0
                )
                .cast(pl.Float32)
                .alias("_dt_n"),
                (
                    (
                        pl.col("item_age_days")
                        - pl.col("item_age_days").shift(1).over(grp)
                    )
                    * 24.0
                )
                .cast(pl.Float32)
                .alias("_dt_p"),
            ]
        )
        .with_columns(
            [
                (pl.col("_lr_next") - pl.col("_lr"))
                .cast(pl.Float32)
                .alias("d_logit_next"),
                (pl.col("_lr") - pl.col("_lr_prev"))
                .cast(pl.Float32)
                .alias("d_logit_prev"),
                (pl.col("_pr_next") - pl.col("_pr")).cast(pl.Float32).alias("_dpr_n"),
                pl.when(pl.col("_cnt") - 1 - pl.col("_idx") > 0)
                .then(
                    (pl.col("_tot_l") - pl.col("_csum_l"))
                    / (pl.col("_cnt") - 1 - pl.col("_idx"))
                    - pl.col("_lr")
                )
                .cast(pl.Float32)
                .alias("d_logit_after_mean"),
                pl.when(pl.col("_cnt") > 1)
                .then(
                    pl.col("_lr")
                    - (pl.col("_tot_l") - pl.col("_lr")) / (pl.col("_cnt") - 1)
                )
                .cast(pl.Float32)
                .alias("d_logit_other_mean"),
                pl.col("_dt_p")
                .median()
                .over(grp)
                .cast(pl.Float32)
                .alias("item_day_med_dt_h"),
            ]
        )
        .with_columns(
            [
                (
                    pl.col("d_logit_after_mean")
                    - pl.col("d_logit_after_mean").mean().over("search_id")
                )
                .cast(pl.Float32)
                .alias("d_logit_after_diff_s"),
                (
                    pl.col("d_logit_next")
                    - pl.col("d_logit_next").mean().over("search_id")
                )
                .cast(pl.Float32)
                .alias("d_logit_next_diff_s"),
                (pl.col("_dpr_n") - pl.col("_dpr_n").mean().over("search_id"))
                .cast(pl.Float32)
                .alias("d_pctr_next_diff_s"),
                (
                    pl.col("d_logit_next")
                    / (pl.col("_dt_n").clip(lower_bound=0.0) + 1e-3).log1p()
                )
                .cast(pl.Float32)
                .alias("d_logit_vel_next"),
                (pl.col("_dt_n") / (pl.col("item_day_med_dt_h") + 1e-3))
                .cast(pl.Float32)
                .alias("dt_next_vs_med_ratio"),
                (pl.col("_dt_p") / (pl.col("item_day_med_dt_h") + 1e-3))
                .cast(pl.Float32)
                .alias("dt_prev_vs_med_ratio"),
            ]
        )
        .select(["search_id", "item_id"] + DYN_V2_COLS)
        .to_pandas()
    )
    add_cols_checked(target_fe, out_pl, DYN_V2_COLS)
    del base_pl, out_pl


def add_past_median_interval(
    train_full: pd.DataFrame,
    tr_fe: pd.DataFrame,
    eval_full: pd.DataFrame | None = None,
    ev_fe: pd.DataFrame | None = None,
    n_buckets_tr: int = 3,
    n_buckets_eval: int = 3,
    salt_tag: str = "orig",
) -> None:

    tr_pl = pl.from_pandas(train_full[["search_id", "item_id", "day", "item_age_days"]])
    tr_pl = tr_pl.join(
        make_bucket_map(tr_pl["search_id"].unique().to_list(), n_buckets_tr, salt_tag),
        on="search_id",
        how="left",
    )
    tr_pl = tr_pl.sort(
        ["day", "bucket", "item_id", "item_age_days", "search_id"]
    ).with_columns(
        (
            (
                pl.col("item_age_days")
                - pl.col("item_age_days").shift(1).over(["day", "bucket", "item_id"])
            )
            * 24.0
        )
        .cast(pl.Float32)
        .alias("_dt_p")
    )
    parts = []
    for d in sorted(train_full["day"].unique().tolist()):
        past = tr_pl.filter((pl.col("day") < d) & pl.col("_dt_p").is_not_null())
        if past.height == 0:
            continue
        med_d = (
            past.group_by(["bucket", "item_id"])
            .agg(pl.col("_dt_p").median().cast(pl.Float32).alias("item_past_med_dt_h"))
            .with_columns(pl.lit(d).cast(pl.Int64).alias("day"))
        )
        parts.append(med_d)
    if parts:
        all_med = pl.concat(parts)
        tr_out = (
            tr_pl.select(["search_id", "item_id", "bucket", "day"])
            .join(all_med, on=["bucket", "item_id", "day"], how="left")
            .select(["search_id", "item_id", "item_past_med_dt_h"])
            .to_pandas()
        )
    else:
        tr_out = (
            tr_pl.select(["search_id", "item_id"])
            .with_columns(pl.lit(None).cast(pl.Float32).alias("item_past_med_dt_h"))
            .to_pandas()
        )
    add_cols_checked(tr_fe, tr_out, ["item_past_med_dt_h"])
    tr_fe["dt_next_vs_past_med"] = (
        tr_fe["dt_next_hours"] / (tr_fe["item_past_med_dt_h"] + 1e-3)
    ).astype(np.float32)

    if eval_full is not None and ev_fe is not None:
        ev_pl = pl.from_pandas(eval_full[["search_id", "item_id", "day"]])
        ev_pl = ev_pl.join(
            make_bucket_map(
                ev_pl["search_id"].unique().to_list(), n_buckets_eval, salt_tag
            ),
            on="search_id",
            how="left",
        )
        valid_past = tr_pl.filter(pl.col("_dt_p").is_not_null())
        if n_buckets_eval == n_buckets_tr and n_buckets_tr > 1:
            ref = valid_past.group_by(["bucket", "item_id"]).agg(
                pl.col("_dt_p").median().cast(pl.Float32).alias("item_past_med_dt_h")
            )
            ev_out = (
                ev_pl.join(ref, on=["bucket", "item_id"], how="left")
                .select(["search_id", "item_id", "item_past_med_dt_h"])
                .to_pandas()
            )
        else:
            ref = valid_past.group_by("item_id").agg(
                pl.col("_dt_p").median().cast(pl.Float32).alias("item_past_med_dt_h")
            )
            ev_out = (
                ev_pl.join(ref, on="item_id", how="left")
                .select(["search_id", "item_id", "item_past_med_dt_h"])
                .to_pandas()
            )
        add_cols_checked(ev_fe, ev_out, ["item_past_med_dt_h"])
        ev_fe["dt_next_vs_past_med"] = (
            ev_fe["dt_next_hours"] / (ev_fe["item_past_med_dt_h"] + 1e-3)
        ).astype(np.float32)
    del tr_pl
