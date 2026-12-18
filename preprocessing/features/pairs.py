"""Search pairs with overlapping candidate sets."""

import pandas as pd
import polars as pl

from preprocessing.dataset import add_cols_checked
from preprocessing.features.dynamics import make_bucket_map

PAIR_S2_COLS = [
    "pair_matches",
    "pair_ld_max",
    "pair_ld_res_max",
    "pair_ld_norm_max",
    "pair_dt_min",
]


def add_pair_features(
    full_df: pd.DataFrame,
    target_fe: pd.DataFrame,
    n_buckets: int = 3,
    salt_tag: str = "orig",
) -> None:
    src = pl.from_pandas(
        full_df[
            [
                "search_id",
                "item_id",
                "day",
                "category",
                "pctr",
                "item_age_days",
                "user_known",
                "user_views_7d",
                "user_logcat_views_7d",
                "user_logcat_median_view_price_7d",
                "user_logcat_hours_since_view",
            ]
        ]
    )
    src = src.join(
        make_bucket_map(src["search_id"].unique().to_list(), n_buckets, salt_tag),
        on="search_id",
        how="left",
    )
    src = src.with_row_index("idx").with_columns(
        pl.col("search_id").rle_id().alias("s")
    )

    keys = [
        "day",
        "bucket",
        "user_known",
        "user_views_7d",
        "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
        "category",
        "item_id",
    ]
    x = (
        src.filter(
            pl.col("user_logcat_median_view_price_7d").is_not_null()
            & (pl.col("user_views_7d") >= 5)
        )
        .select(
            [
                "idx",
                "search_id",
                "item_id",
                "s",
                pl.struct(keys).hash().alias("key"),
                "item_age_days",
                "pctr",
                "user_logcat_hours_since_view",
            ]
        )
        .filter(pl.len().over("key") > 1)
    )
    z = (
        x.join(
            x.select(
                [
                    "idx",
                    "s",
                    "key",
                    "item_age_days",
                    "pctr",
                    "user_logcat_hours_since_view",
                ]
            ),
            on="key",
            suffix="2",
        )
        .filter((pl.col("idx") != pl.col("idx2")) & (pl.col("s") != pl.col("s2")))
        .with_columns(
            [
                pl.coalesce(
                    (
                        pl.col("user_logcat_hours_since_view2")
                        - pl.col("user_logcat_hours_since_view")
                    )
                    * 3600.0,
                    (pl.col("item_age_days2") - pl.col("item_age_days")) * 86400.0,
                ).alias("dt"),
                (
                    (pl.col("item_age_days2") - pl.col("item_age_days")) * 86400.0
                    - (
                        pl.col("user_logcat_hours_since_view2")
                        - pl.col("user_logcat_hours_since_view")
                    )
                    * 3600.0
                )
                .abs()
                .alias("ds"),
                ((pl.col("pctr2") + 5e-4) / (pl.col("pctr") + 5e-4)).log().alias("ld"),
            ]
        )
        .filter(
            (pl.col("ds").fill_null(0.0) < 20.0)
            & (pl.col("dt") >= 0.0)
            & (pl.col("dt") < 18000.0)
        )
    )
    pair = ["s", "s2"]
    z = (
        z.with_columns(
            [
                pl.len().over(pair).cast(pl.Float32).alias("matches"),
                pl.col("ld").median().over(pair).alias("_rmed"),
            ]
        )
        .with_columns((pl.col("ld") - pl.col("_rmed")).alias("_res"))
        .with_columns((pl.col("_res").abs().median().over(pair) + 1e-3).alias("_mad"))
        .with_columns((pl.col("_res") / pl.col("_mad")).alias("_norm"))
    )
    agg = z.group_by(["search_id", "item_id"]).agg(
        [
            pl.col("matches").max().cast(pl.Float32).alias("pair_matches"),
            pl.col("ld").max().cast(pl.Float32).alias("pair_ld_max"),
            pl.col("_res").max().cast(pl.Float32).alias("pair_ld_res_max"),
            pl.col("_norm").max().cast(pl.Float32).alias("pair_ld_norm_max"),
            pl.col("dt").min().cast(pl.Float32).alias("pair_dt_min"),
        ]
    )
    out_pd = target_fe[["search_id", "item_id"]].merge(
        agg.to_pandas(), on=["search_id", "item_id"], how="left", sort=False
    )
    add_cols_checked(target_fe, out_pd, PAIR_S2_COLS)
    del src, x, z, agg, out_pd


def build_pair_context(
    full_df: pd.DataFrame, n_buckets: int = 3, salt_tag: str = "orig"
) -> pd.DataFrame:
    src = pl.from_pandas(
        full_df[
            [
                "search_id",
                "item_id",
                "day",
                "category",
                "pctr",
                "item_age_days",
                "price",
                "query",
                "user_known",
                "user_views_7d",
                "user_logcat_views_7d",
                "user_logcat_median_view_price_7d",
                "user_logcat_hours_since_view",
            ]
        ]
    )
    src = src.join(
        make_bucket_map(src["search_id"].unique().to_list(), n_buckets, salt_tag),
        on="search_id",
        how="left",
    )
    src = src.with_row_index("idx").with_columns(
        [
            pl.col("search_id").rle_id().alias("s"),
            pl.col("pctr").mean().over("search_id").cast(pl.Float32).alias("m"),
            pl.len().over("search_id").cast(pl.Float32).alias("n"),
            pl.col("pctr")
            .rank(descending=True)
            .over("search_id")
            .cast(pl.Float32)
            .alias("r"),
            pl.col("query").fill_null("").str.to_lowercase().hash().alias("qh"),
        ]
    )
    keys = [
        "day",
        "bucket",
        "user_known",
        "user_views_7d",
        "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
        "category",
        "item_id",
    ]
    x = src.select(
        [
            "idx",
            "search_id",
            "item_id",
            "s",
            pl.struct(keys).hash().alias("key"),
            "item_age_days",
            "pctr",
            "user_logcat_hours_since_view",
            "price",
            "m",
            "n",
            "r",
            "qh",
        ]
    ).filter(pl.len().over("key") > 1)
    z_all = (
        x.join(
            x.select(
                [
                    "idx",
                    "s",
                    "key",
                    "item_age_days",
                    "pctr",
                    "user_logcat_hours_since_view",
                    "price",
                    "m",
                    "r",
                    "qh",
                ]
            ),
            on="key",
            suffix="2",
        )
        .filter((pl.col("idx") != pl.col("idx2")) & (pl.col("s") != pl.col("s2")))
        .with_columns(
            [
                pl.coalesce(
                    (
                        pl.col("user_logcat_hours_since_view2")
                        - pl.col("user_logcat_hours_since_view")
                    )
                    * 3600.0,
                    (pl.col("item_age_days2") - pl.col("item_age_days")) * 86400.0,
                ).alias("dt"),
                (
                    (pl.col("item_age_days2") - pl.col("item_age_days")) * 86400.0
                    - (
                        pl.col("user_logcat_hours_since_view2")
                        - pl.col("user_logcat_hours_since_view")
                    )
                    * 3600.0
                )
                .abs()
                .alias("ds"),
                ((pl.col("pctr2") + 5e-4) / (pl.col("pctr") + 5e-4)).log().alias("ld"),
                (pl.col("pctr2") - pl.col("pctr")).alias("dp"),
                (
                    (
                        pl.col("pctr2").clip(1e-4, 1 - 1e-4)
                        / (1 - pl.col("pctr2").clip(1e-4, 1 - 1e-4))
                    ).log()
                    - (
                        pl.col("pctr").clip(1e-4, 1 - 1e-4)
                        / (1 - pl.col("pctr").clip(1e-4, 1 - 1e-4))
                    ).log()
                ).alias("logit_d"),
                (pl.col("qh") == pl.col("qh2")).cast(pl.Float32).alias("sameq"),
                (pl.col("price") != pl.col("price2")).cast(pl.Float32).alias("pr_chg"),
                (pl.col("r") - pl.col("r2")).alias("dr"),
            ]
        )
        .filter((pl.col("ds").fill_null(0.0) < 20.0) & (pl.col("dt").abs() < 18000.0))
    )

    prev_agg = (
        z_all.filter(pl.col("dt") < 0.0)
        .with_columns(
            (pl.col("ld") - pl.col("ld").median().over(["s", "s2"])).alias("_pres")
        )
        .group_by(["search_id", "item_id"])
        .agg(
            [
                pl.len().cast(pl.Float32).alias("rp_prev_cnt"),
                pl.col("ld").mean().cast(pl.Float32).alias("rp_prev_ld_mean"),
                pl.col("_pres").mean().cast(pl.Float32).alias("rp_prev_res_mean"),
            ]
        )
    )

    pair = ["s", "s2"]
    z = (
        z_all.filter(pl.col("dt") >= 0.0)
        .sort("dt")
        .with_columns(
            [
                pl.len().over(pair).cast(pl.Float32).alias("matches"),
                pl.col("ld").median().over(pair).alias("_rmed"),
                pl.col("ld").max().over(pair).alias("_rmax"),
                pl.col("ld").min().over(pair).alias("_rmin"),
                pl.col("ld").std().over(pair).fill_null(0.0).alias("_rstd"),
                pl.col("dp").median().over(pair).alias("_pmed"),
                pl.col("logit_d").median().over(pair).alias("_lmed"),
                pl.col("pctr").mean().over(pair).alias("_mp"),
                pl.col("pctr2").mean().over(pair).alias("_mp2"),
                pl.col("pctr").var().over(pair).fill_null(0.0).alias("_vp"),
                pl.cov("pctr", "pctr2").over(pair).fill_null(0.0).alias("_cov"),
            ]
        )
        .with_columns(
            [
                (pl.col("matches") / pl.col("n")).alias("match_frac"),
                (pl.col("ld") - pl.col("_rmed")).alias("res"),
                (pl.col("ld") - pl.col("_rmax")).alias("ld_vs_rmax"),
                (pl.col("ld") - pl.col("_rmin")).alias("ld_vs_rmin"),
                ((pl.col("ld") - pl.col("_rmed")) / (pl.col("_rstd") + 1e-4)).alias(
                    "zval"
                ),
                (pl.col("dp") - pl.col("_pmed")).alias("dres"),
                (pl.col("logit_d") - pl.col("_lmed")).alias("logit_res"),
                (
                    pl.col("ld") - ((pl.col("m2") + 1e-5) / (pl.col("m") + 1e-5)).log()
                ).alias("adj"),
                (
                    (pl.col("pctr2") - pl.col("pctr"))
                    / (pl.col("pctr2") + pl.col("pctr") + 1e-4)
                ).alias("signed"),
                (pl.col("pctr2") / (pl.col("m2") + 1e-5)).alias("pfrac2"),
                ((pl.col("_cov") + 1e-5) / (pl.col("_vp") + 1e-5)).alias("_slope"),
                (pl.col("ld") > 0.04).sum().over(pair).cast(pl.Float32).alias("nup"),
                (pl.col("ld") < -0.04).sum().over(pair).cast(pl.Float32).alias("ndown"),
            ]
        )
        .with_columns(
            [
                (
                    (pl.col("pctr2") - pl.col("_mp2"))
                    - pl.col("_slope") * (pl.col("pctr") - pl.col("_mp"))
                ).alias("err"),
                (pl.col("res").abs().median().over(pair) + 1e-3).alias("_mad"),
                pl.col("res").quantile(0.25).over(pair).alias("_q25"),
                pl.col("res").quantile(0.75).over(pair).alias("_q75"),
            ]
        )
        .with_columns(
            [
                (pl.col("res") / pl.col("_mad")).alias("robust"),
                (
                    (pl.col("res") - pl.col("_q25"))
                    / (pl.col("_q75") - pl.col("_q25") + 1e-3)
                ).alias("near"),
                (
                    pl.col("err") / (pl.col("err").abs().median().over(pair) + 1e-4)
                ).alias("errz"),
                (pl.col("res").rank().over(pair) / pl.col("matches")).alias("res_rk"),
                pl.len().over("idx").cast(pl.Float32).alias("pair_cnt"),
            ]
        )
    )
    agg = (
        z.group_by(["search_id", "item_id"])
        .agg(
            [
                pl.col("matches").max().cast(pl.Float32).alias("rp_matches_max"),
                pl.col("match_frac").max().cast(pl.Float32).alias("rp_match_frac_max"),
                pl.col("pair_cnt").first().cast(pl.Float32).alias("rp_cnt"),
                pl.col("dt").min().cast(pl.Float32).alias("rp_dt_min"),
                pl.col("dt").max().cast(pl.Float32).alias("rp_dt_max"),
                pl.col("sameq").first().cast(pl.Float32).alias("rp_sameq_first"),
                pl.col("pr_chg").max().cast(pl.Float32).alias("rp_pr_chg"),
                pl.col("nup").first().cast(pl.Float32).alias("rp_nup_first"),
                pl.col("ndown").first().cast(pl.Float32).alias("rp_ndown_first"),
                pl.col("ld").first().cast(pl.Float32).alias("rp_ld_first"),
                pl.col("ld").max().cast(pl.Float32).alias("rp_ld_max"),
                pl.col("ld").min().cast(pl.Float32).alias("rp_ld_min"),
                pl.col("ld_vs_rmax").max().cast(pl.Float32).alias("rp_ld_vs_rmax"),
                pl.col("ld_vs_rmin").max().cast(pl.Float32).alias("rp_ld_vs_rmin"),
                pl.col("zval").max().cast(pl.Float32).alias("rp_zval_max"),
                pl.col("near").max().cast(pl.Float32).alias("rp_near_max"),
                pl.col("dp").first().cast(pl.Float32).alias("rp_dp_first"),
                pl.col("dp").max().cast(pl.Float32).alias("rp_dp_max"),
                pl.col("res").first().cast(pl.Float32).alias("rp_res_first"),
                pl.col("res").max().cast(pl.Float32).alias("rp_res_max"),
                pl.col("res").min().cast(pl.Float32).alias("rp_res_min"),
                pl.col("robust").first().cast(pl.Float32).alias("rp_robust_first"),
                pl.col("robust").max().cast(pl.Float32).alias("rp_robust_max"),
                pl.col("logit_res").first().cast(pl.Float32).alias("rp_lres_first"),
                pl.col("logit_res").max().cast(pl.Float32).alias("rp_lres_max"),
                pl.col("err").first().cast(pl.Float32).alias("rp_err_first"),
                pl.col("err").max().cast(pl.Float32).alias("rp_err_max"),
                pl.col("errz").first().cast(pl.Float32).alias("rp_errz_first"),
                pl.col("errz").max().cast(pl.Float32).alias("rp_errz_max"),
                pl.col("adj").first().cast(pl.Float32).alias("rp_adj_first"),
                pl.col("adj").max().cast(pl.Float32).alias("rp_adj_max"),
                pl.col("dr").first().cast(pl.Float32).alias("rp_dr_first"),
                pl.col("dr").max().cast(pl.Float32).alias("rp_dr_max"),
                pl.col("signed").max().cast(pl.Float32).alias("rp_signed_max"),
                pl.col("pfrac2").max().cast(pl.Float32).alias("rp_pfrac2_max"),
                pl.col("res_rk").max().cast(pl.Float32).alias("rp_res_rk_max"),
            ]
        )
        .join(prev_agg, on=["search_id", "item_id"], how="left")
    )
    return agg.to_pandas()
