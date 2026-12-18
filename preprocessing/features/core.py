"""Candidate attributes, search context and alignment checks."""

import numpy as np
import pandas as pd
import polars as pl

from preprocessing.dataset import add_cols_checked
from preprocessing.features.text import normalize_text_expr

RAW_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "category",
    "location_id",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def filter_pos_searches(df: pd.DataFrame) -> pd.DataFrame:
    pos_mask = df.groupby("search_id")["target"].transform("max") > 0
    return df.loc[pos_mask].sort_values(["search_id", "item_id"]).reset_index(drop=True)


STRUCT_NAN_COLS = [
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def _loc_group(s: pd.Series) -> np.ndarray:
    return np.select(
        [(s >= 100_000) & (s < 200_000), (s >= 600_000) & (s < 700_000)],
        [0, 1],
        default=2,
    ).astype(np.int8)


def fit_candidate_stats(df_train: pd.DataFrame) -> dict:
    tmp = df_train[RAW_FEATURES].copy()
    tmp["loc_group"] = _loc_group(tmp["location_id"])
    tmp["log_price"] = np.log1p(tmp["price"].clip(lower=0))
    tmp["log_age"] = np.log1p(tmp["item_age_days"].clip(lower=0))
    tmp["abs_price_vs_user"] = tmp["price_vs_user_logcat_median_7d"].abs()
    return {
        "medians": tmp[RAW_FEATURES + ["abs_price_vs_user"]].median(),
        "cat_loc_lp": tmp.groupby(["category", "loc_group"])["log_price"].median(),
        "cat_loc_la": tmp.groupby(["category", "loc_group"])["log_age"].median(),
        "cat_lp": tmp.groupby("category")["log_price"].median(),
        "cat_la": tmp.groupby("category")["log_age"].median(),
    }


def build_candidate_features(df_in: pd.DataFrame, stats: dict) -> pd.DataFrame:
    d = df_in.copy()
    g = d.groupby("search_id", sort=False)

    for c in STRUCT_NAN_COLS:
        d[f"{c}_isna"] = d[c].isna().astype(np.int8)

    d["abs_price_vs_user"] = (
        d["price_vs_user_logcat_median_7d"].abs().astype(np.float32)
    )
    d["abs_pvu_diff_search"] = (
        d["abs_price_vs_user"] - g["abs_price_vs_user"].transform("mean")
    ).astype(np.float32)
    d["abs_price_vs_user"] = (
        d["abs_price_vs_user"]
        .fillna(float(stats["medians"]["abs_price_vs_user"]))
        .astype(np.float32)
    )
    d["abs_pvu_diff_search"] = d["abs_pvu_diff_search"].fillna(0.0).astype(np.float32)

    for c in RAW_FEATURES:
        if d[c].isna().any():
            d[c] = d[c].fillna(float(stats["medians"][c]))

    d["pctr_is_zero"] = (d["pctr"] == 0).astype(np.int8)
    d["price_is_zero"] = (d["price"] == 0).astype(np.int8)
    d["price_is_one"] = (d["price"] == 1).astype(np.int8)
    d["log_price"] = np.log1p(d["price"].clip(lower=0)).astype(np.float32)
    d["log_age"] = np.log1p(d["item_age_days"].clip(lower=0)).astype(np.float32)

    p_clip = d["pctr"].clip(1e-6, 1 - 1e-6)
    d["pctr_logit"] = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
    s_pm = g["pctr"].transform("mean")
    s_ps = g["pctr"].transform("std").fillna(0) + 1e-6
    s_lm = g["pctr_logit"].transform("mean")
    s_ls = g["pctr_logit"].transform("std").fillna(0) + 1e-6

    d["search_size"] = g["pctr"].transform("size").astype(np.int16)
    d["search_pctr_mean"] = s_pm.astype(np.float32)
    d["search_pctr_std"] = s_ps.astype(np.float32)
    d["is_high_pctr_search"] = (s_pm > 0.18).astype(np.int8)
    d["pctr_rank"] = (
        g["pctr"].rank(ascending=False, method="average").astype(np.float32)
    )
    d["pctr_pct_rank"] = (d["pctr_rank"] / d["search_size"]).astype(np.float32)
    d["pctr_z"] = ((d["pctr"] - s_pm) / s_ps).astype(np.float32)
    d["pctr_logit_z"] = ((d["pctr_logit"] - s_lm) / s_ls).astype(np.float32)
    d["pctr_ratio_mean"] = (d["pctr"] / (s_pm + 1e-6)).astype(np.float32)
    d["pctr_diff_max"] = (d["pctr"] - g["pctr"].transform("max")).astype(np.float32)

    s_lpm = g["log_price"].transform("median")
    s_lps = g["log_price"].transform("std").fillna(0) + 1e-6
    d["price_pct_rank"] = (
        g["log_price"].rank(ascending=True) / d["search_size"]
    ).astype(np.float32)
    d["lp_diff_search_med"] = (d["log_price"] - s_lpm).astype(np.float32)
    d["lp_z_search"] = ((d["log_price"] - s_lpm) / s_lps).astype(np.float32)

    s_lam = g["log_age"].transform("mean")
    s_las = g["log_age"].transform("std").fillna(0) + 1e-6
    d["age_pct_rank"] = (
        g["item_age_days"].rank(ascending=True) / d["search_size"]
    ).astype(np.float32)
    d["la_z_search"] = ((d["log_age"] - s_lam) / s_las).astype(np.float32)
    d["age_diff_min"] = (
        d["item_age_days"] - g["item_age_days"].transform("min")
    ).astype(np.float32)

    loc_grp = _loc_group(d["location_id"])
    idx_cl = pd.MultiIndex.from_arrays([d["category"], loc_grp])
    cl_p = idx_cl.map(stats["cat_loc_lp"]).to_numpy(dtype=np.float32)
    cl_p = np.where(
        np.isnan(cl_p),
        d["category"].map(stats["cat_lp"]).to_numpy(dtype=np.float32),
        cl_p,
    )
    cl_a = idx_cl.map(stats["cat_loc_la"]).to_numpy(dtype=np.float32)
    cl_a = np.where(
        np.isnan(cl_a),
        d["category"].map(stats["cat_la"]).to_numpy(dtype=np.float32),
        cl_a,
    )
    d["lp_vs_cat_loc_med"] = (d["log_price"] - cl_p).astype(np.float32)
    d["la_vs_cat_loc_med"] = (d["log_age"] - cl_a).astype(np.float32)

    d["has_item_view"] = (d["user_item_views_7d"] > 0).astype(np.int8)
    d["uiv_diff_search"] = (
        d["user_item_views_7d"] - g["user_item_views_7d"].transform("mean")
    ).astype(np.float32)
    d["ulv_diff_search"] = (
        d["user_logcat_views_7d"] - g["user_logcat_views_7d"].transform("mean")
    ).astype(np.float32)
    d["ul_share_diff_search"] = (
        d["user_logcat_view_share_7d"]
        - g["user_logcat_view_share_7d"].transform("mean")
    ).astype(np.float32)
    return d


HOURS_V2_COLS = [
    "hours_item_minus_logcat",
    "ui_hours_rank_s",
    "ui_hours_diff_min_s",
    "ul_hours_diff_min_s",
    "adj_ui_recency",
    "adj_ul_recency",
    "adj_ui_recency_diff_s",
    "adj_ul_recency_diff_s",
    "cat_share_in_search",
    "is_main_cat_in_search",
    "loc_share_in_search",
    "pctr_logit_sm",
    "search_pctr_entropy",
    "pctr_gap_to_2nd",
    "pctr_x_uiv",
    "u_price_dist_abs",
    "u_price_dist_rank_s",
    "u_med_vs_search_med_lp",
]


def add_recency_and_coherence(
    df_raw: pd.DataFrame, target_fe: pd.DataFrame, is_test: bool = False
) -> None:
    src = pl.from_pandas(
        df_raw[
            [
                "search_id",
                "item_id",
                "day",
                "category",
                "location_id",
                "pctr",
                "price",
                "user_item_views_7d",
                "user_item_hours_since_view",
                "user_logcat_hours_since_view",
                "user_logcat_median_view_price_7d",
            ]
        ]
    )
    shift_expr = ((pl.col("day") - 8.0) * 24.0) if is_test else pl.lit(0.0)

    top2 = (
        src.select(["search_id", "pctr"])
        .sort(["search_id", "pctr"], descending=[False, True])
        .group_by("search_id")
        .agg(
            [
                pl.col("pctr").first().alias("_p1"),
                pl.col("pctr").slice(1, 1).first().alias("_p2"),
            ]
        )
    )

    out_pl = (
        src.join(top2, on="search_id", how="left")
        .with_columns(
            [
                (
                    pl.col("user_item_hours_since_view")
                    - pl.col("user_logcat_hours_since_view")
                )
                .cast(pl.Float32)
                .alias("hours_item_minus_logcat"),
                pl.col("user_item_hours_since_view")
                .rank(method="average")
                .over("search_id")
                .cast(pl.Float32)
                .alias("ui_hours_rank_s"),
                (
                    pl.col("user_item_hours_since_view")
                    - pl.col("user_item_hours_since_view").min().over("search_id")
                )
                .cast(pl.Float32)
                .alias("ui_hours_diff_min_s"),
                (
                    pl.col("user_logcat_hours_since_view")
                    - pl.col("user_logcat_hours_since_view").min().over("search_id")
                )
                .cast(pl.Float32)
                .alias("ul_hours_diff_min_s"),
                (
                    1.0
                    / (
                        1.0
                        + (pl.col("user_item_hours_since_view") - shift_expr).clip(
                            lower_bound=0.0
                        )
                        / 24.0
                    )
                )
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("adj_ui_recency"),
                (
                    1.0
                    / (
                        1.0
                        + (pl.col("user_logcat_hours_since_view") - shift_expr).clip(
                            lower_bound=0.0
                        )
                        / 24.0
                    )
                )
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("adj_ul_recency"),
                (pl.len().over(["search_id", "category"]) / pl.len().over("search_id"))
                .cast(pl.Float32)
                .alias("cat_share_in_search"),
                (
                    pl.len().over(["search_id", "location_id"])
                    / pl.len().over("search_id")
                )
                .cast(pl.Float32)
                .alias("loc_share_in_search"),
                (
                    pl.col("pctr").clip(1e-6, 1.0 - 1e-6)
                    / (1.0 - pl.col("pctr").clip(1e-6, 1.0 - 1e-6))
                )
                .log()
                .cast(pl.Float32)
                .alias("_plogit"),
                pl.when(pl.col("pctr") >= pl.col("_p1") - 1e-9)
                .then(pl.col("pctr") - pl.col("_p2").fill_null(pl.col("_p1")))
                .otherwise(pl.col("pctr") - pl.col("_p1"))
                .cast(pl.Float32)
                .alias("pctr_gap_to_2nd"),
                pl.len().over("search_id").cast(pl.Float32).alias("_sn"),
                pl.col("price")
                .clip(lower_bound=0.0)
                .log1p()
                .cast(pl.Float32)
                .alias("_lp"),
                pl.col("user_logcat_median_view_price_7d")
                .clip(lower_bound=0.0)
                .log1p()
                .cast(pl.Float32)
                .alias("_ulp"),
            ]
        )
        .with_columns(
            [
                (
                    pl.col("adj_ui_recency")
                    - pl.col("adj_ui_recency").mean().over("search_id")
                )
                .cast(pl.Float32)
                .alias("adj_ui_recency_diff_s"),
                (
                    pl.col("adj_ul_recency")
                    - pl.col("adj_ul_recency").mean().over("search_id")
                )
                .cast(pl.Float32)
                .alias("adj_ul_recency_diff_s"),
                (
                    pl.col("cat_share_in_search")
                    >= pl.col("cat_share_in_search").max().over("search_id") - 1e-6
                )
                .cast(pl.Int8)
                .alias("is_main_cat_in_search"),
                (pl.col("_plogit") - pl.col("_plogit").max().over("search_id"))
                .exp()
                .alias("_exp_l"),
                (
                    pl.col("_plogit")
                    * pl.col("user_item_views_7d")
                    .fill_null(0.0)
                    .clip(lower_bound=0.0)
                    .log1p()
                )
                .cast(pl.Float32)
                .alias("pctr_x_uiv"),
                (pl.col("_lp") - pl.col("_ulp"))
                .abs()
                .cast(pl.Float32)
                .alias("u_price_dist_abs"),
                (pl.col("_ulp") - pl.col("_lp").median().over("search_id"))
                .cast(pl.Float32)
                .alias("u_med_vs_search_med_lp"),
            ]
        )
        .with_columns(
            [
                (pl.col("_exp_l") / pl.col("_exp_l").sum().over("search_id"))
                .cast(pl.Float32)
                .alias("pctr_logit_sm"),
                pl.col("u_price_dist_abs")
                .rank(method="average")
                .over("search_id")
                .cast(pl.Float32)
                .alias("u_price_dist_rank_s"),
            ]
        )
        .with_columns(
            (
                -(pl.col("pctr_logit_sm") * (pl.col("pctr_logit_sm") + 1e-9).log())
                .sum()
                .over("search_id")
                / pl.col("_sn").clip(lower_bound=2.0).log()
            )
            .cast(pl.Float32)
            .alias("search_pctr_entropy")
        )
        .select(["search_id", "item_id"] + HOURS_V2_COLS)
        .to_pandas()
    )
    add_cols_checked(target_fe, out_pl, HOURS_V2_COLS)
    del src, top2, out_pl


def add_search_comparisons(df_raw: pd.DataFrame, target_fe: pd.DataFrame) -> None:

    target_fe["loc_group"] = _loc_group(target_fe["location_id"]).astype(np.int32)

    sub = target_fe[
        ["search_id", "item_id", "bm25_in_search", "pctr_pct_rank", "price_pct_rank"]
    ].merge(
        df_raw[
            [
                "search_id",
                "item_id",
                "price",
                "pctr",
                "user_views_7d",
                "user_item_views_7d",
                "user_logcat_views_7d",
                "query",
                "title",
            ]
        ],
        on=["search_id", "item_id"],
        how="left",
        sort=False,
        validate="one_to_one",
    )
    pl_df = pl.from_pandas(sub).with_columns(
        [
            pl.col("price").clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("_lp"),
            normalize_text_expr("query").alias("q_norm"),
            normalize_text_expr("title").alias("t_norm"),
            pl.col("user_views_7d")
            .fill_null(0.0)
            .clip(lower_bound=0.0)
            .cast(pl.Float32)
            .alias("_uv"),
            pl.col("user_item_views_7d")
            .fill_null(0.0)
            .clip(lower_bound=0.0)
            .cast(pl.Float32)
            .alias("_uiv"),
            pl.col("user_logcat_views_7d")
            .fill_null(0.0)
            .clip(lower_bound=0.0)
            .cast(pl.Float32)
            .alias("_ulv"),
        ]
    )

    w_pctr = (
        pl.when(pl.col("price") > 0)
        .then(pl.col("pctr").fill_null(0.0).clip(lower_bound=0.0))
        .otherwise(0.0)
    )
    w_bm25 = (
        pl.when(pl.col("price") > 0)
        .then(pl.col("bm25_in_search").fill_null(0.0).clip(lower_bound=0.0))
        .otherwise(0.0)
    )

    pl_df = pl_df.with_columns(
        [
            w_pctr.sum().over("search_id").alias("_wp_sum"),
            (w_pctr * pl.col("_lp")).sum().over("search_id").alias("_wp_num"),
            w_bm25.sum().over("search_id").alias("_wb_sum"),
            (w_bm25 * pl.col("_lp")).sum().over("search_id").alias("_wb_num"),
            (pl.col("_uiv") / (pl.col("_uv") + 1.0))
            .cast(pl.Float32)
            .alias("uiv_share_of_user"),
            (pl.col("_uiv") / (pl.col("_ulv") + 1.0))
            .cast(pl.Float32)
            .alias("uiv_share_of_logcat"),
            (
                (pl.col("_ulv") > 0)
                & (pl.col("_ulv") >= pl.col("_ulv").max().over("search_id") - 1e-6)
            )
            .cast(pl.Int8)
            .alias("user_logcat_is_top"),
            (pl.col("pctr_pct_rank") - pl.col("price_pct_rank"))
            .cast(pl.Float32)
            .alias("rank_diff_pctr_price"),
            pl.col("q_norm")
            .str.extract_all(r"[a-z]+[a-z0-9]*")
            .list.unique()
            .alias("_qlat"),
            pl.col("t_norm")
            .str.extract_all(r"[a-z]+[a-z0-9]*")
            .list.unique()
            .alias("_tlat"),
            pl.col("q_norm")
            .str.extract_all(r"[0-9]{2,}")
            .list.unique()
            .alias("_qlnum"),
            pl.col("t_norm")
            .str.extract_all(r"[0-9]{2,}")
            .list.unique()
            .alias("_tlnum"),
        ]
    ).with_columns(
        [
            pl.when((pl.col("price") > 0) & (pl.col("_wp_sum") > 1e-6))
            .then(pl.col("_lp") - pl.col("_wp_num") / pl.col("_wp_sum"))
            .otherwise(None)
            .cast(pl.Float32)
            .alias("log_price_diff_pctr_weighted"),
            pl.when((pl.col("price") > 0) & (pl.col("_wb_sum") > 1e-6))
            .then(pl.col("_lp") - pl.col("_wb_num") / pl.col("_wb_sum"))
            .otherwise(None)
            .cast(pl.Float32)
            .alias("log_price_diff_bm25_weighted"),
            pl.when(pl.col("_qlat").list.len() > 0)
            .then(
                pl.col("_qlat").list.set_intersection(pl.col("_tlat")).list.len()
                / pl.col("_qlat").list.len()
            )
            .otherwise(None)
            .cast(pl.Float32)
            .alias("qt_lat_match_ratio"),
            pl.when(pl.col("_qlnum").list.len() > 0)
            .then(
                pl.col("_qlnum").list.set_intersection(pl.col("_tlnum")).list.len()
                / pl.col("_qlnum").list.len()
            )
            .otherwise(None)
            .cast(pl.Float32)
            .alias("qt_long_num_ratio"),
        ]
    )

    qn_list = pl_df["q_norm"].to_list()
    tn_list = pl_df["t_norm"].to_list()
    n = len(qn_list)
    bg_rec = np.full(n, np.nan, dtype=np.float32)
    ord_m = np.zeros(n, dtype=np.float32)

    for i in range(n):
        qt = qn_list[i].split()
        tt = tn_list[i].split()
        if not qt or not tt:
            continue
        t_set = set(tt)

        pos = 0
        matched = 0
        t_len = len(tt)
        for w in qt:
            if pos < t_len and w in t_set:
                try:
                    pos = tt.index(w, pos) + 1
                    matched += 1
                except ValueError:
                    pass
        ord_m[i] = matched / len(qt)

        if len(qt) >= 2:
            q_bg = set(zip(qt, qt[1:]))
            t_bg = set(zip(tt, tt[1:])) if len(tt) >= 2 else set()
            bg_rec[i] = len(q_bg & t_bg) / len(q_bg)

    out_pd = (
        pl_df.select(
            [
                "search_id",
                "item_id",
                "log_price_diff_pctr_weighted",
                "log_price_diff_bm25_weighted",
                "uiv_share_of_user",
                "uiv_share_of_logcat",
                "user_logcat_is_top",
                "rank_diff_pctr_price",
                "qt_lat_match_ratio",
                "qt_long_num_ratio",
            ]
        )
        .with_columns(
            [
                pl.Series("qt_bigram_recall", bg_rec),
                pl.Series("qt_order_match", ord_m),
            ]
        )
        .to_pandas()
    )
    add_cols_checked(
        target_fe,
        out_pd,
        [
            "log_price_diff_pctr_weighted",
            "log_price_diff_bm25_weighted",
            "uiv_share_of_user",
            "uiv_share_of_logcat",
            "user_logcat_is_top",
            "rank_diff_pctr_price",
            "qt_lat_match_ratio",
            "qt_long_num_ratio",
            "qt_bigram_recall",
            "qt_order_match",
        ],
    )
    del sub, pl_df, out_pd, qn_list, tn_list


def fix_test_user_counts(df_in: pd.DataFrame, is_test: bool = False) -> pd.DataFrame:

    if not is_test:
        return df_in
    out = df_in.copy()
    # The observed history window shrinks on the later test days.
    scale = (
        7.0 / np.clip(15.0 - out["day"].to_numpy(dtype=np.float32), 2.0, 7.0)
    ).astype(np.float32)
    for col in ["user_views_7d", "user_logcat_views_7d"]:
        if col in out.columns:
            out[col] = (out[col].to_numpy(dtype=np.float32) * scale).astype(np.float32)
    return out


def build_fast_ctx_only(df_raw: pd.DataFrame, is_test: bool = False) -> pd.DataFrame:
    d_fix = fix_test_user_counts(df_raw, is_test=is_test)
    p = (
        pl.from_pandas(
            d_fix[
                [
                    "search_id",
                    "item_id",
                    "day",
                    "pctr",
                    "price",
                    "item_age_days",
                    "category",
                    "user_views_7d",
                    "user_item_views_7d",
                    "price_vs_user_logcat_median_7d",
                ]
            ]
        )
        .with_columns(
            [
                (
                    pl.col("pctr").clip(1e-6, 1 - 1e-6)
                    / (1.0 - pl.col("pctr").clip(1e-6, 1 - 1e-6))
                )
                .log()
                .cast(pl.Float32)
                .alias("pctr_logit"),
                pl.col("price_vs_user_logcat_median_7d")
                .abs()
                .cast(pl.Float32)
                .alias("abs_price_vs_user"),
                pl.len().over("search_id").cast(pl.Float32).alias("search_size"),
                pl.col("pctr")
                .std()
                .over("search_id")
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("search_pctr_std"),
                pl.col("pctr")
                .rank(descending=True)
                .over("search_id")
                .cast(pl.Float32)
                .alias("pctr_rank"),
            ]
        )
        .with_columns(
            [
                (pl.col("pctr") / (pl.col("pctr").mean().over("search_id") + 1e-6))
                .cast(pl.Float32)
                .alias("pctr_ratio_mean"),
                (
                    (pl.col("pctr") - pl.col("pctr").mean().over("search_id"))
                    / (pl.col("search_pctr_std") + 1e-6)
                )
                .cast(pl.Float32)
                .alias("pctr_z"),
            ]
        )
        .select(["search_id", "item_id", "day"] + BASE_CTX_FAST)
    )
    return p.to_pandas()


BASE_CTX_FAST = [
    "pctr",
    "pctr_logit",
    "pctr_ratio_mean",
    "pctr_z",
    "pctr_rank",
    "search_size",
    "search_pctr_std",
    "price",
    "item_age_days",
    "category",
    "user_views_7d",
    "user_item_views_7d",
    "abs_price_vs_user",
]
