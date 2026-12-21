"""BM25, historical prices and forward-fitted text regressions."""

import gc

import numpy as np
import pandas as pd
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from model.config import SEED
from preprocessing.dataset import add_cols_checked
from preprocessing.features.text import normalize_text_expr

F3_COLS = [
    "bm25_in_search",
    "idf_sum_in_search",
    "bm25_z_s",
    "lp_vs_q_med",
    "lp_vs_t_med",
    "lp_vs_t_diff_s",
    "ridge_title_oof",
    "ridge_qt_oof",
    "ridge_t_z_s",
    "ridge_qt_z_s",
]


def _bm25_single(df_part: pd.DataFrame) -> pl.DataFrame:
    qt_pl = (
        pl.from_pandas(df_part[["search_id", "item_id", "query", "title"]])
        .with_columns(
            [
                normalize_text_expr("query").alias("q_norm"),
                normalize_text_expr("title").alias("t_norm"),
            ]
        )
        .drop(["query", "title"])
    )
    tok_pl = (
        qt_pl.with_columns(
            [
                pl.col("q_norm")
                .str.split(" ")
                .list.eval(pl.element().filter(pl.element() != ""))
                .list.unique()
                .alias("qt"),
                pl.col("t_norm")
                .str.split(" ")
                .list.eval(pl.element().filter(pl.element() != ""))
                .alias("tt"),
            ]
        )
        .with_columns(
            [
                pl.col("tt").list.len().cast(pl.Float32).alias("dl"),
                pl.len().over("search_id").cast(pl.Float32).alias("N_s"),
            ]
        )
        .with_columns(
            pl.col("dl").mean().over("search_id").clip(lower_bound=1.0).alias("avgdl")
        )
    )

    q_vocab = (
        tok_pl.select(["search_id", "qt"])
        .unique("search_id")
        .explode("qt")
        .rename({"qt": "tok"})
        .drop_nulls()
    )
    t_exp = (
        tok_pl.select(["search_id", "item_id", "tt", "dl", "avgdl", "N_s"])
        .explode("tt")
        .rename({"tt": "tok"})
        .drop_nulls()
        .join(q_vocab, on=["search_id", "tok"], how="inner")
    )
    tf_df = t_exp.group_by(["search_id", "item_id", "tok", "dl", "avgdl", "N_s"]).agg(
        pl.len().cast(pl.Float32).alias("tf")
    )
    df_in_s = tf_df.group_by(["search_id", "tok"]).agg(
        pl.len().cast(pl.Float32).alias("df_s")
    )

    k1, b_bm = 1.2, 0.75
    bm25_agg = (
        tf_df.join(df_in_s, on=["search_id", "tok"], how="left")
        .with_columns(
            (((pl.col("N_s") - pl.col("df_s") + 0.5) / (pl.col("df_s") + 0.5)) + 1.0)
            .log()
            .alias("idf_s")
        )
        .with_columns(
            (
                pl.col("idf_s")
                * (pl.col("tf") * (k1 + 1.0))
                / (
                    pl.col("tf")
                    + k1 * (1.0 - b_bm + b_bm * pl.col("dl") / pl.col("avgdl"))
                )
            ).alias("bm25_term")
        )
        .group_by(["search_id", "item_id"])
        .agg(
            [
                pl.col("bm25_term")
                .cast(pl.Float64)
                .sum()
                .cast(pl.Float32)
                .alias("bm25_in_search"),
                pl.col("idf_s")
                .cast(pl.Float64)
                .sum()
                .cast(pl.Float32)
                .alias("idf_sum_in_search"),
            ]
        )
    )
    out = (
        qt_pl.select(["search_id", "item_id"])
        .join(bm25_agg, on=["search_id", "item_id"], how="left")
        .with_columns(
            [
                pl.col("bm25_in_search").fill_null(0.0),
                pl.col("idf_sum_in_search").fill_null(0.0),
            ]
        )
        .with_columns(
            (
                (
                    pl.col("bm25_in_search")
                    - pl.col("bm25_in_search").mean().over("search_id")
                )
                / (pl.col("bm25_in_search").std().over("search_id").fill_null(0) + 1e-6)
            )
            .cast(pl.Float32)
            .alias("bm25_z_s")
        )
    )
    return out


def add_bm25_and_price_features(
    train_full: pd.DataFrame,
    tr_fe: pd.DataFrame,
    eval_full: pd.DataFrame | None = None,
    ev_fe: pd.DataFrame | None = None,
    *,
    label_gap_days: int = 0,
) -> None:

    bm_tr = _bm25_single(tr_fe).to_pandas()
    add_cols_checked(tr_fe, bm_tr, ["bm25_in_search", "idf_sum_in_search", "bm25_z_s"])
    del bm_tr

    full_p_pl = (
        pl.from_pandas(train_full[["day", "price", "query", "title"]])
        .with_columns(
            [
                normalize_text_expr("query").alias("q_norm"),
                normalize_text_expr("title").alias("t_norm"),
                pl.col("price")
                .clip(lower_bound=0)
                .log1p()
                .cast(pl.Float32)
                .alias("log_price"),
            ]
        )
        .drop(["price", "query", "title"])
    )

    pos_tr_pl = (
        pl.from_pandas(
            tr_fe[["search_id", "item_id", "day", "price", "query", "title", "target"]]
        )
        .with_columns(
            [
                normalize_text_expr("query").alias("q_norm"),
                normalize_text_expr("title").alias("t_norm"),
                pl.col("price")
                .clip(lower_bound=0)
                .log1p()
                .cast(pl.Float32)
                .alias("log_price"),
            ]
        )
        .drop(["price", "query", "title"])
    )

    n_tr = len(tr_fe)
    lp_vs_q = np.full(n_tr, np.nan, dtype=np.float32)
    lp_vs_t = np.full(n_tr, np.nan, dtype=np.float32)
    r_t_oof = np.full(n_tr, np.nan, dtype=np.float32)
    r_qt_oof = np.full(n_tr, np.nan, dtype=np.float32)

    days_tr = pos_tr_pl["day"].to_numpy()
    t_list_tr = pos_tr_pl["t_norm"].to_list()
    qt_list_tr = (pos_tr_pl["q_norm"] + " | " + pos_tr_pl["t_norm"]).to_list()
    y_tr = pos_tr_pl["target"].to_numpy().astype(np.float32)

    uniq_days = sorted(train_full["day"].unique().tolist())
    for d in uniq_days:
        past_all = full_p_pl.filter(pl.col("day") < d)
        if past_all.height == 0:
            continue
        m_past_pos = days_tr < d - label_gap_days
        m_cur_pos = days_tr == d
        if not m_cur_pos.any() or (label_gap_days == 0 and not m_past_pos.any()):
            continue

        q_pm = (
            past_all.group_by("q_norm")
            .agg([pl.col("log_price").median().alias("_qlp"), pl.len().alias("_c")])
            .filter(pl.col("_c") >= 5)
        )
        t_pm = (
            past_all.group_by("t_norm")
            .agg([pl.col("log_price").median().alias("_tlp"), pl.len().alias("_c")])
            .filter(pl.col("_c") >= 3)
        )
        cur_p = (
            pos_tr_pl.filter(pl.col("day") == d)
            .select(["q_norm", "t_norm", "log_price"])
            .join(
                q_pm.select(["q_norm", "_qlp"]),
                on="q_norm",
                how="left",
                maintain_order="left" if label_gap_days else None,
            )
            .join(
                t_pm.select(["t_norm", "_tlp"]),
                on="t_norm",
                how="left",
                maintain_order="left" if label_gap_days else None,
            )
            .with_columns(
                [
                    (pl.col("log_price") - pl.col("_qlp")).cast(pl.Float32).alias("lq"),
                    (pl.col("log_price") - pl.col("_tlp")).cast(pl.Float32).alias("lt"),
                ]
            )
        )
        lp_vs_q[m_cur_pos] = cur_p["lq"].to_numpy()
        lp_vs_t[m_cur_pos] = cur_p["lt"].to_numpy()
        if not m_past_pos.any():
            del q_pm, t_pm, cur_p
            continue

        idx_p = np.flatnonzero(m_past_pos)
        idx_c = np.flatnonzero(m_cur_pos)
        vrt = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=5,
            max_features=120_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        X_rt_p = vrt.fit_transform([t_list_tr[i] for i in idx_p])
        X_rt_c = vrt.transform([t_list_tr[i] for i in idx_c])
        r_t_oof[m_cur_pos] = (
            Ridge(alpha=15.0, random_state=SEED)
            .fit(X_rt_p, y_tr[idx_p])
            .predict(X_rt_c)
            .astype(np.float32)
        )
        del vrt, X_rt_p, X_rt_c

        vrqt = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=5,
            max_features=120_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        X_rqt_p = vrqt.fit_transform([qt_list_tr[i] for i in idx_p])
        X_rqt_c = vrqt.transform([qt_list_tr[i] for i in idx_c])
        r_qt_oof[m_cur_pos] = (
            Ridge(alpha=15.0, random_state=SEED)
            .fit(X_rqt_p, y_tr[idx_p])
            .predict(X_rqt_c)
            .astype(np.float32)
        )
        del vrqt, X_rqt_p, X_rqt_c, q_pm, t_pm, cur_p

    tr_f3_pl = (
        pos_tr_pl.select(["search_id", "item_id"])
        .with_columns(
            [
                pl.Series("lp_vs_q_med", lp_vs_q),
                pl.Series("lp_vs_t_med", lp_vs_t),
                pl.Series("ridge_title_oof", r_t_oof),
                pl.Series("ridge_qt_oof", r_qt_oof),
            ]
        )
        .with_columns(
            [
                (pl.col("lp_vs_t_med") - pl.col("lp_vs_t_med").mean().over("search_id"))
                .cast(pl.Float32)
                .alias("lp_vs_t_diff_s"),
                (
                    (
                        pl.col("ridge_title_oof")
                        - pl.col("ridge_title_oof").mean().over("search_id")
                    )
                    / (
                        pl.col("ridge_title_oof").std().over("search_id").fill_null(0)
                        + 1e-6
                    )
                )
                .cast(pl.Float32)
                .alias("ridge_t_z_s"),
                (
                    (
                        pl.col("ridge_qt_oof")
                        - pl.col("ridge_qt_oof").mean().over("search_id")
                    )
                    / (
                        pl.col("ridge_qt_oof").std().over("search_id").fill_null(0)
                        + 1e-6
                    )
                )
                .cast(pl.Float32)
                .alias("ridge_qt_z_s"),
            ]
        )
        .to_pandas()
    )
    add_cols_checked(
        tr_fe,
        tr_f3_pl,
        [
            "lp_vs_q_med",
            "lp_vs_t_med",
            "lp_vs_t_diff_s",
            "ridge_title_oof",
            "ridge_qt_oof",
            "ridge_t_z_s",
            "ridge_qt_z_s",
        ],
    )
    del tr_f3_pl

    if eval_full is not None and ev_fe is not None:
        bm_ev = _bm25_single(ev_fe).to_pandas()
        add_cols_checked(
            ev_fe, bm_ev, ["bm25_in_search", "idf_sum_in_search", "bm25_z_s"]
        )
        del bm_ev

        ev_pl = (
            pl.from_pandas(ev_fe[["search_id", "item_id", "price", "query", "title"]])
            .with_columns(
                [
                    normalize_text_expr("query").alias("q_norm"),
                    normalize_text_expr("title").alias("t_norm"),
                    pl.col("price")
                    .clip(lower_bound=0)
                    .log1p()
                    .cast(pl.Float32)
                    .alias("log_price"),
                ]
            )
            .drop(["price", "query", "title"])
        )

        q_pm_all = (
            full_p_pl.group_by("q_norm")
            .agg([pl.col("log_price").median().alias("_qlp"), pl.len().alias("_c")])
            .filter(pl.col("_c") >= 5)
        )
        t_pm_all = (
            full_p_pl.group_by("t_norm")
            .agg([pl.col("log_price").median().alias("_tlp"), pl.len().alias("_c")])
            .filter(pl.col("_c") >= 3)
        )

        ev_t_list = ev_pl["t_norm"].to_list()
        ev_qt_list = (ev_pl["q_norm"] + " | " + ev_pl["t_norm"]).to_list()

        vrt_all = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=5,
            max_features=120_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        rt_ev = (
            Ridge(alpha=15.0, random_state=SEED)
            .fit(vrt_all.fit_transform(t_list_tr), y_tr)
            .predict(vrt_all.transform(ev_t_list))
            .astype(np.float32)
        )
        del vrt_all, ev_t_list

        vrqt_all = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=5,
            max_features=120_000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        rqt_ev = (
            Ridge(alpha=15.0, random_state=SEED)
            .fit(vrqt_all.fit_transform(qt_list_tr), y_tr)
            .predict(vrqt_all.transform(ev_qt_list))
            .astype(np.float32)
        )
        del vrqt_all, ev_qt_list

        ev_f3_pl = (
            ev_pl.select(["search_id", "item_id", "q_norm", "t_norm", "log_price"])
            .join(
                q_pm_all.select(["q_norm", "_qlp"]),
                on="q_norm",
                how="left",
                maintain_order="left" if label_gap_days else None,
            )
            .join(
                t_pm_all.select(["t_norm", "_tlp"]),
                on="t_norm",
                how="left",
                maintain_order="left" if label_gap_days else None,
            )
            .with_columns(
                [
                    (pl.col("log_price") - pl.col("_qlp"))
                    .cast(pl.Float32)
                    .alias("lp_vs_q_med"),
                    (pl.col("log_price") - pl.col("_tlp"))
                    .cast(pl.Float32)
                    .alias("lp_vs_t_med"),
                    pl.Series("ridge_title_oof", rt_ev),
                    pl.Series("ridge_qt_oof", rqt_ev),
                ]
            )
            .with_columns(
                [
                    (
                        pl.col("lp_vs_t_med")
                        - pl.col("lp_vs_t_med").mean().over("search_id")
                    )
                    .cast(pl.Float32)
                    .alias("lp_vs_t_diff_s"),
                    (
                        (
                            pl.col("ridge_title_oof")
                            - pl.col("ridge_title_oof").mean().over("search_id")
                        )
                        / (
                            pl.col("ridge_title_oof")
                            .std()
                            .over("search_id")
                            .fill_null(0)
                            + 1e-6
                        )
                    )
                    .cast(pl.Float32)
                    .alias("ridge_t_z_s"),
                    (
                        (
                            pl.col("ridge_qt_oof")
                            - pl.col("ridge_qt_oof").mean().over("search_id")
                        )
                        / (
                            pl.col("ridge_qt_oof").std().over("search_id").fill_null(0)
                            + 1e-6
                        )
                    )
                    .cast(pl.Float32)
                    .alias("ridge_qt_z_s"),
                ]
            )
            .select(
                [
                    "search_id",
                    "item_id",
                    "lp_vs_q_med",
                    "lp_vs_t_med",
                    "lp_vs_t_diff_s",
                    "ridge_title_oof",
                    "ridge_qt_oof",
                    "ridge_t_z_s",
                    "ridge_qt_z_s",
                ]
            )
            .to_pandas()
        )
        add_cols_checked(
            ev_fe,
            ev_f3_pl,
            [
                "lp_vs_q_med",
                "lp_vs_t_med",
                "lp_vs_t_diff_s",
                "ridge_title_oof",
                "ridge_qt_oof",
                "ridge_t_z_s",
                "ridge_qt_z_s",
            ],
        )
        del ev_pl, q_pm_all, t_pm_all, ev_f3_pl

    del full_p_pl, pos_tr_pl, t_list_tr, qt_list_tr
    gc.collect()
