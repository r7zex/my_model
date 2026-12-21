"""Lexical matches, query expansion and sparse similarities."""

import gc

import numpy as np
import pandas as pd
import polars as pl
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing.dataset import add_cols_checked

T1_COLS = [
    "has_hidden",
    "q_len",
    "t_len",
    "qt_len_ratio",
    "q_ntoks",
    "t_ntoks",
    "q_cov",
    "t_cov",
    "tok_jaccard",
    "q_pre3_cov",
    "q_pre4_cov",
    "exact_q_in_t",
    "q_nnums",
    "num_cov",
    "num_conflict",
    "same_title_in_search",
    "q_cov_diff_s",
    "q_pre3_diff_s",
    "jaccard_rank_s",
]
T2_COLS = [
    "cos_word",
    "cos_char34",
    "cos_word_z_s",
    "cos_word_rank_s",
    "cos_char_z_s",
    "cos_char_rank_s",
]
T3_COLS = [
    "has_q_pool",
    "cos_pool_word",
    "cos_pool_char",
    "cos_cent_word",
    "cos_cent_char",
    "cos_pool_w_z_s",
    "cos_pool_c_z_s",
    "cos_cent_w_z_s",
    "cos_cent_c_z_s",
    "pool_gain_over_raw_w",
]
ALL_TEXT_COLS = T1_COLS + T2_COLS + T3_COLS


def normalize_text_expr(col_name: str) -> pl.Expr:
    cleaned = (
        pl.col(col_name)
        .fill_null("")
        .str.to_lowercase()
        .str.replace_all("ё", "е")
        .str.replace_all(r"[^a-zа-я0-9]+", " ")
        .str.strip_chars()
    )
    return (
        pl.concat_str([pl.lit(" "), cleaned, pl.lit(" ")])
        .str.replace_all(" б у ", " бу ")
        .str.strip_chars()
    )


def fit_query_pool_and_tfidf(train_full: pd.DataFrame, tr_pos_df: pd.DataFrame):

    tr_qi = (
        pl.from_pandas(train_full[["item_id", "query"]])
        .with_columns(normalize_text_expr("query").alias("q_norm"))
        .select(["q_norm", "item_id"])
        .filter(pl.col("q_norm") != "")
        .unique()
    )
    q_meta = (
        tr_qi.group_by("q_norm")
        .agg(pl.len().alias("n_items"))
        .with_columns(pl.col("q_norm").str.extract_all(r"[0-9]+").alias("q_nums"))
    )
    shared_qi = tr_qi.filter(pl.len().over("item_id") >= 2)
    clean_pairs = (
        shared_qi.join(shared_qi, on="item_id", suffix="_2")
        .filter(pl.col("q_norm") != pl.col("q_norm_2"))
        .group_by(["q_norm", "q_norm_2"])
        .agg(pl.len().alias("shared_items"))
        .filter(pl.col("shared_items") >= 3)
        .join(q_meta, on="q_norm")
        .join(
            q_meta.rename(
                {"q_norm": "q_norm_2", "n_items": "n_items_2", "q_nums": "q_nums_2"}
            ),
            on="q_norm_2",
        )
        .with_columns(
            [
                (pl.col("shared_items") / pl.col("n_items")).alias("dir_share"),
                (
                    pl.col("q_nums_2").list.set_difference(pl.col("q_nums")).list.len()
                    == 0
                ).alias("nums_ok"),
            ]
        )
        .filter((pl.col("dir_share") >= 0.05) & pl.col("nums_ok"))
        .sort(["q_norm", "dir_share", "shared_items"], descending=[False, True, True])
    )
    pool_df = clean_pairs.group_by("q_norm", maintain_order=True).agg(
        pl.col("q_norm_2").head(5).str.join(" ").alias("neigh_text")
    )
    q_pool_map = dict(zip(pool_df["q_norm"].to_list(), pool_df["neigh_text"].to_list()))
    del tr_qi, q_meta, shared_qi, clean_pairs, pool_df
    vec_w, vec_c = fit_text_vectorizers(tr_pos_df)
    gc.collect()
    return q_pool_map, vec_w, vec_c


def fit_text_vectorizers(training: pd.DataFrame):
    txt_src = pl.from_pandas(training[["query", "title"]]).with_columns(
        [
            normalize_text_expr("query").alias("q_norm"),
            normalize_text_expr("title").alias("t_norm"),
        ]
    )
    fit_corpus = (
        pl.concat([txt_src["q_norm"], txt_src["t_norm"]])
        .unique()
        .sort()
        .to_list()[:350_000]
    )

    vec_w = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"[a-zа-я0-9]+",
        min_df=3,
        max_features=80_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vec_w.fit(fit_corpus)

    vec_c = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        min_df=5,
        max_features=70_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vec_c.fit(fit_corpus)

    return vec_w, vec_c


def _direct_cosine(vectorizer, queries, titles):
    unique_queries, query_index = np.unique(queries, return_inverse=True)
    unique_titles, title_index = np.unique(titles, return_inverse=True)
    query_vectors = vectorizer.transform(unique_queries)
    title_vectors = vectorizer.transform(unique_titles)
    result = np.empty(len(titles), dtype=np.float32)
    for start in range(0, len(titles), 10_000):
        rows = slice(start, start + 10_000)
        result[rows] = np.asarray(
            query_vectors[query_index[rows]]
            .multiply(title_vectors[title_index[rows]])
            .sum(axis=1)
        ).ravel()
    return result


def fast_lowmem_cos(vec, q_list, qexp_list, t_list, s_ids):
    uq, qi = np.unique(q_list, return_inverse=True)
    uqe, qei = np.unique(qexp_list, return_inverse=True)
    ut, ti = np.unique(t_list, return_inverse=True)

    Qm = vec.transform(uq)
    Qem = vec.transform(uqe)
    Tm = vec.transform(ut)
    del uq, uqe, ut

    n = len(t_list)
    _, s_idx = np.unique(s_ids, return_inverse=True)
    n_s = int(s_idx.max()) + 1

    G_chunks = []
    bs_g = 100_000
    for i in range(0, n, bs_g):
        sl = slice(i, min(i + bs_g, n))
        S_sub = sparse.csr_matrix(
            (
                np.ones(sl.stop - sl.start, dtype=np.float32),
                (s_idx[sl], np.arange(sl.stop - sl.start)),
            ),
            shape=(n_s, sl.stop - sl.start),
        )
        G_chunks.append(S_sub @ Tm[ti[sl]])
    G_sum = sum(G_chunks)
    del G_chunks
    norm_g2_per_s = np.asarray(G_sum.multiply(G_sum).sum(axis=1)).ravel()
    norm_ut2 = np.asarray(Tm.multiply(Tm).sum(axis=1)).ravel()

    cos_qt = np.zeros(n, dtype=np.float32)
    cos_qet = np.zeros(n, dtype=np.float32)
    cos_cent = np.zeros(n, dtype=np.float32)

    bs = 10_000
    for i in range(0, n, bs):
        sl = slice(i, min(i + bs, n))
        T_sub = Tm[ti[sl]]
        cos_qt[sl] = np.asarray(Qm[qi[sl]].multiply(T_sub).sum(axis=1)).ravel()
        cos_qet[sl] = np.asarray(Qem[qei[sl]].multiply(T_sub).sum(axis=1)).ravel()

        dot_all = np.asarray(T_sub.multiply(G_sum[s_idx[sl]]).sum(axis=1)).ravel()
        nt2 = norm_ut2[ti[sl]]
        ng2 = norm_g2_per_s[s_idx[sl]]
        den = np.sqrt(np.maximum(ng2 - 2.0 * dot_all + nt2, 1e-12))
        cos_cent[sl] = np.where(nt2 > 0, (dot_all - nt2) / den, 0.0)

    del Qm, Qem, Tm, G_sum
    gc.collect()
    return cos_qt, cos_qet, cos_cent


def compute_text_features(
    df_in: pd.DataFrame, q_pool_map: dict | None, vec_w, vec_c
) -> pd.DataFrame:
    txt_pl = (
        pl.from_pandas(df_in[["search_id", "item_id", "query", "title"]])
        .with_columns(
            [
                normalize_text_expr("query").alias("q_norm"),
                normalize_text_expr("title").alias("t_norm"),
                pl.col("title")
                .fill_null("")
                .str.contains(r"\[скрыто\]")
                .cast(pl.Int8)
                .alias("has_hidden"),
            ]
        )
        .drop(["query", "title"])
    )

    qn = txt_pl["q_norm"].to_list()
    tn = txt_pl["t_norm"].to_list()
    if q_pool_map is None:
        cw = _direct_cosine(vec_w, qn, tn)
        cc = _direct_cosine(vec_c, qn, tn)
        hp = np.zeros(len(qn), dtype=np.int8)
        cpw = ccw = cpc = ccc = np.zeros(len(qn), dtype=np.float32)
    else:
        qe = [f"{q} {q_pool_map[q]}" if q in q_pool_map else q for q in qn]
        sa = txt_pl["search_id"].to_numpy()
        hp = np.fromiter(
            (1 if q in q_pool_map else 0 for q in qn), dtype=np.int8, count=len(qn)
        )
        cw, cpw, ccw = fast_lowmem_cos(vec_w, qn, qe, tn, sa)
        cc, cpc, ccc = fast_lowmem_cos(vec_c, qn, qe, tn, sa)
        del qe, sa
    del qn, tn

    txt_pl = (
        txt_pl.with_columns(
            [
                pl.Series("has_q_pool", hp),
                pl.Series("cos_word", cw),
                pl.Series("cos_char34", cc),
                pl.Series("cos_pool_word", cpw),
                pl.Series("cos_pool_char", cpc),
                pl.Series("cos_cent_word", ccw),
                pl.Series("cos_cent_char", ccc),
                pl.col("q_norm").str.len_chars().cast(pl.Int16).alias("q_len"),
                pl.col("t_norm").str.len_chars().cast(pl.Int16).alias("t_len"),
                pl.col("q_norm")
                .str.split(" ")
                .list.eval(pl.element().filter(pl.element() != ""))
                .alias("_qt"),
                pl.col("t_norm")
                .str.split(" ")
                .list.eval(pl.element().filter(pl.element() != ""))
                .alias("_tt"),
                pl.col("q_norm").str.extract_all(r"[0-9]+").alias("_qn"),
                pl.col("t_norm").str.extract_all(r"[0-9]+").alias("_tn"),
                (
                    (pl.col("q_norm") != "")
                    & pl.col("t_norm").str.contains(pl.col("q_norm"), literal=True)
                )
                .cast(pl.Int8)
                .alias("exact_q_in_t"),
                pl.len()
                .over(["search_id", "t_norm"])
                .cast(pl.Int16)
                .alias("same_title_in_search"),
            ]
        )
        .with_columns(
            [
                (pl.col("q_len") / (pl.col("t_len") + 1.0))
                .cast(pl.Float32)
                .alias("qt_len_ratio"),
                pl.col("_qt").list.len().cast(pl.Int16).alias("q_ntoks"),
                pl.col("_tt").list.len().cast(pl.Int16).alias("t_ntoks"),
                pl.col("_qt")
                .list.set_intersection(pl.col("_tt"))
                .list.len()
                .alias("_ti"),
                pl.col("_qt").list.set_union(pl.col("_tt")).list.len().alias("_tu"),
                pl.col("_qt")
                .list.eval(pl.element().str.slice(0, 3))
                .list.set_intersection(
                    pl.col("_tt").list.eval(pl.element().str.slice(0, 3))
                )
                .list.len()
                .alias("_p3"),
                pl.col("_qt")
                .list.eval(pl.element().str.slice(0, 4))
                .list.set_intersection(
                    pl.col("_tt").list.eval(pl.element().str.slice(0, 4))
                )
                .list.len()
                .alias("_p4"),
                pl.col("_qn").list.len().cast(pl.Int16).alias("q_nnums"),
                pl.col("_qn")
                .list.set_intersection(pl.col("_tn"))
                .list.len()
                .alias("_ni"),
                pl.col("_tn").list.len().alias("_tn_len"),
            ]
        )
        .with_columns(
            [
                (pl.col("_ti") / pl.col("q_ntoks").clip(lower_bound=1))
                .cast(pl.Float32)
                .alias("q_cov"),
                (pl.col("_ti") / pl.col("t_ntoks").clip(lower_bound=1))
                .cast(pl.Float32)
                .alias("t_cov"),
                (pl.col("_ti") / pl.col("_tu").clip(lower_bound=1))
                .cast(pl.Float32)
                .alias("tok_jaccard"),
                (pl.col("_p3") / pl.col("q_ntoks").clip(lower_bound=1))
                .cast(pl.Float32)
                .alias("q_pre3_cov"),
                (pl.col("_p4") / pl.col("q_ntoks").clip(lower_bound=1))
                .cast(pl.Float32)
                .alias("q_pre4_cov"),
                pl.when(pl.col("q_nnums") > 0)
                .then(pl.col("_ni") / pl.col("q_nnums"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("num_cov"),
                (
                    (pl.col("q_nnums") > 0)
                    & (pl.col("_tn_len") > 0)
                    & (pl.col("_ni") < pl.col("q_nnums"))
                )
                .cast(pl.Int8)
                .alias("num_conflict"),
            ]
        )
        .with_columns(
            [
                (pl.col("q_cov") - pl.col("q_cov").mean().over("search_id"))
                .cast(pl.Float32)
                .alias("q_cov_diff_s"),
                (pl.col("q_pre3_cov") - pl.col("q_pre3_cov").mean().over("search_id"))
                .cast(pl.Float32)
                .alias("q_pre3_diff_s"),
                pl.col("tok_jaccard")
                .rank(descending=True)
                .over("search_id")
                .cast(pl.Float32)
                .alias("jaccard_rank_s"),
                (
                    (pl.col("cos_word") - pl.col("cos_word").mean().over("search_id"))
                    / (pl.col("cos_word").std().over("search_id").fill_null(0) + 1e-6)
                )
                .cast(pl.Float32)
                .alias("cos_word_z_s"),
                pl.col("cos_word")
                .rank(descending=True)
                .over("search_id")
                .cast(pl.Float32)
                .alias("cos_word_rank_s"),
                (
                    (
                        pl.col("cos_char34")
                        - pl.col("cos_char34").mean().over("search_id")
                    )
                    / (pl.col("cos_char34").std().over("search_id").fill_null(0) + 1e-6)
                )
                .cast(pl.Float32)
                .alias("cos_char_z_s"),
                pl.col("cos_char34")
                .rank(descending=True)
                .over("search_id")
                .cast(pl.Float32)
                .alias("cos_char_rank_s"),
                (
                    (
                        pl.col("cos_pool_word")
                        - pl.col("cos_pool_word").mean().over("search_id")
                    )
                    / (
                        pl.col("cos_pool_word").std().over("search_id").fill_null(0)
                        + 1e-6
                    )
                )
                .cast(pl.Float32)
                .alias("cos_pool_w_z_s"),
                (
                    (
                        pl.col("cos_pool_char")
                        - pl.col("cos_pool_char").mean().over("search_id")
                    )
                    / (
                        pl.col("cos_pool_char").std().over("search_id").fill_null(0)
                        + 1e-6
                    )
                )
                .cast(pl.Float32)
                .alias("cos_pool_c_z_s"),
                (
                    (
                        pl.col("cos_cent_word")
                        - pl.col("cos_cent_word").mean().over("search_id")
                    )
                    / (
                        pl.col("cos_cent_word").std().over("search_id").fill_null(0)
                        + 1e-6
                    )
                )
                .cast(pl.Float32)
                .alias("cos_cent_w_z_s"),
                (
                    (
                        pl.col("cos_cent_char")
                        - pl.col("cos_cent_char").mean().over("search_id")
                    )
                    / (
                        pl.col("cos_cent_char").std().over("search_id").fill_null(0)
                        + 1e-6
                    )
                )
                .cast(pl.Float32)
                .alias("cos_cent_c_z_s"),
                (pl.col("cos_pool_word") - pl.col("cos_word"))
                .cast(pl.Float32)
                .alias("pool_gain_over_raw_w"),
            ]
        )
    )
    columns = T1_COLS + T2_COLS if q_pool_map is None else ALL_TEXT_COLS
    out = txt_pl.select(["search_id", "item_id"] + columns).to_pandas()
    del txt_pl
    gc.collect()
    return out


T1_V2_COLS = [
    "title_starts_with_q",
    "first_word_match",
    "q_first_pos_ratio",
    "q_first_pos_diff_s",
    "title_extra_words",
    "accessory_mismatch",
    "accessory_mismatch_diff_s",
]
ACC_RX = r"(?:^| )(чехол|стекло|пленка|коробка|запчасти|разбор|ремонт|скупка|выкуп|аренда|прокат|корпус|аккумулятор|батарея|зарядка|кабель|инструкция|макет|муляж)(?: |$)"


def add_accessory_features(df_raw: pd.DataFrame, target_fe: pd.DataFrame) -> None:
    tp = (
        pl.from_pandas(df_raw[["search_id", "item_id", "query", "title"]])
        .with_columns(
            [
                normalize_text_expr("query").alias("q_norm"),
                normalize_text_expr("title").alias("t_norm"),
            ]
        )
        .with_columns(
            [
                pl.col("q_norm")
                .str.split(" ")
                .list.eval(pl.element().filter(pl.element() != ""))
                .alias("_qt"),
                pl.col("t_norm")
                .str.split(" ")
                .list.eval(pl.element().filter(pl.element() != ""))
                .alias("_tt"),
                (
                    (pl.col("q_norm") != "")
                    & pl.col("t_norm").str.starts_with(pl.col("q_norm"))
                )
                .cast(pl.Int8)
                .alias("title_starts_with_q"),
                (
                    pl.col("t_norm").str.contains(ACC_RX)
                    & (~pl.col("q_norm").str.contains(ACC_RX))
                )
                .cast(pl.Int8)
                .alias("accessory_mismatch"),
            ]
        )
        .with_columns(
            [
                pl.col("_qt").list.get(0, null_on_oob=True).alias("_q0"),
                pl.col("_tt").list.get(0, null_on_oob=True).alias("_t0"),
                pl.col("_tt").list.len().cast(pl.Int16).alias("_tn"),
                pl.col("_qt")
                .list.set_intersection(pl.col("_tt"))
                .list.len()
                .cast(pl.Int16)
                .alias("_ti"),
            ]
        )
        .with_columns(
            [
                (pl.col("_q0").is_not_null() & (pl.col("_q0") == pl.col("_t0")))
                .cast(pl.Int8)
                .alias("first_word_match"),
                (pl.col("_tn") - pl.col("_ti"))
                .cast(pl.Int16)
                .alias("title_extra_words"),
                pl.col("t_norm")
                .str.find(pl.col("_q0").fill_null("__NONE__"), literal=True)
                .alias("_pos_b"),
            ]
        )
        .with_columns(
            pl.when(pl.col("_pos_b").is_not_null())
            .then(pl.col("_pos_b") / (pl.col("t_norm").str.len_bytes() + 1.0))
            .otherwise(1.0)
            .cast(pl.Float32)
            .alias("q_first_pos_ratio")
        )
        .with_columns(
            [
                (
                    pl.col("q_first_pos_ratio")
                    - pl.col("q_first_pos_ratio").mean().over("search_id")
                )
                .cast(pl.Float32)
                .alias("q_first_pos_diff_s"),
                (
                    pl.col("accessory_mismatch")
                    - pl.col("accessory_mismatch").mean().over("search_id")
                )
                .cast(pl.Float32)
                .alias("accessory_mismatch_diff_s"),
            ]
        )
        .select(["search_id", "item_id"] + T1_V2_COLS)
        .to_pandas()
    )
    add_cols_checked(target_fe, tp, T1_V2_COLS)
    del tp
