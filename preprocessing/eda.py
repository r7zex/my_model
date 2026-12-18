"""Inspect the two input tables without fitting a model."""

import argparse
from pathlib import Path

import pandas as pd

from preprocessing.dataset import calc_ndcg10, read_table


def by_day(frame: pd.DataFrame) -> pd.DataFrame:
    repeated = frame.duplicated(["day", "item_id"], keep=False)
    summaries = (
        frame.assign(repeat_share=repeated)
        .groupby("day")
        .agg(
            candidates=("item_id", "size"),
            searches=("search_id", "nunique"),
            items=("item_id", "nunique"),
            repeat_share=("repeat_share", "mean"),
            mean_pctr=("pctr", "mean"),
            median_price=("price", "median"),
        )
    )
    if "target" in frame:
        maxima = frame.groupby(["day", "search_id"])["target"].max()
        summaries["positive_searches"] = maxima.gt(0).groupby(level="day").sum()
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    for name in ("train", "test"):
        df = read_table(args.data, name)
        print(name)
        print(by_day(df).round(5).to_string())
        print("Fraction missing")
        missing = df.isna().mean()
        print(missing[missing > 0].round(4).to_string())
        if name == "train":
            print(f"Raw pCTR, train NDCG@10 = {calc_ndcg10(df, df['pctr']):.6f}")
        del df


if __name__ == "__main__":
    main()
