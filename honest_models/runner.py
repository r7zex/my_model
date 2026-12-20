"""Train, validate or export a ranker using complete search results."""

import argparse
from pathlib import Path

import numpy as np

from honest_models.features import FEATURES, build_request_features, fit_feature_state
from preprocessing.dataset import KEYS, calc_ndcg10, read_table, table_path
from preprocessing.features.core import filter_pos_searches
from run import align_predictions, pack


def feature_matrix(candidates, state, group_sizes):
    # Bound temporary text matrices without splitting a search across chunks.
    result = np.empty((len(candidates), len(FEATURES)), dtype=np.float32)
    ends = np.cumsum(group_sizes)
    first_group = start = 0
    while start < len(candidates):
        last_group = max(
            first_group, np.searchsorted(ends, start + 50_000, side="right") - 1
        )
        end = ends[last_group]
        result[start:end] = build_request_features(candidates.iloc[start:end], *state)
        first_group = last_group + 1
        start = end
    return result


def _group_sizes(candidates):
    return candidates.groupby("search_id", sort=False).size().to_numpy()


def prepare_matrices(train, candidates):
    positive = filter_pos_searches(train)
    if positive.empty or candidates.empty:
        raise ValueError("Expected positive training searches and non-empty candidates")
    state = fit_feature_state(train, positive)
    group_sizes = _group_sizes(positive)
    return (
        feature_matrix(positive, state, group_sizes),
        positive["target"].to_numpy(dtype=np.float32),
        group_sizes,
        feature_matrix(candidates, state, _group_sizes(candidates)),
    )


def main(fit, predict, name: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/honest_models") / name
    )
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--validation-day", type=int, help="Score this labelled day")
    parser.add_argument(
        "--label-gap-days",
        type=int,
        default=0,
        help="Exclude this many days before the validation day from training",
    )
    args = parser.parse_args()
    if args.label_gap_days < 0 or (args.label_gap_days and args.validation_day is None):
        parser.error(
            "--label-gap-days requires a validation day and a non-negative gap"
        )

    if args.validation_day is None:
        script = args.data / "pack_submission.py"
        if not script.is_file():
            parser.error(f"Missing {script}. Use the original packer.")
        test_path = table_path(args.data, "test")
        candidates = read_table(args.data, "test")
        template = read_table(args.data, "sample_submission")
    train = read_table(args.data, "train")
    if args.validation_day is not None:
        candidates = train.loc[train["day"].eq(args.validation_day)].copy()
        train = train.loc[train["day"].lt(args.validation_day - args.label_gap_days)]
    candidates = candidates.sort_values(KEYS).reset_index(drop=True)

    print(f"Building features from {len(train):,} training rows", flush=True)
    train_x, target, groups, candidate_x = prepare_matrices(train, candidates)
    del train
    print(f"Fitting {name} on {len(groups):,} searches", flush=True)
    predictions = predict(
        fit(train_x, target, groups, args.device), candidates, candidate_x
    )
    if args.validation_day is not None:
        score = calc_ndcg10(candidates, predictions)
        baseline = calc_ndcg10(candidates, candidates["pctr"])
        print(f"Day {args.validation_day} NDCG@10: {score:.8f} (pCTR {baseline:.8f})")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        csv = args.output / "submission.csv"
        align_predictions(template, candidates[KEYS], predictions).to_csv(
            csv, index=False
        )
        print(csv)
        print(pack(script, test_path, csv))
