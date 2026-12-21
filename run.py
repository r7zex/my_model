"""Choose a ranking model and train it from the supplied data."""

import argparse
import gc
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from model.blend import blend
from model.config import SEED
from preprocessing.dataset import KEYS, calc_ndcg10, read_table, table_path

MODELS = {
    "1": ("CatBoost + LightGBM + XGBoost (117 features)", Path("runs/train")),
    "2": (
        "CatBoost QuerySoftMax (25 features)",
        Path("runs/honest_models/catboost_ranker"),
    ),
    "3": (
        "CatBoost QuerySoftMax + LightGBM Focal (25 features)",
        Path("runs/honest_models/ensemble"),
    ),
    "4": (
        "CatBoost + LightGBM + XGBoost (86 request-time features)",
        Path("runs/honest_models/full_ensemble"),
    ),
}


def select_model(parser: argparse.ArgumentParser) -> str:
    for choice, (label, _) in MODELS.items():
        print(f"{choice}. {label}")
    while True:
        try:
            choice = input("Select a model [1-4]: ").strip()
        except EOFError:
            parser.error("Select a model by entering a number from 1 to 4.")
        if choice in MODELS:
            return choice
        print("Enter a number from 1 to 4.", flush=True)


def train_batch(
    train_df: pd.DataFrame, candidates: pd.DataFrame, device: str
) -> np.ndarray:
    from model.ensemble import train_base
    from model.specialists import train_specialists

    np.random.seed(SEED)
    keys = candidates[KEYS]
    print(f"Training on {len(train_df):,} rows with {device.upper()}", flush=True)
    reference, base = train_base(train_df, candidates, device)
    if not reference.equals(keys):
        raise ValueError("Base predictions are not in candidate order.")
    gc.collect()
    print("Fitting repeat and pair models", flush=True)
    corrections = train_specialists(train_df, candidates, device)
    return blend(keys, base, *corrections)


def train_selected_model(
    choice: str, train: pd.DataFrame, candidates: pd.DataFrame, device: str
) -> np.ndarray:
    if choice == "1":
        return train_batch(train, candidates, device)
    if choice == "4":
        from honest_models.full_ensemble.model import fit_predict

        return fit_predict(train, candidates, device)
    if choice == "2":
        from honest_models.catboost_ranker import model
    else:
        from honest_models.ensemble import model
    from honest_models.runner import prepare_matrices

    print(f"Building features from {len(train):,} training rows", flush=True)
    train_x, target, groups, candidate_x = prepare_matrices(train, candidates)
    print(f"Fitting {MODELS[choice][0]} on {len(groups):,} searches", flush=True)
    return model.predict(
        model.fit(train_x, target, groups, device), candidates, candidate_x
    )


def align_predictions(
    original_keys: pd.DataFrame, keys: pd.DataFrame, scores: np.ndarray
) -> pd.DataFrame:
    result = original_keys[KEYS].merge(
        keys.assign(score=scores),
        on=KEYS,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if len(result) != len(keys) or not np.isfinite(result["score"]).all():
        raise ValueError("Incomplete or non-finite predictions")
    return result


def pack(script: Path, candidates: Path, csv: Path) -> Path:
    destination = csv.with_name("submission-top10.txt")
    with tempfile.TemporaryDirectory(dir=csv.parent) as tmp:
        packed = Path(tmp) / destination.name
        subprocess.run(
            [
                sys.executable,
                str(script),
                str(csv),
                "--candidates",
                str(candidates),
                "--output",
                str(packed),
            ],
            check=True,
        )
        packed.replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument(
        "--validation-day",
        type=int,
        help="Score this labelled day with model 2, 3, or 4",
    )
    parser.add_argument(
        "--label-gap-days",
        type=int,
        help="Exclude this many days before validation (default: 1 for model 4, otherwise 0)",
    )
    args = parser.parse_args()
    day = args.validation_day
    if args.label_gap_days is not None and (args.label_gap_days < 0 or day is None):
        parser.error(
            "--label-gap-days requires a validation day and a non-negative gap"
        )

    choice = select_model(parser)
    if day is not None:
        if choice == "1":
            parser.error("Local evaluation is available for models 2, 3, and 4.")
        gap = args.label_gap_days
        if gap is None:
            gap = 1 if choice == "4" else 0
        if choice == "4" and gap < 1:
            parser.error("Model 4 requires at least one full day for labels to mature.")
        train = read_table(args.data, "train")
        candidates = (
            train.loc[train["day"].eq(day)].sort_values(KEYS).reset_index(drop=True)
        )
        train = train.loc[train["day"].lt(day - gap)]
        scores = train_selected_model(choice, train, candidates, args.device)
        value = calc_ndcg10(candidates, scores)
        baseline = calc_ndcg10(candidates, candidates["pctr"])
        print(f"Day {day} NDCG@10: {value:.8f} (pCTR {baseline:.8f})")
        return

    script = args.data / "pack_submission.py"
    if not script.is_file():
        parser.error(
            f"Missing {script}. Use the original packer supplied with the dataset."
        )
    test_path = table_path(args.data, "test")
    test = read_table(args.data, "test")
    original_keys = test[KEYS]
    candidates = test.sort_values(KEYS).reset_index(drop=True)
    del test
    train = read_table(args.data, "train")
    scores = train_selected_model(choice, train, candidates, args.device)
    keys = candidates[KEYS]
    output = args.output or MODELS[choice][1]
    output.mkdir(parents=True, exist_ok=True)
    csv = output / "submission.csv"
    align_predictions(original_keys, keys, scores).to_csv(csv, index=False)
    print(
        f"{keys.search_id.nunique():,} searches, {len(keys):,} candidates written to {csv}",
        flush=True,
    )
    print(pack(script, test_path, csv))


if __name__ == "__main__":
    main()
