"""Train the ranking ensemble and export full scores and packed top-10 results."""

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
from preprocessing.dataset import KEYS, read_table, table_path


def train(data: Path, keys: pd.DataFrame, device: str) -> np.ndarray:
    from model.ensemble import train_base
    from model.specialists import train_specialists

    np.random.seed(SEED)
    train_df = read_table(data, "train")
    test_df = read_table(data, "test")
    if not keys.equals(test_df[KEYS].sort_values(KEYS).reset_index(drop=True)):
        raise ValueError(
            "The test rows and the submission template have different keys."
        )
    print(f"Training on {len(train_df):,} rows with {device.upper()}", flush=True)
    reference, base = train_base(train_df, test_df, device)
    if not reference.equals(keys):
        raise ValueError("Base predictions are not in candidate order.")
    ordered = test_df.sort_values(KEYS).reset_index(drop=True)
    del test_df
    gc.collect()
    print("Fitting repeat and pair models", flush=True)
    corrections = train_specialists(train_df, ordered, device)
    return blend(keys, base, *corrections)


def align_predictions(
    template: pd.DataFrame, keys: pd.DataFrame, scores: np.ndarray
) -> pd.DataFrame:
    result = template[KEYS].merge(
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
    parser.add_argument("--output", type=Path, default=Path("runs/train"))
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    args = parser.parse_args()
    script = args.data / "pack_submission.py"
    if not script.is_file():
        parser.error(
            f"Missing {script}. Use the original packer supplied with the dataset."
        )
    candidates = table_path(args.data, "test")
    args.output.mkdir(parents=True, exist_ok=True)
    template = read_table(args.data, "sample_submission")[KEYS]
    keys = template.sort_values(KEYS).reset_index(drop=True)
    scores = train(args.data, keys, args.device)
    csv = args.output / "submission.csv"
    align_predictions(template, keys, scores).to_csv(csv, index=False)
    print(
        f"{keys.search_id.nunique():,} searches, {len(keys):,} candidates written to {csv}",
        flush=True,
    )
    print(pack(script, candidates, csv))


if __name__ == "__main__":
    main()
