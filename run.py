"""Train the ranking ensemble or reconstruct a saved run."""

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
from model.snapshot import REFERENCE, load_snapshot, save_snapshot
from preprocessing.dataset import KEYS, read_table


def train(data: Path, keys: pd.DataFrame, output: Path, device: str) -> np.ndarray:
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
    save_snapshot(output / "predictions.npz", keys, base, *corrections)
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


def pack(data: Path, csv: Path) -> Path:
    script = data / "pack_submission.py"
    candidates = data / "test.csv.gz"
    for path in (script, candidates):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Omit --pack to export CSV only.")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "train"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--snapshot", type=Path, default=REFERENCE)
    parser.add_argument(
        "--pack",
        action="store_true",
        help="Run the trusted pack_submission.py supplied with the dataset",
    )
    args = parser.parse_args()
    output = args.output or Path("runs") / args.mode
    output.mkdir(parents=True, exist_ok=True)
    template = read_table(args.data, "sample_submission")[KEYS]
    keys = template.sort_values(KEYS).reset_index(drop=True)
    if args.mode == "replay":
        scores = blend(keys, *load_snapshot(args.snapshot, keys))
    else:
        scores = train(args.data, keys, output, args.device)
    csv = output / "submission.csv"
    align_predictions(template, keys, scores).to_csv(csv, index=False)
    print(
        f"{keys.search_id.nunique():,} searches, {len(keys):,} candidates written to {csv}",
        flush=True,
    )
    if args.pack:
        print(pack(args.data, csv))


if __name__ == "__main__":
    main()
