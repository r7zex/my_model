"""Store anonymous model outputs in canonical candidate order."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.dataset import KEYS

REFERENCE = Path(__file__).with_name("reference.npz")
COMPONENTS = ("base", "repeat", "pair", "has_repeat", "has_pair")


def fingerprint(keys: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(keys[KEYS], index=False).to_numpy("<u8")
    return hashlib.sha256(values.tobytes()).hexdigest()


def save_snapshot(path: Path, keys: pd.DataFrame, *arrays: np.ndarray) -> None:
    np.savez_compressed(
        path,
        fingerprint=fingerprint(keys),
        **dict(zip(COMPONENTS, arrays, strict=True)),
    )


def load_snapshot(path: Path, keys: pd.DataFrame) -> tuple[np.ndarray, ...]:
    with np.load(path, allow_pickle=False) as data:
        if data["fingerprint"].item() != fingerprint(keys):
            raise ValueError(
                "Candidate keys differ from the saved run. Check the dataset or retrain."
            )
        values = tuple(data[k] for k in COMPONENTS)
    if any(v.shape != (len(keys),) or not np.isfinite(v).all() for v in values):
        raise ValueError("Invalid prediction array")
    if any(v.dtype != np.bool_ for v in values[3:]):
        raise ValueError("Invalid eligibility mask")
    return values
