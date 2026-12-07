"""Atomically persist raw particle arrays without exposing partial NPZ files."""
from pathlib import Path

import numpy as np


def write_npz(path: Path, **arrays) -> None:
    staged = path.with_suffix(".npz.tmp")
    with staged.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    staged.replace(path)
