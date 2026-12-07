"""Atomic, provenance-bound numeric checkpoints with a last-committed slot."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .io_utils import digest, read, require, write_json


def write_npz(path: Path, **arrays) -> None:
    staged = path.with_suffix(".npz.tmp")
    with staged.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    staged.replace(path)


def write_checkpoint_npz(path: Path, arrays: dict) -> None:
    """Write the ordinary NPZ schema with fast deflate for large numeric checkpoints."""
    staged = path.with_suffix(".npz.tmp")
    with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for key, array in arrays.items():
            with archive.open(f"{key}.npy", "w", force_zip64=True) as entry:
                np.lib.format.write_array(entry, array, allow_pickle=False)
    staged.replace(path)


def archive_path(directory: Path, slot: int) -> Path:
    return directory / ("checkpoint.npz" if slot == 0 else "checkpoint_alt.npz")


def checked_manifest(directory: Path, identity: dict):
    manifest = directory / "checkpoint.json"
    if not manifest.exists():
        return None
    saved = read(manifest)
    require(saved.get("identity") == identity, f"Checkpoint provenance differs: {directory}")
    slot = saved.get("slot")
    require(type(slot) is int and slot in (0, 1), "Invalid checkpoint slot")
    archive = archive_path(directory, slot)
    require(archive.is_file() and digest(archive) == saved.get("sha256"),
            f"Checkpoint hash differs: {directory}")
    return saved


class Checkpoint:
    def __init__(self, directory: Path, identity: dict, resume: bool):
        self.directory = directory
        self.identity = identity
        self.manifest = directory / "checkpoint.json"
        self.slot = None
        self.state = None
        directory.mkdir(parents=True, exist_ok=True)
        if self.manifest.exists():
            require(resume, "Existing checkpoint requires explicit resume")
            saved = checked_manifest(directory, identity)
            self.slot = saved["slot"]
            with np.load(self.archive(self.slot), allow_pickle=False) as arrays:
                self.state = {**saved["state"], **{key: arrays[key] for key in arrays.files}}

    def archive(self, slot: int) -> Path:
        return archive_path(self.directory, slot)

    def save(self, state: dict) -> None:
        numeric = {key: value for key, value in state.items() if isinstance(value, np.ndarray)}
        metadata = {key: value for key, value in state.items() if key not in numeric}
        slot = 1 if self.slot == 0 else 0
        archive = self.archive(slot)
        write_checkpoint_npz(archive, numeric)
        write_json(self.manifest, dict(slot=slot, sha256=digest(archive), identity=self.identity,
                                       state=metadata))
        self.slot = slot
