"""Small, atomic stage caches. A directory alone never means a job finished."""
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

import pandas as pd


def file_identity(path):
    path = Path(path)
    if not path.is_file():
        return str(path.resolve()), None
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def config_identity(component):
    """Include configuration and identities of external files referenced by it."""
    def convert(value):
        if isinstance(value, Path):
            return file_identity(value)
        if isinstance(value, dict):
            return {str(k): convert(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        return value

    if hasattr(component, "model_dump"):
        return convert(component.model_dump())
    return f"{type(component).__module__}.{type(component).__qualname__}"


def cache_key(*parts):
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, default=str).encode()
    ).hexdigest()


def frame_identity(frame):
    # Trainers produce float32; TSV reloads infer float64 and string columns.
    # Hash the same values on both the fresh-training and cached-loading paths.
    values = frame
    if all(pd.api.types.is_float_dtype(dtype) for dtype in frame.dtypes):
        values = frame.astype("float32")
    digest = hashlib.sha256(pd.util.hash_pandas_object(values, index=True).values.tobytes())
    digest.update(str([str(column) for column in frame.columns]).encode())
    return digest.hexdigest()


def atomic_pickle(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_stage(path, key, logger=None):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with path.open("rb") as handle:
            record = pickle.load(handle)
        if record["key"] != key:
            return None
        if any(tuple(identity) != file_identity(name)
               for name, identity in record.get("artifacts", {}).items()):
            return None
        return record["result"]
    except (OSError, EOFError, pickle.UnpicklingError, ValueError, TypeError, KeyError, AttributeError):
        if logger is not None:
            logger.warning(f"Ignoring incomplete stage cache: {path}")
        return None


def save_stage(path, key, result, artifacts=()):
    atomic_pickle(path, {
        "key": key,
        "result": result,
        "artifacts": {str(Path(p).resolve()): file_identity(p) for p in artifacts},
    })
