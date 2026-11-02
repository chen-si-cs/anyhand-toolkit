"""Restricted decoding of the legacy [dict] NumPy pickle format."""

import io
from importlib import import_module
import pickle
import numpy as np

MAX_METADATA_BYTES = 8 * 1024 * 1024
_NUMPY_CORE = "numpy._core" if hasattr(np, "_core") else "numpy.core"


class MetadataError(ValueError):
    pass


class _NumpyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return getattr(np, name)
        # NumPy 1.x and 2.x serialize different module paths.
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"}:
            if name in {"_reconstruct", "scalar"}:
                return getattr(import_module(f"{_NUMPY_CORE}.multiarray"), name)
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return import_module(f"{_NUMPY_CORE}.numeric")._frombuffer
        raise MetadataError(f"Unsupported pickle global: {module}.{name}")

    def persistent_load(self, pid):
        raise MetadataError("Persistent pickle references are unsupported")


def _validate(value, depth=0):
    if depth > 32:
        raise MetadataError("Metadata nesting exceeds 32 levels")
    if isinstance(value, (np.ndarray, np.generic)):
        if value.dtype.kind not in "biuf":
            raise MetadataError("Only boolean and real numeric NumPy values are supported")
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise MetadataError("Annotation keys must be strings")
            _validate(item, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate(item, depth + 1)
    elif value is not None and not isinstance(value, (str, bool, int, float)):
        raise MetadataError(f"Unsupported metadata value: {type(value).__name__}")


def validate_annotations(value):
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or not value or not all(isinstance(v, dict) for v in value):
        raise MetadataError("Expected a non-empty list of annotation dictionaries")
    _validate(value)
    return value


def loads_metadata(payload):
    if len(payload) > MAX_METADATA_BYTES:
        raise MetadataError("Metadata exceeds the 8 MiB limit")
    try:
        value = _NumpyUnpickler(io.BytesIO(payload)).load()
    except MetadataError:
        raise
    except Exception as exc:
        raise MetadataError(f"Invalid annotation pickle: {exc}") from exc
    return validate_annotations(value)

