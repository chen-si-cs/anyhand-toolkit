"""Read shards without extracting files; write compatible shards atomically."""

from dataclasses import dataclass
import glob
import io
from pathlib import Path
import pickle
import tarfile
import os
import tempfile
import numpy as np
from PIL import Image
from .metadata import loads_metadata, validate_annotations, MAX_METADATA_BYTES

SUFFIXES = (".data.pyd", ".depth.png", ".mask.png", ".jpg", ".jpeg", ".png")
MAX_MEMBER_BYTES = 64 * 1024 * 1024


def _split_name(name):
    # Standard shards are flat; outer bundles are handled separately.
    if "/" in name or "\\" in name or ":" in name or name.startswith("."):
        raise ValueError(f"Expected a flat standard shard member, got {name!r}")
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            key = name[:-len(suffix)]
            if not key:
                raise ValueError("Empty sample key")
            return key, suffix
    raise ValueError(f"Unknown shard member {name!r}; nested TAR bundles must be unpacked first")


@dataclass
class Sample:
    key: str
    rgb: np.ndarray
    depth_raw: np.ndarray | None
    mask: np.ndarray | None
    annotations: list[dict]
    shard: str = ""

    @property
    def uid(self):
        """Keys may repeat across shards; include the shard path in the identity."""
        return f"{self.shard}::{self.key}"

    @property
    def annotation(self):
        if len(self.annotations) != 1:
            raise ValueError("Multiple hands: select sample.annotations[index] explicitly")
        return self.annotations[0]

    @property
    def depth_m(self):
        """Float32 metres, with invalid raw depth codes represented as NaN."""
        if self.depth_raw is None:
            return None
        meta = self.annotations[0]
        if "depth_scale_to_m" not in meta:
            raise ValueError("Missing depth_scale_to_m; do not infer units from pixel values")
        scale = float(meta["depth_scale_to_m"])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("depth_scale_to_m must be finite and positive")
        depth = self.depth_raw.astype(np.float32) * scale
        invalid = meta.get("depth_invalid_code", 0)
        depth[(self.depth_raw == invalid) | ~np.isfinite(depth)] = np.nan
        return depth


def _image(payload):
    with Image.open(io.BytesIO(payload)) as img:
        return np.array(img)


def _decode(key, fields, shard):
    images = [s for s in (".jpg", ".jpeg", ".png") if s in fields]
    if len(images) != 1 or ".data.pyd" not in fields:
        raise ValueError(f"{shard}::{key}: expected one RGB file and .data.pyd")
    with Image.open(io.BytesIO(fields[images[0]])) as img:
        rgb = np.array(img.convert("RGB"))
    depth = _image(fields[".depth.png"]) if ".depth.png" in fields else None
    if depth is not None:
        if depth.ndim != 2 or depth.dtype.kind not in "ui" or depth.min() < 0 or depth.max() > 65535:
            raise ValueError(f"{key}: depth must be a uint16-compatible grayscale PNG")
        depth = depth.astype(np.uint16)
        if depth.shape != rgb.shape[:2]:
            raise ValueError(f"{key}: depth and RGB sizes differ")
    mask = _image(fields[".mask.png"]) if ".mask.png" in fields else None
    if mask is not None and (mask.ndim != 2 or mask.shape != rgb.shape[:2]):
        raise ValueError(f"{key}: mask must match RGB height and width")
    return Sample(key, rgb, depth, mask, loads_metadata(fields[".data.pyd"]), str(shard))


def _read_member(archive, member):
    limit = MAX_METADATA_BYTES if member.name.endswith(".data.pyd") else MAX_MEMBER_BYTES
    if not member.isfile() or member.size > limit or member.size < 0:
        raise ValueError(f"Unsupported or oversized TAR member: {member.name}")
    with archive.extractfile(member) as stream:
        payload = stream.read(limit + 1)
    if len(payload) != member.size:
        raise ValueError(f"Truncated TAR member: {member.name}")
    return payload


class Shard:
    """Indexed random access to a local, uncompressed standard TAR.

    The index holds names/offsets, not decoded arrays. Use one instance per worker.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._tar = tarfile.open(self.path, "r:")
        self._index = {}
        try:
            for member in self._tar:
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"Unsupported TAR member: {member.name}")
                key, suffix = _split_name(member.name)
                fields = self._index.setdefault(key, {})
                if suffix in fields:
                    raise ValueError(f"Duplicate member: {member.name}")
                fields[suffix] = member
            self.keys = tuple(self._index)
        except Exception:
            self.close()
            raise

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, key):
        if isinstance(key, int):
            key = self.keys[key]
        fields = self._index[key]
        return _decode(key, {s: _read_member(self._tar, m) for s, m in fields.items()}, self.path)

    def __iter__(self):
        for key in self.keys:
            yield self[key]

    def close(self):
        self._tar.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def resolve_shards(paths):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    result = []
    for value in paths:
        value = str(value)
        if glob.has_magic(value):
            matches = sorted(glob.glob(value, recursive=True))
            if not matches:
                raise FileNotFoundError(f"No shards match {value}")
            result.extend(Path(p) for p in matches)
        elif Path(value).is_dir():
            matches = sorted(Path(value).rglob("*.tar"))
            if not matches:
                raise FileNotFoundError(f"No TAR shards in {value}")
            result.extend(matches)
        else:
            result.append(Path(value))
    if not result:
        raise ValueError("No shards supplied")
    return result


def iter_samples(paths, *, worker_id=0, num_workers=1):
    """Read grouped members sequentially, holding one sample at a time.

    Split at shard boundaries for DataLoader or distributed workers. Members of
    a sample must be adjacent, as in the original converter. No URLs are fetched
    implicitly: download/cache remote shards with the manifest tools first.
    """
    if num_workers < 1 or not 0 <= worker_id < num_workers:
        raise ValueError("Require num_workers >= 1 and 0 <= worker_id < num_workers")
    for path in resolve_shards(paths)[worker_id::num_workers]:
        with tarfile.open(path, "r|*") as archive:
            current, fields, seen = None, {}, set()
            for member in archive:
                if member.isdir():
                    continue
                key, suffix = _split_name(member.name)
                if key != current:
                    if current is not None:
                        yield _decode(current, fields, path)
                        seen.add(current)
                    if key in seen:
                        raise ValueError(f"Non-adjacent sample members: {key}; use indexed Shard")
                    current, fields = key, {}
                if suffix in fields:
                    raise ValueError(f"Duplicate member: {member.name}")
                fields[suffix] = _read_member(archive, member)
            if current is not None:
                yield _decode(current, fields, path)


def write_shard(path, samples):
    """Write one standard uncompressed TAR; preserve original annotation values.

    Output RGB is PNG to avoid another lossy JPEG encode. Existing files are
    never overwritten. This is for subsets/conversions, not modifying originals.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
    os.close(fd)
    try:
        with tarfile.open(temporary, "w", format=tarfile.PAX_FORMAT) as archive:
            keys = set()
            for sample in samples:
                _split_name(sample.key + ".data.pyd")
                if sample.key in keys:
                    raise ValueError(f"Duplicate sample key: {sample.key}")
                keys.add(sample.key)
                if sample.rgb.dtype != np.uint8 or sample.rgb.ndim != 3 or sample.rgb.shape[2] != 3:
                    raise ValueError("RGB must be an H x W x 3 uint8 array")
                fields = {".data.pyd": pickle.dumps(validate_annotations(sample.annotations), protocol=4)}
                for suffix, array in ((".png", sample.rgb), (".depth.png", sample.depth_raw), (".mask.png", sample.mask)):
                    if array is None:
                        continue
                    if suffix != ".png" and (array.ndim != 2 or array.shape != sample.rgb.shape[:2]):
                        raise ValueError("Depth/mask must match RGB height and width")
                    if suffix == ".depth.png" and array.dtype != np.uint16:
                        raise ValueError("depth_raw must be uint16")
                    if suffix == ".mask.png" and array.dtype != np.uint8:
                        raise ValueError("mask must be uint8")
                    stream = io.BytesIO()
                    Image.fromarray(array).save(stream, format="PNG")
                    fields[suffix] = stream.getvalue()
                for suffix, payload in sorted(fields.items()):
                    limit = MAX_METADATA_BYTES if suffix == ".data.pyd" else MAX_MEMBER_BYTES
                    if len(payload) > limit:
                        raise ValueError(f"Member exceeds size limit: {sample.key}{suffix}")
                    member = tarfile.TarInfo(sample.key + suffix)
                    member.size = len(payload)
                    archive.addfile(member, io.BytesIO(payload))
            if not keys:
                raise ValueError("Cannot write an empty shard")
        # Hard link is an atomic create-if-absent, avoiding overwrite races.
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)

