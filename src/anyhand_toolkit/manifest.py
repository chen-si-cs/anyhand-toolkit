"""Portable, checksummed release manifests and resumable HTTP downloads."""

from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from urllib.request import Request, urlopen
from urllib.parse import urlparse
import os
import shutil
import tempfile


def safe_relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError(f"Invalid portable relative path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in {"", ".", ".."} for p in value.split("/")):
        raise ValueError(f"Invalid portable relative path: {value!r}")
    return path


def target_path(root, relative):
    root = Path(root).resolve()
    path = root.joinpath(*safe_relative_path(relative).parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError("Destination escapes download directory")
    return path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ShardRecord:
    path: str
    size_bytes: int
    sha256: str
    samples: int | None = None
    split: str | None = None
    url: str | None = None

    def __post_init__(self):
        safe_relative_path(self.path)
        if not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise ValueError("size_bytes must be a nonnegative integer")
        if not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("sha256 must be a lowercase 64-character digest")
        if self.samples is not None and (not isinstance(self.samples, int) or self.samples < 0):
            raise ValueError("samples must be a nonnegative integer or null")
        if self.url is not None and urlparse(self.url).scheme not in {"http", "https"}:
            raise ValueError("Downloads support HTTP(S) URLs only")


def save_manifest(path, records):
    records = list(records)
    if len({r.path for r in records}) != len(records):
        raise ValueError("Duplicate manifest paths")
    Path(path).write_text(json.dumps({"schema_version": 1, "shards": [asdict(r) for r in records]},
                                    indent=2) + "\n", encoding="utf-8")


def load_manifest(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema_version")
    records = [ShardRecord(**row) for row in payload["shards"]]
    if len({r.path for r in records}) != len(records):
        raise ValueError("Duplicate manifest paths")
    return records


def build_manifest(paths, root, *, split=None, base_url=None, bundles=False):
    from .io import Shard, resolve_shards
    from urllib.parse import quote
    root = Path(root).resolve()
    records = []
    for path in resolve_shards(paths):
        relative = path.resolve().relative_to(root).as_posix()
        if bundles:
            count = None
        else:
            with Shard(path) as shard:
                count = len(shard)
        records.append(ShardRecord(relative, path.stat().st_size, sha256_file(path), count, split,
                                   base_url.rstrip("/") + "/" + quote(relative) if base_url else None))
    return records


def verify_record(record, root):
    path = target_path(root, record.path)
    if not path.is_file() or path.stat().st_size != record.size_bytes:
        raise ValueError(f"Missing file or incorrect size: {record.path}")
    if sha256_file(path) != record.sha256:
        raise ValueError(f"Checksum mismatch: {record.path}")
    return path


def download_record(record, root, *, timeout=60):
    """Resume into .part, verify length/SHA-256, then atomically finalize.

    A server ignoring Range restarts the partial download. Use one downloader
    per destination; concurrent writes to the same file are unsupported.
    """
    path = target_path(root, record.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return verify_record(record, root)
    if not record.url:
        raise ValueError(f"Missing download URL: {record.path}")
    partial = path.with_name(path.name + ".part")
    state_path = path.with_name(path.name + ".part.json")
    # Reject existing symlinks, including dangling links, before writing.
    if partial.is_symlink() or state_path.is_symlink():
        raise ValueError("Partial-download paths must not be symlinks")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > record.size_bytes:
        raise ValueError(f"Partial file is larger than expected: {partial}")
    if offset == record.size_bytes and partial.exists():
        if sha256_file(partial) != record.sha256:
            raise ValueError(f"Checksum mismatch: {partial}; remove this partial file to retry")
    else:
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if state.get("url") not in (None, record.url) or state.get("sha256") not in (None, record.sha256):
            raise ValueError("Partial file belongs to a different release; remove it to retry")
        headers = {"Accept-Encoding": "identity", "User-Agent": "anyhand-toolkit/0.1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            if state.get("etag"):
                headers["If-Range"] = state["etag"]
        with urlopen(Request(record.url, headers=headers), timeout=timeout) as response:
            status = response.status
            if status == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if not match or int(match[1]) != offset or int(match[3]) != record.size_bytes:
                    raise ValueError("Server returned an unexpected Content-Range")
                if int(match[2]) != record.size_bytes - 1:
                    raise ValueError("Server returned an incomplete byte range")
                mode = "ab"
            elif status == 200:
                offset, mode = 0, "wb"
            else:
                raise ValueError(f"Unexpected HTTP status: {status}")
            state_path.write_text(json.dumps({"url": record.url, "sha256": record.sha256,
                                             "etag": response.headers.get("ETag")}), encoding="utf-8")
            with partial.open(mode) as stream:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    offset += len(chunk)
                    if offset > record.size_bytes:
                        raise ValueError("Download exceeded expected size")
                    stream.write(chunk)
        if partial.stat().st_size != record.size_bytes or sha256_file(partial) != record.sha256:
            raise ValueError(f"Size or checksum mismatch: {partial}; inspect/remove it before retrying")
    os.link(partial, path)
    partial.unlink()
    state_path.unlink(missing_ok=True)
    return path


def unpack_bundle(bundle, destination):
    """Extract only regular .tar members from an outer Dataverse TAR bundle.

    Preserve relative subdirectories, refuse unsafe paths/links and overwrites.
    Nested shards are copied byte-for-byte; no labels or images are extracted.
    """
    destination = Path(destination)
    with tarfile.open(bundle, "r:*") as archive:
        members = archive.getmembers()
        plans, seen = [], set()
        for member in members:
            if member.isdir():
                safe_relative_path(member.name.rstrip("/"))
                continue
            if not member.isfile() or not member.name.endswith(".tar"):
                raise ValueError(f"Bundle must contain only regular TAR shards: {member.name}")
            path = target_path(destination, member.name)
            normalized = str(path).casefold() if os.name == "nt" else str(path)
            if normalized in seen or path.exists():
                raise FileExistsError(path)
            seen.add(normalized)
            plans.append((member, path))
        if not plans:
            raise ValueError("Bundle contains no TAR shards")
        results = []
        for member, path in plans:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
            try:
                with os.fdopen(fd, "wb") as out, archive.extractfile(member) as source:
                    shutil.copyfileobj(source, out, length=1024 * 1024)
                if Path(temporary).stat().st_size != member.size:
                    raise ValueError(f"Truncated bundle member: {member.name}")
                os.link(temporary, path)
                results.append(path)
            finally:
                Path(temporary).unlink(missing_ok=True)
        return results

