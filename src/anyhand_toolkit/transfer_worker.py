"""Disposable child process for archive inspection/extraction/validation.

Invoked by the transfer runner, not by users. No network access or credentials
are needed here. The parent imposes time and (on Windows) process-memory limits.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time
import warnings
from .transfer_progress import WorkerProgress


def limit_linux_memory(memory_mib):
    """Cap this disposable worker's address space before processing archives."""
    if sys.platform != "linux":
        return None
    import resource
    limit = int(memory_mib) * 1024 * 1024
    if limit <= 0:
        raise ValueError("Worker memory budget must be positive")
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    for inherited in (soft, hard):
        if inherited != resource.RLIM_INFINITY:
            limit = min(limit, inherited)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    return resource.getrlimit(resource.RLIMIT_AS)[0]


def check_tar_end(path, members):
    """Reject truncated payloads, absent EOF blocks, and nonzero trailing data."""
    size = Path(path).stat().st_size
    end = max((m.offset_data + ((m.size + 511) // 512) * 512 for m in members), default=0)
    if size < end + 1024 or size % 512:
        raise ValueError("TAR is truncated or lacks two end-of-archive blocks")
    with open(path, "rb") as stream:
        stream.seek(end)
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            if chunk.strip(b"\0"):
                raise ValueError("Nonzero bytes after the last TAR member")


def index_bundle(request, progress=None):
    from .manifest import safe_relative_path
    path = Path(request["archive"])
    results, names, members = [], set(), []
    source_kind = None
    # Outer bundles are the uncompressed TAR-of-TARs used for this release.
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if len(members) >= request.get("max_members", 10000):
                raise ValueError("Outer archive exceeds member limit")
            members.append(member)
            if progress:
                progress("Index bundle", member.offset_data, path.stat().st_size)
            safe_relative_path(member.name.rstrip("/"))
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError("Archives must contain only regular files/directories")
            kind = "bundle" if member.name.endswith(".tar") else "standard"
            if source_kind is None:
                source_kind = kind
            if kind != source_kind:
                raise ValueError("Archive mixes inner TARs and sample files")
            if kind == "standard" and not request.get("allow_standard_shards", False):
                raise ValueError("Outer bundles must contain only regular .tar files/directories")
            normalized = member.name.casefold()
            if normalized in names:
                raise ValueError("Duplicate inner TAR name")
            if not 0 < member.size <= request["max_shard_bytes"]:
                raise ValueError("Inner shard exceeds size limit or is empty")
            names.add(normalized)
            if source_kind == "bundle":
                results.append(dict(name=member.name, size_bytes=member.size, offset=member.offset_data))
    check_tar_end(path, members)
    if source_kind == "standard":
        if path.stat().st_size > request["max_shard_bytes"]:
            raise ValueError("Standard source TAR exceeds shard size limit")
        name = str(safe_relative_path(request["source_filename"]))
        if not name.endswith(".tar"):
            raise ValueError("Standard source filename must end in .tar")
        results = [dict(name=name, size_bytes=path.stat().st_size, offset=0)]
    if not results:
        raise ValueError("Outer bundle contains no standard TAR shards")
    if progress:
        progress("Index bundle", path.stat().st_size, path.stat().st_size)
    return {"members": results, "source_kind": source_kind}


def validate_shard(path, expected_samples=1024, require_mask=False, progress=None):
    import numpy as np
    from PIL import Image, ImageFile
    from .io import Shard, _read_member
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    Image.MAX_IMAGE_PIXELS = 4096 * 4096
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    count = 0
    if progress:
        progress("Validate samples", 0, expected_samples, "sample")
    with Shard(path) as shard:
        if len(shard) != expected_samples:
            raise ValueError(f"Expected {expected_samples} samples; found {len(shard)}")
        # PNG verify checks chunk CRCs. Loading each sample then checks decoding
        # and all image/depth dimensions. JPEG loading rejects truncated input.
        import io
        for key in shard.keys:
            fields = shard._index[key]
            if ".depth.png" not in fields or ".data.pyd" not in fields:
                raise ValueError(f"{key}: incomplete image-depth-label triplet")
            if require_mask and ".mask.png" not in fields:
                raise ValueError(f"{key}: missing required mask")
            for suffix, member in fields.items():
                if suffix.endswith((".png", ".jpg", ".jpeg")):
                    with Image.open(io.BytesIO(_read_member(shard._tar, member))) as image:
                        image.verify()
            sample = shard[key]
            if sample.depth_raw is None or sample.depth_raw.dtype != np.uint16:
                raise ValueError(f"{key}: missing/invalid uint16 depth")
            sample.depth_m
            for annotation in sample.annotations:
                for name, shapes in (("keypoints_2d", {(21, 2), (21, 3)}),
                                     ("keypoints_3d", {(21, 3), (21, 4)})):
                    points = np.asarray(annotation.get(name))
                    if points.shape not in shapes or points.dtype.kind not in "fiu":
                        raise ValueError(f"{key}: missing or malformed {name}")
                    dims = 2 if name == "keypoints_2d" else 3
                    valid = points[:, dims] > 0 if points.shape[1] > dims else np.ones(21, dtype=bool)
                    if not np.isfinite(points[valid, :dims]).all():
                        raise ValueError(f"{key}: nonfinite labelled {name}")
            count += 1
            if progress:
                progress("Validate samples", count, expected_samples, "sample")
        check_tar_end(path, shard._tar.getmembers())
    digest = hashlib.sha256()
    done, size = 0, Path(path).stat().st_size
    if progress:
        progress("Shard SHA-256", 0, size)
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
            done += len(chunk)
            if progress:
                progress("Shard SHA-256", done, size)
    return dict(samples=count, size_bytes=Path(path).stat().st_size, sha256=digest.hexdigest())


def extract_and_validate(request, progress=None):
    output = Path(request["output"])
    remaining = request["size_bytes"]
    if progress:
        progress("Extract shard", 0, remaining)
    if not 0 < remaining <= request["max_shard_bytes"]:
        raise ValueError("Inner shard exceeds extraction limit")
    # Names from the archive are never used as local paths. Copy only the
    # indexed byte range into the parent's designated candidate file.
    with open(request["archive"], "rb") as source, output.open("xb") as target:
        source.seek(request["offset"])
        while remaining:
            chunk = source.read(min(remaining, 4 * 1024 * 1024))
            if not chunk:
                raise ValueError("Truncated inner TAR payload")
            target.write(chunk)
            remaining -= len(chunk)
            if progress:
                progress("Extract shard", request["size_bytes"] - remaining, request["size_bytes"])
    return validate_shard(output, request["expected_samples"], request.get("require_mask", False), progress)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--reply", required=True)
    parser.add_argument("--gate", required=True)
    args = parser.parse_args()
    # Wait until the parent has assigned this process to its memory-limited job.
    deadline = time.monotonic() + 30
    while not Path(args.gate).exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Parent did not release worker gate")
        time.sleep(.05)
    try:
        request = json.loads(Path(args.request).read_text(encoding="utf-8"))
        address_space_limit = limit_linux_memory(request.get("memory_mib", 2048))
        progress = WorkerProgress(request.get("progress_path"))
        if request["action"] == "index":
            result = index_bundle(request, progress)
        elif request["action"] == "health":
            import numpy
            from PIL import Image
            result = {"numpy": numpy.__version__, "pillow": Image.__version__,
                      "address_space_limit_bytes": address_space_limit}
        elif request["action"] == "extract":
            result = extract_and_validate(request, progress)
        elif request["action"] == "validate":
            result = validate_shard(request["path"], request["expected_samples"], request.get("require_mask", False), progress)
        else:
            raise ValueError("Unknown worker action")
        reply = dict(ok=True, result=result)
    except Exception as exc:
        reply = dict(ok=False, error_type=type(exc).__name__, error=str(exc)[:1000])
    Path(args.reply).write_text(json.dumps(reply), encoding="utf-8")
    return 0 if reply["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
