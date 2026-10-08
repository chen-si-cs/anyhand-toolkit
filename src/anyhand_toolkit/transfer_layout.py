"""Preserve Dataverse split folders with the release's category names."""

from pathlib import PurePosixPath
from .manifest import safe_relative_path


CATEGORY_NAMES = {"dpx": "single", "gxl-indoor": "interact-indoor",
                  "gxl-ourdoor": "interact-outdoor", "gxl-outdoor": "interact-outdoor"}


class LayoutCollisionError(ValueError):
    pass


def source_directory(bundle):
    directory = bundle.get("directory", "")
    if directory:
        return str(safe_relative_path(directory.rstrip("/")))
    parent = safe_relative_path(bundle["filename"]).parent
    return "" if str(parent) == "." else str(parent)


def shard_remote_path(bundle, member):
    member = safe_relative_path(member)
    directory = source_directory(bundle)
    relative = PurePosixPath(directory) / member.name if directory else member
    parts = [CATEGORY_NAMES.get(part, part) for part in relative.parts]
    return str(safe_relative_path("/".join(["data", *parts])))


def check_unique_paths(rows):
    seen = {}
    for row in rows:
        key = (row["bundle_id"], row["name"])
        path = row["new_path"].casefold()
        if path in seen and seen[path] != key:
            raise LayoutCollisionError(f"Source shards map to the same HF path: {row['new_path']}")
        seen[path] = key
