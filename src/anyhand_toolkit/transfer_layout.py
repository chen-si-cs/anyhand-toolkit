"""Preserve Dataverse split folders with the release's category names."""

from pathlib import PurePosixPath
from .manifest import safe_relative_path


CATEGORY_NAMES = {"dpx": "single", "gxl-indoor": "interact-indoor",
                  "gxl-ourdoor": "interact-outdoor", "gxl-outdoor": "interact-outdoor",
                  "graspxl_env": "interact-env", "graspxl_indoor": "interact-indoor",
                  "dpx_envmap": "single-env", "dpx_indoor": "single-indoor",
                  "graspxl_envmap": "interact-env"}


class LayoutCollisionError(ValueError):
    pass


def source_directory(bundle):
    directory = bundle.get("directory", "")
    if directory:
        return str(safe_relative_path(directory.rstrip("/")))
    parent = safe_relative_path(bundle["filename"]).parent
    return "" if str(parent) == "." else str(parent)


def shard_remote_path(bundle, member, target_split=None):
    member = safe_relative_path(member)
    directory = source_directory(bundle)
    if target_split is not None:
        if target_split != "test":
            raise LayoutCollisionError("Only the explicit test split is supported here")
        source_parts = list(PurePosixPath(directory).parts) if directory else []
        if "train" in source_parts or "train" in member.parts[:-1]:
            raise LayoutCollisionError("Refusing to route a training source into the test split")
        categories = {CATEGORY_NAMES.get(part, part) for part in [*source_parts, *member.parts[:-1]]}
        categories &= {"single-env", "single-indoor", "interact-env", "interact-indoor"}
        if len(categories) != 1:
            raise LayoutCollisionError(f"Cannot identify one test category from source directory {directory!r} and member {str(member)!r}")
        return str(safe_relative_path(f"data/test/{categories.pop()}/{member.name}"))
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
