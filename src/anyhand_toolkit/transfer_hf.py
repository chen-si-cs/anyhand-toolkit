"""Sequential HF uploads, remote checksum confirmation, and dataset-card output."""

import json
from pathlib import Path
import re
import time
from .manifest import sha256_file
from .transfer_source import atomic_json


def remote_file(api, repo_id, path, revision):
    info = api.get_paths_info(repo_id, [path], repo_type="dataset", revision=revision)
    if not info:
        return None
    file = info[0]
    if not getattr(file, "lfs", None):
        raise RuntimeError(f"HF did not expose a SHA-256 for {path}; cache will not be deleted")
    lfs = file.lfs
    sha = lfs.get("sha256") if isinstance(lfs, dict) else lfs.sha256
    return int(file.size), sha


def remote_identities(api, repo_id, paths, revision):
    files = api.get_paths_info(repo_id, paths, repo_type="dataset", revision=revision)
    result = {}
    for file in files:
        lfs = getattr(file, "lfs", None)
        if not lfs:
            raise RuntimeError(f"HF did not expose a SHA-256 for {file.path}")
        sha = lfs.get("sha256") if isinstance(lfs, dict) else lfs.sha256
        result[file.path] = int(file.size), sha
    return result


def confirm_remote(api, repo_id, path, size, sha, revision):
    observed = remote_file(api, repo_id, path, revision)
    if observed != (size, sha):
        raise RuntimeError(f"HF size/SHA-256 confirmation failed for {path}; local cache retained")


def repair_layout(api, config, state, *, progress=None, log=print):
    """Rename verified uploaded shards through server-side LFS copy/delete."""
    from huggingface_hub import CommitOperationCopy, CommitOperationDelete
    changes = state.layout_plan()
    uploaded = [row for row in changes if row["status"] == "uploaded"]
    if api.repo_info(config["repo_id"], repo_type="dataset").private:
        raise ValueError("HF target must be public")
    if progress:
        progress(0, len(uploaded))
    for offset in range(0, len(uploaded), 50):
        batch = uploaded[offset:offset + 50]
        for attempt in range(config["network_retries"]):
            try:
                head = api.repo_info(config["repo_id"], repo_type="dataset", revision="main").sha
                operations = []
                paths = [path for row in batch for path in (row["old_path"], row["new_path"])]
                observed = remote_identities(api, config["repo_id"], paths, head)
                # Verify all paths in the batch before submitting any changes.
                for row in batch:
                    expected = row["size_bytes"], row["sha256"]
                    old, new = observed.get(row["old_path"]), observed.get(row["new_path"])
                    if new is not None and new != expected:
                        raise ValueError(f"Destination collision: {row['new_path']}; refusing to overwrite")
                    if old is not None and old != expected:
                        raise ValueError(f"Source checksum changed: {row['old_path']}; refusing to remove it")
                    if old is None and new is None:
                        raise ValueError(f"Neither old nor new uploaded shard exists: {row['old_path']}")
                    if new is None:
                        operations.append(CommitOperationCopy(src_path_in_repo=row["old_path"],
                                                              path_in_repo=row["new_path"], src_revision=head))
                    if old is not None:
                        operations.append(CommitOperationDelete(path_in_repo=row["old_path"]))
                oid = head
                if operations:
                    commit = api.create_commit(repo_id=config["repo_id"], repo_type="dataset", revision="main",
                                               parent_commit=head, operations=operations,
                                               commit_message="Preserve source splits and rename AnyHand categories")
                    oid = commit.oid
                confirmed = remote_identities(api, config["repo_id"], paths, oid)
                for row in batch:
                    if confirmed.get(row["new_path"]) != (row["size_bytes"], row["sha256"]):
                        raise RuntimeError(f"Renamed shard size/SHA-256 mismatch: {row['new_path']}")
                    if row["old_path"] in confirmed:
                        raise RuntimeError(f"Old shard path still exists: {row['old_path']}")
                state.apply_layout_changes(batch, commit=oid)
                for row in batch:
                    log(f"MOVED {row['old_path']} -> {row['new_path']}")
                    state.event("layout-repaired", dict(old_path=row["old_path"], path=row["new_path"], commit_oid=oid))
                if progress:
                    progress(offset + len(batch), len(uploaded))
                break
            except ValueError:
                raise
            except Exception as exc:
                if attempt + 1 == config["network_retries"]:
                    raise
                log(f"HF layout repair retry {attempt + 1}: {type(exc).__name__}")
                time.sleep(min(2 ** attempt, 30))
    state.apply_layout_changes([row for row in changes if row["status"] != "uploaded"])
    return len(changes)


def delete_smoke_files(api, config, rows, *, progress=None, log=print):
    """Delete only checksum-matching old/new paths owned by selected shards."""
    from huggingface_hub import CommitOperationDelete
    if api.repo_info(config["repo_id"], repo_type="dataset").private:
        raise ValueError("HF target must be public")
    owned = {}
    for row in rows:
        for path in {row["old_path"], row["new_path"]}:
            owned[path] = row
    paths = sorted(owned)
    if progress:
        progress(0, len(paths))
    for offset in range(0, len(paths), 100):
        batch = paths[offset:offset + 100]
        for attempt in range(config["network_retries"]):
            try:
                head = api.repo_info(config["repo_id"], repo_type="dataset", revision="main").sha
                observed = remote_identities(api, config["repo_id"], batch, head)
                operations = []
                for path, identity in observed.items():
                    row = owned[path]
                    if not row["sha256"] or identity != (row["size_bytes"], row["sha256"]):
                        raise ValueError(f"HF file does not match smoke checkpoint: {path}; refusing to delete it")
                    operations.append(CommitOperationDelete(path_in_repo=path))
                oid = head
                if operations:
                    commit = api.create_commit(repo_id=config["repo_id"], repo_type="dataset", revision="main",
                                               parent_commit=head, operations=operations,
                                               commit_message="Reset verified AnyHand smoke-test shards")
                    oid = commit.oid
                if api.get_paths_info(config["repo_id"], batch, repo_type="dataset", revision=oid):
                    raise RuntimeError("Some selected smoke shard paths still exist after deletion")
                for operation in operations:
                    log(f"DELETED HF {operation.path_in_repo}")
                if progress:
                    progress(offset + len(batch), len(paths))
                break
            except ValueError:
                raise
            except Exception as exc:
                if attempt + 1 == config["network_retries"]:
                    raise
                log(f"HF smoke deletion retry {attempt + 1}: {type(exc).__name__}")
                time.sleep(min(2 ** attempt, 30))


def upload_one(api, config, row, path, *, log=print):
    if Path(path).stat().st_size != row["size_bytes"] or sha256_file(path) != row["sha256"]:
        raise ValueError("Validated local shard changed before upload")
    for attempt in range(config["network_retries"]):
        try:
            head = api.repo_info(config["repo_id"], repo_type="dataset", revision="main").sha
            existing = remote_file(api, config["repo_id"], row["remote_path"], head)
            if existing is not None:
                if existing != (row["size_bytes"], row["sha256"]):
                    raise ValueError(f"Remote path collision: {row['remote_path']}; refusing to overwrite")
                return head
            commit = api.upload_file(path_or_fileobj=str(path), path_in_repo=row["remote_path"],
                                     repo_id=config["repo_id"], repo_type="dataset", revision="main",
                                     parent_commit=head, commit_message=f"Add validated shard {row['remote_path']}")
            confirm_remote(api, config["repo_id"], row["remote_path"], row["size_bytes"], row["sha256"], commit.oid)
            return commit.oid
        except ValueError:
            raise
        except Exception as exc:
            if attempt + 1 == config["network_retries"]:
                raise
            log(f"HF upload/verification retry {attempt + 1}: {type(exc).__name__}")
            time.sleep(min(2 ** attempt, 30))


def validate_card_config(config):
    license_id = config.get("dataset_license")
    if not isinstance(license_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,79}", license_id):
        raise ValueError("Set dataset_license to the actual HF license ID; toolkit MIT is not the dataset license")
    if license_id == "other" and not (config.get("dataset_license_name") and config.get("dataset_license_link")):
        raise ValueError("Custom dataset licenses require dataset_license_name and dataset_license_link")


def resolve_card_config(config, catalogue):
    config = dict(config)
    if config.get("dataset_license") == "dataverse":
        license = catalogue.get("source_license") or {}
        uri = license.get("uri") or license.get("url") or ""
        if "creativecommons.org/publicdomain/zero/1.0" in uri:
            config["dataset_license"] = "cc0-1.0"
        else:
            match = re.search(r"creativecommons\.org/licenses/(by(?:-nc)?(?:-nd|-sa)?)/([\d.]+)", uri)
            if match:
                config["dataset_license"] = "cc-" + match[1] + "-" + match[2]
            elif license.get("name") and uri.startswith("https://"):
                config.update(dataset_license="other", dataset_license_name=license["name"], dataset_license_link=uri)
            else:
                raise ValueError("Dataverse did not expose a reusable license URI; set the actual dataset license explicitly")
    validate_card_config(config)
    return config


def write_hf_docs(directory, config, catalogue, state):
    from huggingface_hub import DatasetCard, DatasetCardData
    validate_card_config(config)
    directory = Path(directory)
    (directory / "manifests").mkdir(parents=True, exist_ok=True)
    summary = state.summary()
    state.export_manifest(directory / "manifests" / "shards.jsonl")
    atomic_json(directory / "transfer_summary.json", summary)
    data = DatasetCardData(license=config["dataset_license"],
                           tags=["hand-pose-estimation", "synthetic-data", "depth", "webdataset"],
                           task_categories=["other"], viewer=False)
    if config["dataset_license"] == "other":
        data.license_name = config["dataset_license_name"]
        data.license_link = config["dataset_license_link"]
    persistent = catalogue["persistent_id"]
    source_url = f"{catalogue['base_url']}/dataset.xhtml?persistentId={persistent}"
    status = "Complete transfer" if summary["complete"] else "Transfer in progress or partial"
    readme = f"""---
{data.to_yaml()}
---

# {config.get('dataset_title') or catalogue.get('title', 'AnyHand')}

Original AnyHand standard TAR shards for synthetic hand-pose research. This is
a distribution mirror of [the Harvard Dataverse source]({source_url}),
persistent ID `{persistent}`, source version `{catalogue['version']}`.

## Release status

**{status}.** Uploaded samples: **{summary['uploaded_samples']:,}**.
Uploaded shards: **{summary['shards'].get('uploaded', 0):,}**.
Quarantined shards: **{summary['shards'].get('quarantined', 0):,}**;
quarantined outer bundles: **{summary['bundles'].get('quarantined', 0):,}**.
Final remote audit commit: `{summary['remote_audit_commit'] or 'not yet audited'}`.
Failed items are excluded, not replaced with partial shards. Check
`transfer_summary.json` before treating this mirror as a complete release.

## Files and integrity

Each published TAR contains exactly **{config['expected_samples']}** samples.
Every sample's RGB, depth, and annotation were decoded and checked locally;
PNG checksums and TAR end markers were checked. Optional masks were checked
when present. Upload size and SHA-256 were confirmed through HF metadata.

Files preserve source split folders, for example `data/train/single/000000.tar`.
Category folders are renamed: `dpx` becomes `single`, `gxl-indoor` becomes
`interact-indoor`, and `gxl-ourdoor`/`gxl-outdoor` become `interact-outdoor`.
`graspxl_env` becomes `interact-env`; `graspxl_indoor` becomes `interact-indoor`.
`manifests/shards.jsonl` lists paths, sizes, sample counts, SHA-256, and source
directory/bundle/member identifiers. Split labels are copied from explicit
source folders when available; use the original release's split definitions.

## Format

```text
00000000.jpg           RGB image (some shards may use PNG/JPEG)
00000000.depth.png     uint16 depth
00000000.mask.png      optional grayscale mask
00000000.data.pyd      legacy NumPy pickle containing [annotation_dict]
```

`keypoints_2d` are full-image pixel coordinates with confidence;
`keypoints_3d` are camera-space metres with confidence. The camera axes are
X right, Y down, Z forward. Do not add `cam_t` again to stored 3D joints.
Multiply raw depth by `depth_scale_to_m` to get metres; the invalid depth code
is given by `depth_invalid_code`. Confidence is not a verified occlusion mask.
Read original labels without executing unrestricted pickle code.

## Access

Use [AnyHand Toolkit](https://github.com/chen-si-cs/anyhand-toolkit), which
includes an RGB/depth/keypoint notebook and a lightweight TAR reader:

```bash
python -m pip install git+https://github.com/chen-si-cs/anyhand-toolkit.git
python -m pip install huggingface_hub
hf download {config['repo_id']} --repo-type dataset --include "data/**/*.tar" --local-dir data
```

```python
from anyhand_toolkit import Shard
with Shard("data/data/train/single/000000.tar") as shard:
    sample = shard[0]
rgb, depth_m, labels = sample.rgb, sample.depth_m, sample.annotation
```

Replace the example with a path from the manifest. The download command
preserves the repository's `data/` prefix. For a small subset, pass exact paths
to `hf download` rather than downloading all TARs. Automatic dataset preview
is disabled because the original annotation format uses legacy pickle.

## License and citation

Dataset license: **{config['dataset_license']}**. This is separate from the
toolkit's MIT code license. Follow the original release's licensing and
third-party asset conditions. Source: `{persistent}`, version `{catalogue['version']}`.

{config.get('paper_citation') or 'For citation, use the citation supplied by the original Dataverse release.'}

## Uses and limitations

This distribution supports hand-pose research using rendered RGB, depth,
and stored labels. Synthetic appearance and pose coverage may differ from
real images. The source release remains authoritative for generation methods,
sampling distributions, evaluation splits, and detailed scientific limitations.
"""
    DatasetCard(readme).save(directory / "README.md")
    return directory


def publish_docs(api, directory, config):
    from huggingface_hub import CommitOperationAdd
    directory = Path(directory)
    operations = [CommitOperationAdd(path_in_repo=relative, path_or_fileobj=str(directory / relative))
                  for relative in ("README.md", "manifests/shards.jsonl", "transfer_summary.json")]
    api.create_commit(repo_id=config["repo_id"], repo_type="dataset", revision="main", operations=operations,
                      commit_message="Update dataset card and verified-shard manifest")


def audit_remote(api, config, state):
    head = api.repo_info(config["repo_id"], repo_type="dataset", revision="main").sha
    rows = state.rows("uploaded")
    for offset in range(0, len(rows), 100):
        batch = rows[offset:offset + 100]
        observed = api.get_paths_info(config["repo_id"], [r["remote_path"] for r in batch],
                                      repo_type="dataset", revision=head)
        by_path = {f.path: f for f in observed}
        for row in batch:
            file = by_path.get(row["remote_path"])
            lfs = getattr(file, "lfs", None)
            sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            if file is None or (file.size, sha) != (row["size_bytes"], row["sha256"]):
                raise RuntimeError(f"Final remote audit failed: {row['remote_path']}")
    return head
