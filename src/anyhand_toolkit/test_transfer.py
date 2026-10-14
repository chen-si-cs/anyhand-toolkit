"""Test-set transfer: immediate verified uploads, disposable payloads, separate README updates."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from .transfer import Runner, load_config, exclusive_run, managed_path, remove_managed, log, GIB
from .transfer_layout import LayoutCollisionError
from .transfer_source import atomic_json, discover, validate_catalogue


TEST_FOLDERS = ("single-env", "single-indoor", "interact-env", "interact-indoor")
MANIFEST = "manifests/test_shards.jsonl"
SUMMARY = "transfer_summary_test.json"
START = "<!-- anyhand-test-release:start -->"
END = "<!-- anyhand-test-release:end -->"


class TestRunner(Runner):
    def __init__(self, config, catalogue, **kwargs):
        if config.get("target_split") != "test" or config["pool_size"] != 1:
            raise ValueError("Test transfer requires target_split='test' and pool_size=1")
        root = Path(config["work_dir"])
        if not (root / "state.sqlite3").exists():
            for name in ("downloads", "pool", "quarantine", "hf-xet-cache"):
                directory = root / name
                if directory.exists() and (directory.is_symlink() or any(directory.iterdir())):
                    raise ValueError("New test work directory already contains payloads; choose a dedicated empty work directory")
        super().__init__(config, catalogue, **kwargs)

    def index_next_bundle(self):
        row = self.state.next_bundle(self.max_id)
        if row is None:
            return False
        path = self.ensure_bundle(row["id"])
        if path is None:
            return True
        record = self.state.bundle(row["id"])
        try:
            result = self.worker_call(dict(action="index", archive=str(path), source_filename=record["filename"],
                                           allow_standard_shards=True,
                                           max_shard_bytes=int(self.config["max_shard_gib"] * GIB)))
            self.state.register_index(row["id"], result["members"])
            self.progress.update("Inner shards", 0, len(result["members"]), "shard")
            log(f"Indexed dv-{row['id']}: {len(result['members'])} shard(s), source type {result.get('source_kind', 'bundle')}")
        except LayoutCollisionError:
            raise
        except Exception as exc:
            self.quarantine(path, dict(bundle_id=row["id"], stage="source-index"), exc)
            self.state.quarantine_bundle(row["id"], str(exc))
        return True

    def quarantine(self, path, context, error):
        # Keep the diagnostic and source ID, never the corrupt payload bytes.
        if path and Path(path).exists():
            remove_managed(self.root, path)
        super().quarantine(None, context, error)

    def discard_payloads(self):
        # A failed or interrupted upload must be retried from the pinned source.
        # First checkpoint this requirement, then discard all temporary bytes.
        with self.state.db:
            self.state.db.execute("UPDATE shards SET status='pending',local_path=NULL WHERE status='ready'")
            self.state.db.execute("UPDATE bundles SET status='indexed' WHERE indexed=1 AND status!='quarantined' AND id IN (SELECT bundle_id FROM shards WHERE status='pending')")
        for name in ("downloads", "pool", "quarantine", "hf-xet-cache"):
            directory = self.root / name
            if not directory.exists():
                continue
            if directory.is_symlink():
                raise ValueError("Payload directories must not be symlinks")
            managed_path(self.root, directory)
            for path in sorted(directory.rglob("*"), key=lambda item: len(item.parts), reverse=True):
                if path.is_symlink():
                    raise ValueError("Payload paths must not be symlinks")
                managed_path(self.root, path)
                if path.is_file():
                    remove_managed(self.root, path)
                elif path.is_dir():
                    path.rmdir()
        self._verified_bundles.clear()

    def execute(self, *, fill_only=False):
        if fill_only:
            raise ValueError("Test-set transfer has no fill-only cache mode; use run")
        try:
            self.discard_payloads()
            return super().execute(fill_only=False)
        finally:
            # Includes Ctrl+C, transport failures, and normal completion.
            self.discard_payloads()

    def docs(self, publish=False):
        """Publish only test inventory metadata; never read or write HF README."""
        directory = self.root / "hf_docs"
        (directory / "manifests").mkdir(parents=True, exist_ok=True)
        self.state.export_manifest(directory / MANIFEST)
        summary = self.state.summary()
        summary.update(split="test", expected_samples_per_shard=self.config["expected_samples"],
                       source_persistent_id=self.catalogue["persistent_id"], source_version=self.catalogue["version"],
                       source_license=self.catalogue.get("source_license"),
                       payload_policy="One source archive and one extracted shard temporarily; payloads discarded on completion or handled interruption")
        atomic_json(directory / SUMMARY, summary)
        if publish:
            from huggingface_hub import CommitOperationAdd
            self.api.create_commit(repo_id=self.config["repo_id"], repo_type="dataset", revision="main",
                                   operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(directory / name))
                                               for name in (MANIFEST, SUMMARY)],
                                   commit_message="Update test-set manifest and transfer status")
        return directory

    def prepare_readme(self):
        from huggingface_hub import DatasetCard
        directory = self.docs()
        head = self.api.repo_info(self.config["repo_id"], repo_type="dataset", revision="main").sha
        original = read_remote_readme(self.api, self.config["repo_id"], head)
        (directory / "README-before-test-update.md").write_text(original, encoding="utf-8")
        rows = [json.loads(line) for line in (directory / MANIFEST).read_text(encoding="utf-8").splitlines() if line.strip()]
        result = make_test_readme(original, rows, self.state.summary(), self.catalogue, self.config)
        path = directory / "README-test-update.md"
        DatasetCard(result).save(path)
        atomic_json(directory / "readme-update-plan.json", dict(parent_commit=head,
                    manifest_sha256=hashlib.sha256((directory / MANIFEST).read_bytes()).hexdigest()))
        log(f"Prepared README update locally: {path}. Use publish-readme separately after reviewing it")
        return path

    def publish_readme(self):
        from huggingface_hub import DatasetCard
        directory = self.docs()
        path = directory / "README-test-update.md"
        plan_path = directory / "readme-update-plan.json"
        if not path.exists() or not plan_path.exists():
            raise ValueError("Run prepare-readme first and review the local README-test-update.md")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan["manifest_sha256"] != hashlib.sha256((directory / MANIFEST).read_bytes()).hexdigest():
            raise ValueError("Test inventory changed; rerun prepare-readme")
        if self.api.repo_info(self.config["repo_id"], repo_type="dataset", revision="main").sha != plan["parent_commit"]:
            raise ValueError("HF repository changed; rerun prepare-readme to preserve the latest README")
        DatasetCard.load(path).validate()
        commit = self.api.upload_file(repo_id=self.config["repo_id"], repo_type="dataset", revision="main",
                                     parent_commit=plan["parent_commit"], path_in_repo="README.md",
                                     path_or_fileobj=str(path), commit_message="Document audited AnyHand test-set release")
        if read_remote_readme(self.api, self.config["repo_id"], commit.oid) != path.read_text(encoding="utf-8"):
            raise RuntimeError("README verification failed after publication")
        log(f"Published README separately at {commit.oid}")


def read_remote_readme(api, repo_id, revision):
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    import requests
    url = hf_hub_url(repo_id, "README.md", repo_type="dataset", revision=revision)
    response = requests.get(url, headers=build_hf_headers(token=api.token), timeout=(20, 60))
    if response.status_code != 200:
        raise RuntimeError(f"HF README read returned HTTP {response.status_code}")
    return response.content.decode("utf-8")


def make_test_readme(original, rows, summary, catalogue, config):
    from .transfer_hf import resolve_card_config
    license_id = resolve_card_config(config, catalogue)["dataset_license"]
    counts = {folder: [0, 0] for folder in TEST_FOLDERS}
    for row in rows:
        parts = row["path"].split("/")
        if parts[:2] != ["data", "test"] or parts[2] not in counts:
            raise ValueError("Unexpected destination in test manifest")
        counts[parts[2]][0] += 1
        counts[parts[2]][1] += row["samples"]
    status = "Complete transfer of the pinned test source" if summary["complete"] else "Partial test transfer; consult the test status file"
    table = "\n".join(f"| `data/test/{folder}` | {count:,} | {samples:,} |" for folder, (count, samples) in counts.items())
    block = f"""{START}
## Test set

**{status}.** Uploaded test TARs: **{len(rows):,}**; uploaded test samples: **{sum(r['samples'] for r in rows):,}**.
The test folders sit beside `data/train/`:

| Folder | Uploaded TARs | Samples |
|:--|--:|--:|
{table}

Source labels are mapped as follows: `dpx_envmap` → `single-env`, `dpx_indoor` → `single-indoor`,
`graspxl_envmap` → `interact-env`, and `graspxl_indoor` → `interact-indoor`.
TAR member filenames and source identifiers are preserved.

The inventory is [`{MANIFEST}`]({MANIFEST}); transfer status is [`{SUMMARY}`]({SUMMARY}).
Each uploaded test TAR was checked for exactly **{config['expected_samples']}** readable RGB/depth/label samples,
with image decoding, annotation checks, TAR termination checks, and remote size/SHA-256 confirmation.
Quarantined items are excluded and reported in the status file.

The test source is [Harvard Dataverse]({catalogue['base_url']}/dataset.xhtml?persistentId={catalogue['persistent_id']}),
persistent ID `{catalogue['persistent_id']}`, pinned version `{catalogue['version']}`; source license: `{license_id}`.
Follow the paper's evaluation protocols and keep evaluation data separate from training.
Download exact test paths from the test manifest using the same authenticated HF client as for the training set.

{END}
"""
    if START in original or END in original:
        if original.count(START) != 1 or original.count(END) != 1:
            raise ValueError("README test-section markers are incomplete or duplicated")
        first, last = original.index(START), original.index(END) + len(END)
        if first >= last:
            raise ValueError("README test-section markers are out of order")
        result = original[:first] + block.rstrip() + original[last:]
    else:
        if "\n## Overview" in original:
            result = original.replace("\n## Overview", "\n" + block + "\n## Overview", 1)
        else:
            result = original.rstrip() + "\n\n" + block
    # Qualify existing train-only totals rather than presenting them as global totals.
    result = result.replace("released RGB-D samples", "training RGB-D samples", 1)
    result = result.replace("The completed transfer contains", "The completed training transfer contains", 1)
    result = result.replace("## Published inventory", "## Training inventory", 1)
    return result


def cli_main(argv=None):
    parser = argparse.ArgumentParser(prog="anyhand-test-transfer", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("discover", "run", "status", "retry-quarantine", "prepare-readme", "publish-readme"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True)
        if name == "run":
            command.add_argument("--max-bundles", type=int)
            command.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    runner = None
    try:
        config = load_config(args.config)
        if config.get("target_split") != "test" or config["pool_size"] != 1:
            raise ValueError("Use the test profile with target_split='test' and pool_size=1")
        root = Path(config["work_dir"])
        root.mkdir(parents=True, exist_ok=True)
        with exclusive_run(root):
            path = root / "catalogue.json"
            if args.action == "discover":
                if (root / "state.sqlite3").exists():
                    raise ValueError("State already exists; keep the pinned catalogue and resume run")
                catalogue = validate_catalogue(discover(config["dataverse_url"], config["persistent_id"], config["version"]))
                if catalogue.get("is_draft") and not config["allow_draft_source"]:
                    raise ValueError("Draft source needs allow_draft_source=true")
                atomic_json(path, catalogue)
                log(f"Pinned test source: {len(catalogue['bundles'])} TAR files; {sum(r['size_bytes'] for r in catalogue['bundles']) / GIB:.2f} GiB; {catalogue['persistent_id']}")
                for record in catalogue["bundles"][:12]:
                    log(f"SOURCE {record.get('directory', '')}/{record['filename']}")
                return 0
            if not path.exists():
                raise FileNotFoundError("Run test discover first to pin the test source catalogue")
            catalogue = json.loads(path.read_text(encoding="utf-8"))
            api = None
            if args.action in {"run", "prepare-readme", "publish-readme"}:
                # Disable Xet bulk caching for this short-lived upload process.
                os.environ["HF_HUB_DISABLE_XET"] = "1"
                os.environ["HF_XET_CACHE"] = str(root / "hf-xet-cache")
                os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
                os.environ["HF_XET_SHARD_CACHE_SIZE_LIMIT"] = "0"
                from huggingface_hub import HfApi, get_token
                from huggingface_hub.utils import enable_progress_bars, disable_progress_bars
                (disable_progress_bars if getattr(args, "no_progress", False) else enable_progress_bars)()
                token = get_token()
                if not token:
                    raise ValueError("Authenticate with hf auth login or set HF_TOKEN locally")
                api = HfApi(token=token)
            runner = TestRunner(config, catalogue, api=api, max_bundles=getattr(args, "max_bundles", None),
                                progress=not getattr(args, "no_progress", False))
            if args.action == "status":
                print(json.dumps(runner.state.summary(), indent=2))
                return 0
            if args.action == "retry-quarantine":
                runner.state.retry_quarantine()
                log("Failed items requeued; uploaded checkpoints retained")
                return 0
            if args.action == "prepare-readme":
                print(runner.prepare_readme())
                return 0
            if args.action == "publish-readme":
                runner.publish_readme()
                return 0
            return runner.execute()
    except KeyboardInterrupt:
        log("Interrupted; temporary payloads removed. Run the same command to resume from checkpoints")
        return 130
    except Exception as exc:
        log(f"STOPPED: {type(exc).__name__}: {exc}")
        return 1
    finally:
        if runner:
            runner.close()


if __name__ == "__main__":
    raise SystemExit(cli_main())
