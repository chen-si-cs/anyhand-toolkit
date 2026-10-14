"""Resumable Dataverse -> bounded validated cache -> HF migration."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import uuid
from .transfer_isolation import run_worker, WorkerFailure
from .transfer_source import (atomic_json, discover, validate_catalogue, download_bundle,
                              DownloadIntegrityError)
from .transfer_state import State
from .transfer_progress import StageBars, tqdm
from .transfer_layout import LayoutCollisionError


DEFAULTS = dict(dataverse_url="https://dataverse.harvard.edu", version=":latest-published",
                pool_size=200, max_pool_gib=150, expected_samples=1024, require_mask=False,
                max_shard_gib=4, worker_timeout=300, worker_memory_mib=2048,
                quarantine_gib=10, min_free_gib=10, network_retries=3,
                allow_draft_source=False, dataset_license="dataverse", paper_citation="")
GIB = 1024 ** 3


def log(message):
    tqdm.write(time.strftime("[%Y-%m-%d %H:%M:%S] ") + message)


def load_config(path):
    path = Path(path).resolve()
    config = {**DEFAULTS, **json.loads(path.read_text(encoding="utf-8"))}
    for name in ("pool_size", "expected_samples", "worker_timeout", "worker_memory_mib", "network_retries"):
        if not isinstance(config[name], int) or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("max_pool_gib", "max_shard_gib", "quarantine_gib", "min_free_gib"):
        if not isinstance(config[name], (int, float)) or config[name] <= 0:
            raise ValueError(f"{name} must be positive")
    if config["max_pool_gib"] < config["max_shard_gib"]:
        raise ValueError("max_pool_gib must be at least max_shard_gib")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", config.get("repo_id", "")) or config["repo_id"].startswith("YOUR_"):
        raise ValueError("Set repo_id to your actual HF dataset ID, e.g. username/AnyHand")
    root = Path(config["work_dir"]).expanduser()
    if not root.is_absolute():
        root = path.parent / root
    config["work_dir"] = str(root.resolve())
    return config


def managed_path(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("Refusing a filesystem operation outside the transfer directory")
    return path


def remove_managed(root, path):
    managed_path(root, path).unlink(missing_ok=True)


@contextmanager
def exclusive_run(root):
    path = Path(root) / "run.lock"
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"1")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another transfer process is using this directory") from exc
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


class Runner:
    def __init__(self, config, catalogue, *, api=None, worker=run_worker, downloader=download_bundle,
                 max_bundles=None, progress=True):
        self.config = config
        self.catalogue = validate_catalogue(catalogue)
        if max_bundles is not None and (not isinstance(max_bundles, int) or max_bundles < 1):
            raise ValueError("max_bundles must be a positive integer")
        self.selected_ids = sorted(row["id"] for row in catalogue["bundles"])
        if max_bundles is not None:
            self.selected_ids = self.selected_ids[:max_bundles]
        self.max_id = self.selected_ids[-1] if max_bundles is not None else None
        self.progress = StageBars(enabled=progress)
        if config.get("persistent_id", catalogue["persistent_id"]) != catalogue["persistent_id"]:
            raise ValueError("Configuration DOI differs from the pinned catalogue; use a new work directory")
        if config["dataverse_url"].rstrip("/") != catalogue["base_url"].rstrip("/"):
            raise ValueError("Configuration source server differs from the pinned catalogue")
        requested_version = config["version"]
        if requested_version != ":latest-published" and requested_version != catalogue["version"]:
            raise ValueError("Configuration version differs from the pinned catalogue")
        if requested_version == ":latest-published" and catalogue.get("is_draft"):
            raise ValueError("Draft catalogue cannot be reused as a published version")
        if catalogue.get("is_draft") and not config["allow_draft_source"]:
            raise ValueError("Draft source: set allow_draft_source=true only when intentionally releasing it")
        self.root = Path(config["work_dir"]).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("downloads", "pool", "quarantine", "reports", "workers", "hf_docs"):
            directory = self.root / name
            if directory.is_symlink():
                raise ValueError("Managed directories must not be symlinks")
            directory.mkdir(exist_ok=True)
        self.state = State(self.root / "state.sqlite3", catalogue, config)
        self.api, self.worker, self.downloader = api, worker, downloader
        self._verified_bundles = {}

    def close(self):
        self.progress.close()
        self.state.close()

    def free_space(self, additional=0):
        if shutil.disk_usage(self.root).free < additional + self.config["min_free_gib"] * GIB:
            raise RuntimeError("Insufficient disk space; cache retained. Free space or reduce pool_size/max_pool_gib")

    def worker_call(self, request):
        phases = {"index": ["Index bundle"], "extract": ["Extract shard", "Validate samples", "Shard SHA-256"],
                  "validate": ["Validate samples", "Shard SHA-256"]}
        self.progress.begin(phases.get(request["action"], []))
        options = {"progress": self.progress.worker_event} if self.worker is run_worker else {}
        return self.worker(request, self.root / "workers", timeout=self.config["worker_timeout"],
                           memory_mib=self.config["worker_memory_mib"], **options)

    def quarantine(self, path, context, error):
        identifier = uuid.uuid4().hex
        detail = dict(context=context, error_type=type(error).__name__, error=str(error)[:1000], retained_bytes=False)
        if path and Path(path).exists():
            path = managed_path(self.root, path)
            used = sum(p.stat().st_size for p in (self.root / "quarantine").iterdir() if p.is_file())
            if used + path.stat().st_size <= self.config["quarantine_gib"] * GIB:
                destination = managed_path(self.root, self.root / "quarantine" / f"{identifier}-{path.name}")
                shutil.move(str(path), str(destination))
                detail.update(retained_bytes=True, quarantine_file=destination.name)
            else:
                remove_managed(self.root, path)
                detail["note"] = "Quarantine byte budget reached; corrupt bytes discarded, source IDs/report retained"
        atomic_json(self.root / "reports" / f"failure-{identifier}.json", detail)
        self.state.event("quarantine", detail)
        log(f"QUARANTINE {context}: {error}")

    def ensure_bundle(self, identifier):
        record = self.state.bundle(identifier)
        path = self.root / "downloads" / f"dv-{identifier}.tar"
        partial = path.with_name(path.name + ".part")
        if path.exists():
            stat = path.stat()
            if self._verified_bundles.get(identifier) == (stat.st_size, stat.st_mtime_ns):
                return path
        additional = max(0, record["size_bytes"] - (partial.stat().st_size if partial.exists() else 0))
        if not path.exists():
            self.free_space(additional)
        for attempt in range(self.config["network_retries"]):
            try:
                log(f"SOURCE dv-{identifier}: {record['filename']}")
                options = {"verify_progress": lambda done, total:
                           self.progress.update("Source checksum", done, total)} if self.downloader is download_bundle else {}
                downloaded = self.downloader(record, path, progress=lambda done, total:
                                              self.progress.update("Download bundle", done, total), **options)
                stat = Path(downloaded).stat()
                self._verified_bundles[identifier] = (stat.st_size, stat.st_mtime_ns)
                return downloaded
            except DownloadIntegrityError as exc:
                bad = path if path.exists() else partial
                self.quarantine(bad, dict(bundle_id=identifier, stage="source-checksum"), exc)
                remove_managed(self.root, path.with_name(path.name + ".part.json"))
                if attempt + 1 == self.config["network_retries"]:
                    self.state.quarantine_bundle(identifier, str(exc))
                    return None
            except Exception as exc:
                if attempt + 1 == self.config["network_retries"]:
                    # Authentication/transport failures are not corrupt data.
                    # Stop safely and keep partials for the same command to resume.
                    detail = str(exc) if type(exc) is RuntimeError else type(exc).__name__
                    raise RuntimeError(f"Source transport failed for dv-{identifier}; resume later. {detail}") from exc
                log(f"Source retry {attempt + 1}: {type(exc).__name__}")
                time.sleep(min(2 ** attempt, 30))

    def index_next_bundle(self):
        row = self.state.next_bundle(self.max_id)
        if row is None:
            return False
        path = self.ensure_bundle(row["id"])
        if path is None:
            return True
        try:
            result = self.worker_call(dict(action="index", archive=str(path),
                                           max_shard_bytes=int(self.config["max_shard_gib"] * GIB)))
            self.state.register_index(row["id"], result["members"])
            self.progress.update("Inner shards", 0, len(result["members"]), "shard")
            log(f"Indexed dv-{row['id']}: {len(result['members'])} inner shards")
        except LayoutCollisionError:
            raise  # A naming conflict is not a corrupt source archive.
        except Exception as exc:
            self.quarantine(path, dict(bundle_id=row["id"], stage="outer-index"), exc)
            self.state.quarantine_bundle(row["id"], str(exc))
        return True

    def extract_next(self, row):
        count, size = self.state.pool()
        if count >= self.config["pool_size"]:
            raise RuntimeError("Pool cap reached; drain it before extracting another shard")
        path = self.ensure_bundle(row["bundle_id"])
        if path is None:
            return
        self.free_space(row["size_bytes"])
        identifier = hashlib.sha256(f"{row['bundle_id']}:{row['name']}".encode()).hexdigest()[:24]
        candidate = self.root / "pool" / f"candidate-{identifier}.part"
        remove_managed(self.root, candidate)
        output = self.root / "pool" / f"ready-{identifier}.tar"
        try:
            result = self.worker_call(dict(action="extract", archive=str(path), output=str(candidate),
                                           offset=row["offset"], size_bytes=row["size_bytes"],
                                           max_shard_bytes=int(self.config["max_shard_gib"] * GIB),
                                           expected_samples=self.config["expected_samples"], require_mask=self.config["require_mask"]))
            if result["size_bytes"] != row["size_bytes"] or result["samples"] != self.config["expected_samples"]:
                raise WorkerFailure("Worker result does not match indexed size/required sample count")
            if output.exists():
                raise ValueError("Unexpected existing cache file; refusing to overwrite")
            os.replace(candidate, output)
            self.state.update_shard(row, status="ready", local_path=str(output.relative_to(self.root)),
                                    sha256=result["sha256"], samples=result["samples"], error=None)
            self.state.event("validated", dict(bundle_id=row["bundle_id"], member=row["name"], **result))
            count, size = self.state.pool()
            log(f"READY {row['remote_path']}: {result['samples']} triplets; pool {count}/{self.config['pool_size']} ({size / GIB:.2f} GiB)")
        except Exception as exc:
            self.quarantine(candidate, dict(bundle_id=row["bundle_id"], member=row["name"], stage="inner-validation"), exc)
            self.state.update_shard(row, status="quarantined", error=str(exc))
        if self.state.finish_bundle(row["bundle_id"]):
            remove_managed(self.root, path)
        members = self.state.db.execute("SELECT COUNT(*), SUM(status!='pending') FROM shards WHERE bundle_id=?",
                                        (row["bundle_id"],)).fetchone()
        self.progress.update("Inner shards", members[1], members[0], "shard")

    def bundle_progress(self):
        done = self.state.db.execute("SELECT COUNT(*) FROM bundles WHERE status IN ('done','quarantined') AND (? IS NULL OR id<=?)",
                                     (self.max_id, self.max_id)).fetchone()[0]
        self.progress.update("Bundles processed", done, len(self.selected_ids), "bundle")

    def cleanup_orphans(self):
        # A crash can occur after the final shard's state commit but before
        # marking/deleting its outer bundle. Reconcile that boundary before
        # downloading the next bundle, preserving all unfinished downloads.
        indexed = self.state.db.execute("SELECT id FROM bundles WHERE indexed=1").fetchall()
        for bundle in indexed:
            if self.state.finish_bundle(bundle["id"]):
                source = self.root / "downloads" / f"dv-{bundle['id']}.tar"
                for suffix in ("", ".part", ".part.json"):
                    path = source.with_name(source.name + suffix)
                    remove_managed(self.root, path)
        known = {str(managed_path(self.root, self.root / row["local_path"]))
                 for status in ("ready", "uploaded") for row in self.state.rows(status) if row["local_path"]}
        for pattern in ("candidate-*.part", "ready-*.tar"):
            for path in (self.root / "pool").glob(pattern):
                if str(path.resolve()) not in known:
                    remove_managed(self.root, path)
        # Crash after remote confirmation/state commit but before local unlink.
        if self.api:
            from .transfer_hf import confirm_remote
            for row in self.state.rows("uploaded"):
                if not row["local_path"]:
                    continue
                path = managed_path(self.root, self.root / row["local_path"])
                if path.exists():
                    confirm_remote(self.api, self.config["repo_id"], row["remote_path"],
                                   row["size_bytes"], row["sha256"], row["commit_oid"])
                    remove_managed(self.root, path)

    def docs(self, publish=False):
        from .transfer_hf import resolve_card_config, write_hf_docs, publish_docs
        config = resolve_card_config(self.config, self.catalogue)
        directory = write_hf_docs(self.root / "hf_docs", config, self.catalogue, self.state)
        if publish:
            publish_docs(self.api, directory, config)
        return directory

    def drain(self):
        from .transfer_hf import upload_one
        rows = [row for row in self.state.rows("ready") if self.max_id is None or row["bundle_id"] <= self.max_id]
        self.progress.update("HF uploads confirmed", 0, len(rows), "shard")
        for number, row in enumerate(rows, 1):
            path = managed_path(self.root, self.root / row["local_path"])
            log(f"UPLOAD {row['remote_path']} ({row['size_bytes'] / GIB:.2f} GiB)")
            # Failures stop the transfer and leave ready cache entries intact.
            oid = upload_one(self.api, self.config, row, path, log=log)
            self.state.update_shard(row, status="uploaded", commit_oid=oid)
            self.state.event("uploaded", dict(path=row["remote_path"], sha256=row["sha256"], commit_oid=oid))
            remove_managed(self.root, path)
            log(f"CONFIRMED {row['remote_path']}; released local cache bytes")
            self.progress.update("HF uploads confirmed", number, len(rows), "shard")
        self.docs(publish=True)

    def require_source_layout(self):
        changes = self.state.layout_plan()
        if any(row["status"] == "uploaded" for row in changes):
            raise RuntimeError("Uploaded shards use the old HF layout. Run 'repair-layout' or 'reset-smoke --delete-hf-files' with the same --config, then resume")
        self.state.apply_layout_changes(changes)

    def repair_paths(self, dry_run=False):
        changes = self.state.layout_plan()
        path = self.root / "reports/layout-plan.json"
        atomic_json(path, changes)
        for row in changes[:20]:
            log(f"LAYOUT {row['old_path']} -> {row['new_path']} ({row['status']})")
        log(f"Layout plan: {len(changes)} path changes; {path}")
        if dry_run:
            return 0
        from .transfer_hf import repair_layout, audit_remote
        repair_layout(self.api, self.config, self.state, log=log,
                      progress=lambda done, total: self.progress.update("HF paths repaired", done, total, "shard"))
        head = audit_remote(self.api, self.config, self.state)
        self.state.mark_remote_audit(head)
        self.docs(publish=True)
        log("HF layout repaired, checkpoint paths updated, and dataset documentation published")
        return 0

    def reset_smoke(self, *, delete_hf_files=False, dry_run=False):
        selected = set(self.selected_ids)
        rows = [row for row in self.state.layout_plan(include_unchanged=True) if row["bundle_id"] in selected]
        atomic_json(self.root / "reports/reset-smoke-plan.json",
                    dict(bundle_ids=self.selected_ids, delete_hf_files=delete_hf_files, shards=rows))
        log(f"Reset scope: bundle IDs {self.selected_ids}; {len(rows)} indexed shards; HF deletion={delete_hf_files}")
        if dry_run:
            return 0
        if delete_hf_files:
            from .transfer_hf import delete_smoke_files
            delete_smoke_files(self.api, self.config, rows, log=log,
                              progress=lambda done, total: self.progress.update("HF smoke paths cleared", done, total, "path"))
        self.state.reset_bundles(self.selected_ids)
        for row in rows:
            if row["local_path"]:
                remove_managed(self.root, self.root / row["local_path"])
        for identifier in self.selected_ids:
            source = self.root / "downloads" / f"dv-{identifier}.tar"
            for suffix in ("", ".part", ".part.json"):
                remove_managed(self.root, source.with_name(source.name + suffix))
            self._verified_bundles.pop(identifier, None)
        self.cleanup_orphans()
        self.state.event("reset-smoke", dict(bundle_ids=self.selected_ids, delete_hf_files=delete_hf_files))
        self.docs(publish=delete_hf_files)
        log("Smoke checkpoints reset. Rerun 'run --max-bundles 1' to test the first bundle again")
        return 0

    def execute(self, *, fill_only=False):
        self.require_source_layout()
        self.bundle_progress()
        if self.max_id is not None:
            first = self.state.bundle(self.selected_ids[0])
            log(f"Limited run: first {len(self.selected_ids)} bundle(s), starting with dv-{first['id']}: {first['filename']}")
        self.worker_call(dict(action="health"))
        self.cleanup_orphans()
        if not fill_only:
            info = self.api.repo_info(self.config["repo_id"], repo_type="dataset")
            if info.private:
                raise ValueError("Target must be the public dataset requested for this release")
            # Publish the real license/card before any data is uploaded.
            self.docs(publish=True)
        while True:
            self.bundle_progress()
            count, size = self.state.pool()
            row = self.state.next_shard(self.max_id)
            byte_cap = size >= self.config["max_pool_gib"] * GIB or (
                row is not None and count > 0 and size + row["size_bytes"] > self.config["max_pool_gib"] * GIB)
            if count >= self.config["pool_size"] or byte_cap:
                if fill_only:
                    log("Local validated pool is full; run 'run' to upload/refill it")
                    return 0
                self.drain()
                if self.state.pool() == (count, size):
                    raise RuntimeError("Cache is full of shards outside this limited run; run without --max-bundles to drain it")
                continue
            if row is not None:
                self.extract_next(row)
            elif not self.index_next_bundle():
                if not fill_only:
                    self.drain()
                    from .transfer_hf import audit_remote
                    head = audit_remote(self.api, self.config, self.state)
                    self.state.mark_remote_audit(head)
                    self.docs(publish=True)
                    log(f"Final remote SHA-256 audit passed at HF commit {head}")
                summary = self.state.summary()
                summary["selected_bundle_ids"] = self.selected_ids
                atomic_json(self.root / "reports" / "summary.json", summary)
                log(json.dumps(summary))
                return 2 if summary["shards"].get("quarantined") or summary["bundles"].get("quarantined") else 0


def cli_main(argv=None):
    parser = argparse.ArgumentParser(prog="anyhand-transfer", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("discover", "fill", "run", "status", "prepare-card", "publish-card", "retry-quarantine", "repair-layout", "reset-smoke"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True)
        if name == "repair-layout":
            command.add_argument("--dry-run", action="store_true", help="Write the local path-change plan without modifying HF")
        if name == "reset-smoke":
            command.add_argument("--max-bundles", type=int, default=1, help="Reset the first N pinned bundles (default: 1)")
            command.add_argument("--delete-hf-files", action="store_true", help="Also delete checksum-matching smoke shard paths from HF")
            command.add_argument("--dry-run", action="store_true", help="Write the reset plan without deleting files or resetting checkpoints")
        if name in {"fill", "run"}:
            command.add_argument("--max-bundles", type=int,
                                 help="Process only the first N bundles by Dataverse file ID; preserve the full catalogue")
            command.add_argument("--no-progress", action="store_true", help="Disable terminal progress bars")
    check = sub.add_parser("check-shard")
    check.add_argument("path")
    check.add_argument("--expected-samples", type=int, default=1024)
    check.add_argument("--timeout", type=int, default=300)
    check.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    runner = None
    try:
        if args.action == "check-shard":
            import tempfile
            bars = StageBars(enabled=not args.no_progress)
            try:
                with tempfile.TemporaryDirectory(prefix="anyhand-check-") as scratch:
                    result = run_worker(dict(action="validate", path=str(Path(args.path).resolve()),
                                             expected_samples=args.expected_samples), scratch, timeout=args.timeout,
                                        progress=bars.worker_event)
            finally:
                bars.close()
            print(json.dumps(result, indent=2))
            return 0
        config = load_config(args.config)
        if config.get("target_split") == "test":
            raise ValueError("Use scripts/windows/migrate-test.ps1 or python -m anyhand_toolkit.test_transfer for the test profile")
        root = Path(config["work_dir"])
        root.mkdir(parents=True, exist_ok=True)
        with exclusive_run(root):
            catalogue_path = root / "catalogue.json"
            if args.action == "discover":
                if (root / "state.sqlite3").exists():
                    raise ValueError("State already exists; keep its pinned catalogue or use a new work directory")
                catalogue = validate_catalogue(discover(config["dataverse_url"], config["persistent_id"], config["version"]))
                atomic_json(catalogue_path, catalogue)
                log(f"Pinned {len(catalogue['bundles'])} bundles, {sum(r['size_bytes'] for r in catalogue['bundles']) / GIB:.2f} GiB; version {catalogue['version']}")
                return 0
            if not catalogue_path.exists():
                raise FileNotFoundError("Run 'discover' first to pin the source bundle catalogue")
            catalogue = json.loads(catalogue_path.read_text(encoding="utf-8"))
            api = None
            needs_api = args.action in {"run", "publish-card", "repair-layout"} or (
                args.action == "reset-smoke" and args.delete_hf_files)
            if needs_api and not getattr(args, "dry_run", False):
                os.environ.setdefault("HF_XET_CACHE", str(root / "hf-xet-cache"))
                os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
                os.environ.setdefault("HF_XET_SHARD_CACHE_SIZE_LIMIT", str(4 * GIB))
                from huggingface_hub import HfApi, get_token
                from huggingface_hub.utils import enable_progress_bars, disable_progress_bars
                if getattr(args, "no_progress", False):
                    disable_progress_bars()
                else:
                    enable_progress_bars()
                token = get_token()
                if not token:
                    raise ValueError("Authenticate with 'hf auth login' or set HF_TOKEN locally")
                api = HfApi(token=token)
            runner = Runner(config, catalogue, api=api, max_bundles=getattr(args, "max_bundles", None),
                            progress=not getattr(args, "no_progress", False))
            if args.action == "repair-layout":
                return runner.repair_paths(dry_run=args.dry_run)
            if args.action == "reset-smoke":
                return runner.reset_smoke(delete_hf_files=args.delete_hf_files, dry_run=args.dry_run)
            if args.action == "status":
                print(json.dumps(runner.state.summary(), indent=2))
                return 0
            if args.action == "retry-quarantine":
                runner.state.retry_quarantine()
                log("Quarantined items requeued; validated/uploaded records retained")
                return 0
            if args.action in {"prepare-card", "publish-card"}:
                if args.action == "publish-card":
                    runner.require_source_layout()
                if api and api.repo_info(config["repo_id"], repo_type="dataset").private:
                    raise ValueError("HF target must be public")
                print(runner.docs(publish=args.action == "publish-card"))
                return 0
            return runner.execute(fill_only=args.action == "fill")
    except KeyboardInterrupt:
        log("Interrupted; completed state and partial downloads retained. Run the same command to resume.")
        return 130
    except Exception as exc:
        log(f"STOPPED: {type(exc).__name__}: {exc}")
        return 1
    finally:
        if runner:
            runner.close()


if __name__ == "__main__":
    raise SystemExit(cli_main())
