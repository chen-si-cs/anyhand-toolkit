from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace
import pytest
from anyhand_toolkit import write_shard
from anyhand_toolkit.transfer import Runner, DEFAULTS, exclusive_run, managed_path
from anyhand_toolkit.transfer_worker import validate_shard, index_bundle
from anyhand_toolkit.transfer_isolation import run_worker, WorkerFailure
from anyhand_toolkit.transfer_source import validate_catalogue, DownloadIntegrityError, verify_bundle
from anyhand_toolkit.transfer_hf import upload_one, confirm_remote, resolve_card_config, write_hf_docs


def config(root, pool=2):
    return {**DEFAULTS, "work_dir": str(root), "repo_id": "tester/anyhand", "pool_size": pool,
            "expected_samples": 2, "dataset_license": "dataverse", "min_free_gib": .001,
            "quarantine_gib": .001, "worker_timeout": 30}


def catalogue(bundle):
    payload = bundle.read_bytes()
    return dict(schema_version=1, persistent_id="doi:10.7910/DVN/TEST", version="1.0", is_draft=False,
                title="AnyHand", base_url="https://dataverse.harvard.edu",
                source_license={"name": "CC0", "uri": "https://creativecommons.org/publicdomain/zero/1.0/"},
                bundles=[dict(id=123, filename=bundle.name, directory="train/dpx", size_bytes=len(payload),
                              checksum_type="md5", checksum=hashlib.md5(payload).hexdigest(),
                              url="https://dataverse.harvard.edu/api/v1/access/datafile/123", restricted=False)])


def bundle_fixture(tmp_path, sample, *, count=3, bad=False):
    standard = tmp_path / "standard.tar"
    write_shard(standard, [sample, replace(sample, key="00000001")])
    bundle = tmp_path / "bundle.tar"
    with tarfile.open(bundle, "w") as archive:
        for i in range(count):
            archive.add(standard, arcname=f"train/{i:06d}.tar")
        if bad:
            bad_path = tmp_path / "bad.tar"
            bad_path.write_bytes(b"not a tar")
            archive.add(bad_path, arcname="train/bad.tar")
    return standard, bundle


def local_downloader(bundle):
    def download(record, destination, progress=None):
        shutil.copyfile(bundle, destination)
        verify_bundle(destination, record)
        return destination
    return download


class FakeHF:
    def __init__(self, fail=False, bad_sha=False):
        self.files = {}
        self.sha = "initial"
        self.uploads = []
        self.fail = fail
        self.bad_sha = bad_sha
    def repo_info(self, *args, **kwargs):
        return SimpleNamespace(sha=self.sha, private=False)
    def get_paths_info(self, repo_id, paths, **kwargs):
        result = []
        for path in paths:
            if path in self.files:
                value = self.files[path]
                result.append(SimpleNamespace(path=path, size=len(value), lfs=SimpleNamespace(
                    sha256="0" * 64 if self.bad_sha else hashlib.sha256(value).hexdigest())))
        return result
    def upload_file(self, **kwargs):
        if self.fail:
            raise RuntimeError("simulated upload outage")
        value = Path(kwargs["path_or_fileobj"]).read_bytes()
        self.files[kwargs["path_in_repo"]] = value
        self.uploads.append(kwargs["path_in_repo"])
        self.sha = f"commit-{len(self.uploads)}"
        return SimpleNamespace(oid=self.sha)
    def create_commit(self, **kwargs):
        from huggingface_hub import CommitOperationCopy, CommitOperationDelete
        updated = dict(self.files)
        for operation in kwargs["operations"]:
            if isinstance(operation, CommitOperationCopy):
                updated[operation.path_in_repo] = self.files[operation.src_path_in_repo]
            elif isinstance(operation, CommitOperationDelete):
                del updated[operation.path_in_repo]
        self.files = updated
        self.sha += "-commit"
        return SimpleNamespace(oid=self.sha)


def test_full_validation_missing_count_depth_and_tar_end(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample, count=1)
    assert validate_shard(standard, 2)["samples"] == 2
    with pytest.raises(ValueError, match="Expected 1024"):
        validate_shard(standard, 1024)
    missing = tmp_path / "missing.tar"
    write_shard(missing, [replace(sample, depth_raw=None)])
    with pytest.raises(ValueError, match="incomplete"):
        validate_shard(missing, 1)
    truncated = tmp_path / "truncated.tar"
    with tarfile.open(standard) as archive:
        end = max(m.offset_data + ((m.size + 511) // 512) * 512 for m in archive)
    truncated.write_bytes(standard.read_bytes()[:end])
    with pytest.raises(ValueError, match="end-of-archive"):
        validate_shard(truncated, 2)


def test_corrupt_png_crc_is_rejected(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample, count=1)
    data = bytearray(standard.read_bytes())
    with tarfile.open(standard) as archive:
        member = archive.getmember(sample.key + ".depth.png")
    # Flip an IDAT payload byte without updating its CRC.
    png = bytes(data[member.offset_data:member.offset_data + member.size])
    offset = png.index(b"IDAT") + 5
    data[member.offset_data + offset] ^= 1
    standard.write_bytes(data)
    with pytest.raises(Exception):
        validate_shard(standard, 2)


def test_subprocess_isolation_on_valid_and_bad_input(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample)
    result = run_worker(dict(action="validate", path=str(standard), expected_samples=2), tmp_path / "workers", timeout=30)
    assert result["samples"] == 2
    bad = tmp_path / "broken.tar"
    bad.write_bytes(b"broken")
    with pytest.raises(WorkerFailure):
        run_worker(dict(action="validate", path=str(bad), expected_samples=2), tmp_path / "workers", timeout=30)
    assert not list((tmp_path / "workers").iterdir())


def test_worker_timeout_isolated_and_cleanup(tmp_path):
    with pytest.raises(WorkerFailure, match="timed out"):
        run_worker(dict(action="health"), tmp_path / "workers", timeout=.001)
    assert not list((tmp_path / "workers").iterdir())


def test_pool_cap_resume_upload_and_cleanup(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample, count=3)
    root = tmp_path / "work"
    cfg, cat = config(root, 2), catalogue(bundle)
    hf = FakeHF()
    runner = Runner(cfg, cat, api=hf, downloader=local_downloader(bundle))
    try:
        assert runner.execute(fill_only=True) == 0
        assert runner.state.pool()[0] == 2
        assert len(list((root / "pool").glob("ready-*.tar"))) == 2
        assert hf.uploads == []
    finally:
        runner.close()
    # Same source/config resumes its previous two ready shards.
    resumed = Runner(cfg, cat, api=hf, downloader=local_downloader(bundle))
    try:
        assert resumed.execute() == 0
        assert len(hf.uploads) == 3
        assert len(set(hf.uploads)) == 3
        assert resumed.state.summary()["complete"]
        assert resumed.state.summary()["uploaded_samples"] == 6
        assert not list((root / "pool").glob("*.tar"))
        assert not list((root / "downloads").glob("*.tar"))
        manifest = (root / "hf_docs/manifests/shards.jsonl").read_text().splitlines()
        assert len(manifest) == 3
        assert all(json.loads(row)["samples"] == 2 for row in manifest)
        card = (root / "hf_docs/README.md").read_text()
        assert "cc0-1.0" in card and "Complete transfer" in card
        assert "TEST" in card
    finally:
        resumed.close()


def test_bad_inner_quarantined_good_shards_uploaded(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample, count=1, bad=True)
    root = tmp_path / "work"
    runner = Runner(config(root), catalogue(bundle), api=FakeHF(), downloader=local_downloader(bundle))
    try:
        assert runner.execute() == 2
        result = runner.state.summary()
        assert result["shards"] == {"quarantined": 1, "uploaded": 1}
        assert not result["complete"]
        assert list((root / "reports").glob("failure-*.json"))
        assert list((root / "quarantine").iterdir())
        runner.state.retry_quarantine()
        assert runner.state.next_shard()["name"] == "train/bad.tar"
    finally:
        runner.close()


def test_bad_outer_quarantine_and_report(tmp_path):
    bad = tmp_path / "bundle.tar"
    bad.write_bytes(b"bad archive")
    root = tmp_path / "work"
    runner = Runner(config(root), catalogue(bad), downloader=local_downloader(bad))
    try:
        assert runner.execute(fill_only=True) == 2
        assert runner.state.summary()["bundles"]["quarantined"] == 1
        assert not runner.state.pool()[0]
    finally:
        runner.close()


def test_upload_failure_and_bad_remote_hash_keep_cache(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample, count=1)
    for label, hf in (("network", FakeHF(fail=True)), ("hash", FakeHF(bad_sha=True))):
        root = tmp_path / label
        cfg = config(root)
        cfg["network_retries"] = 1
        runner = Runner(cfg, catalogue(bundle), api=hf, downloader=local_downloader(bundle))
        try:
            runner.execute(fill_only=True)
            with pytest.raises(RuntimeError):
                runner.drain()
            assert runner.state.pool()[0] == 1
            assert len(list((root / "pool").glob("ready-*.tar"))) == 1
            assert not runner.state.rows("uploaded")
        finally:
            runner.close()


def test_existing_matching_remote_skips_duplicate_upload(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample, count=1)
    hf = FakeHF()
    payload = standard.read_bytes()
    hf.files["data/dv-123/000000.tar"] = payload
    row = dict(size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(), remote_path="data/dv-123/000000.tar")
    assert upload_one(hf, config(tmp_path), row, standard) == "initial"
    assert hf.uploads == []
    row["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        upload_one(hf, config(tmp_path), row, standard)


def test_source_checksum_and_secret_urls_rejected(tmp_path):
    path = tmp_path / "bundle.tar"
    path.write_bytes(b"outer")
    cat = catalogue(path)
    verify_bundle(path, cat["bundles"][0])
    path.write_bytes(b"other")
    with pytest.raises(DownloadIntegrityError):
        verify_bundle(path, cat["bundles"][0])
    cat["bundles"][0]["url"] += "?key=secret"
    with pytest.raises(ValueError, match="query strings"):
        validate_catalogue(cat)


def test_target_and_policy_cannot_change_under_existing_state(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample, count=1)
    cfg, cat = config(tmp_path / "work"), catalogue(bundle)
    runner = Runner(cfg, cat)
    runner.close()
    with pytest.raises(ValueError, match="different source/target"):
        Runner({**cfg, "repo_id": "other/target"}, cat)


def test_managed_paths_and_draft_guard(tmp_path):
    with pytest.raises(ValueError):
        managed_path(tmp_path / "work", tmp_path / "outside.tar")
    bad = tmp_path / "bundle.tar"
    bad.write_bytes(b"outer")
    cat = catalogue(bad)
    cat["is_draft"] = True
    cat["version"] = ":draft"
    with pytest.raises(ValueError, match="Draft source"):
        Runner({**config(tmp_path / "work"), "version": ":draft"}, cat)


def test_config_source_changes_are_rejected(tmp_path):
    path = tmp_path / "bundle.tar"
    path.write_bytes(b"outer")
    cat = catalogue(path)
    cfg = config(tmp_path / "work")
    with pytest.raises(ValueError, match="DOI differs"):
        Runner({**cfg, "persistent_id": "doi:10.7910/DVN/OTHER"}, cat)
    with pytest.raises(ValueError, match="version differs"):
        Runner({**cfg, "version": "2.0"}, cat)


def test_license_comes_from_source_or_fails(tmp_path):
    cfg = config(tmp_path)
    assert resolve_card_config(cfg, {"source_license": {"name": "CC0", "uri": "http://creativecommons.org/publicdomain/zero/1.0/"}})["dataset_license"] == "cc0-1.0"
    assert resolve_card_config(cfg, {"source_license": {"uri": "https://creativecommons.org/licenses/by/4.0/"}})["dataset_license"] == "cc-by-4.0"
    with pytest.raises(ValueError, match="license URI"):
        resolve_card_config(cfg, {"source_license": None})


@pytest.mark.parametrize("fill_first", [False, True])
def test_first_bundle_limit_preserves_catalogue_and_unlimited_resume(tmp_path, sample, fill_first):
    standard, bundle = bundle_fixture(tmp_path, sample, count=3)
    cat = catalogue(bundle)
    second = {**cat["bundles"][0], "id": 456, "directory": "test/dpx",
              "url": "https://dataverse.harvard.edu/api/v1/access/datafile/456"}
    # Deliberately unsorted: first is defined by ID, not input order.
    cat["bundles"].insert(0, second)
    downloads = []
    def downloader(record, destination, progress=None):
        downloads.append(record["id"])
        return local_downloader(bundle)(record, destination, progress)
    cfg, hf = config(tmp_path / "work", pool=200), FakeHF()
    runner = Runner(cfg, cat, api=hf, downloader=downloader, max_bundles=1, progress=False)
    try:
        assert runner.execute(fill_only=fill_first) == 0
        assert downloads == [123]
        assert runner.state.next_bundle()["id"] == 456
        assert len(runner.catalogue["bundles"]) == 2
        assert not runner.state.summary()["complete"]
        if fill_first:
            assert runner.state.pool()[0] == 3
            assert hf.uploads == []
            assert runner.execute() == 0
        assert len(hf.uploads) == 3
        assert all(path.startswith("data/train/single/") for path in hf.uploads)
        assert "Complete transfer" not in (runner.root / "hf_docs/README.md").read_text()
        # Repeating the limited command never moves on to the second bundle.
        assert runner.execute() == 0
        assert len(hf.uploads) == 3
    finally:
        runner.close()
    resumed = Runner(cfg, cat, api=hf, downloader=downloader, progress=False)
    try:
        assert resumed.execute() == 0
        assert resumed.state.summary()["complete"]
        assert len(hf.uploads) == len(set(hf.uploads)) == 6
        assert downloads == [123, 456]
    finally:
        resumed.close()


def test_isolated_worker_reports_extraction_samples_and_hash_progress(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample, count=1)
    member = index_bundle(dict(archive=str(bundle), max_shard_bytes=1024 ** 3))["members"][0]
    events = []
    result = run_worker(dict(action="extract", archive=str(bundle), output=str(tmp_path / "candidate.tar"),
                             offset=member["offset"], size_bytes=member["size_bytes"],
                             max_shard_bytes=1024 ** 3, expected_samples=2), tmp_path / "workers",
                        progress=lambda *event: events.append(event))
    assert result["samples"] == 2
    for phase in ("Extract shard", "Validate samples", "Shard SHA-256"):
        values = [event for event in events if event[0] == phase]
        assert values and values[-1][1] == values[-1][2]
    assert not list((tmp_path / "workers").iterdir())


def test_progress_snapshot_write_failure_never_fails_archive_work(tmp_path, monkeypatch):
    from anyhand_toolkit.transfer_progress import WorkerProgress
    reporter = WorkerProgress(tmp_path / "progress.json")
    def locked(*args):
        raise PermissionError("Windows reader temporarily holds the snapshot")
    monkeypatch.setattr("anyhand_toolkit.transfer_progress.os.replace", locked)
    reporter("Validate samples", 1, 2, "sample")
    reporter("Validate samples", 2, 2, "sample")
    assert reporter.values["Validate samples"] == [2, 2, "sample"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux address-space resource limit")
def test_linux_worker_memory_limit_is_applied(tmp_path):
    result = run_worker(dict(action="health"), tmp_path / "workers", memory_mib=512)
    assert 0 < result["address_space_limit_bytes"] <= 512 * 1024 * 1024
    assert result["numpy"] and result["pillow"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux inherited address-space resource limit")
def test_linux_worker_preserves_a_tighter_inherited_soft_limit(tmp_path):
    code = """
import json, resource, sys
from anyhand_toolkit.transfer_isolation import run_worker
resource.setrlimit(resource.RLIMIT_AS, (384 * 1024 ** 2, 512 * 1024 ** 2))
result = run_worker(dict(action='health'), sys.argv[1], memory_mib=1024)
print(json.dumps(result))
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path / "workers")],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["address_space_limit_bytes"] == 384 * 1024 ** 2


@pytest.mark.parametrize("completed_status", ["done", "indexed"])
def test_restart_removes_completed_outer_leftovers_but_keeps_pending_download(tmp_path, sample, completed_status):
    standard, bundle = bundle_fixture(tmp_path, sample, count=1)
    cat = catalogue(bundle)
    cat["bundles"].append({**cat["bundles"][0], "id": 456, "directory": "test/dpx",
                            "url": "https://dataverse.harvard.edu/api/v1/access/datafile/456"})
    runner = Runner(config(tmp_path / "work", pool=200), cat, max_bundles=1,
                    downloader=local_downloader(bundle), progress=False)
    try:
        assert runner.execute(fill_only=True) == 0
        # Emulate interruption just before marking done or just before unlink.
        with runner.state.db:
            runner.state.db.execute("UPDATE bundles SET status=? WHERE id=123", (completed_status,))
        for suffix in ("", ".part", ".part.json"):
            (runner.root / "downloads" / ("dv-123.tar" + suffix)).write_bytes(b"completed leftover")
        unfinished = runner.root / "downloads/dv-456.tar.part"
        unfinished.write_bytes(b"resume these bytes")
        runner.close()
        runner = Runner(config(tmp_path / "work", pool=200), cat, progress=False)
        runner.cleanup_orphans()
        assert not list((runner.root / "downloads").glob("dv-123.tar*"))
        assert unfinished.read_bytes() == b"resume these bytes"
        assert runner.state.next_bundle()["id"] == 456
        assert runner.state.pool()[0] == 1
    finally:
        runner.close()
