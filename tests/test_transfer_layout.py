"""Public split/category naming and resumable HF server-side renames."""

import hashlib
import json
import pytest
from test_transfer import config, catalogue, bundle_fixture, local_downloader, FakeHF
from anyhand_toolkit.transfer import Runner
from anyhand_toolkit.transfer_layout import shard_remote_path
from anyhand_toolkit.transfer_hf import repair_layout


@pytest.mark.parametrize("directory,expected", [
    ("train/dpx", "data/train/single/000000.tar"),
    ("train/graspxl_env", "data/train/interact-env/000000.tar"),
    ("train/graspxl_indoor", "data/train/interact-indoor/000000.tar"),
    ("test/gxl-indoor", "data/test/interact-indoor/000000.tar"),
    ("train/gxl-ourdoor", "data/train/interact-outdoor/000000.tar"),
    ("eval/gxl-outdoor", "data/eval/interact-outdoor/000000.tar"),
])
def test_preserve_split_and_requested_category_aliases(directory, expected):
    assert shard_remote_path(dict(directory=directory, filename="000000_000009.tar"), "000000.tar") == expected
    assert shard_remote_path(dict(directory=directory, filename="000000_000009.tar"),
                             "some/inner/prefix/000000.tar") == expected


def test_source_filename_and_member_paths_are_supported_without_directory_label():
    assert shard_remote_path(dict(filename="train/dpx/000000_000009.tar"), "000000.tar") == "data/train/single/000000.tar"
    assert shard_remote_path(dict(filename="bundle.tar"), "train/gxl-indoor/000000.tar") == "data/train/interact-indoor/000000.tar"
    with pytest.raises(ValueError):
        shard_remote_path(dict(directory="../train/dpx", filename="bundle.tar"), "000000.tar")


def legacy_fixture(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample, count=2)
    cfg, cat, hf = config(tmp_path / "work", pool=200), catalogue(bundle), FakeHF()
    runner = Runner(cfg, cat, api=hf, downloader=local_downloader(bundle), progress=False)
    assert runner.execute(fill_only=True) == 0
    for row in runner.state.rows("ready"):
        old = f"data/dv-123/{row['name']}"
        payload = (runner.root / row["local_path"]).read_bytes()
        hf.files[old] = payload
        with runner.state.db:
            runner.state.db.execute("UPDATE shards SET status='uploaded',remote_path=?,commit_oid=? WHERE bundle_id=? AND name=?",
                                    (old, "initial", row["bundle_id"], row["name"]))
    return runner, hf


def test_existing_uploaded_layout_requires_explicit_repair(tmp_path, sample):
    runner, hf = legacy_fixture(tmp_path, sample)
    try:
        before = dict(hf.files)
        with pytest.raises(RuntimeError, match="repair-layout"):
            runner.execute()
        assert hf.files == before
        assert runner.repair_paths(dry_run=True) == 0
        assert hf.files == before
        plan = json.loads((runner.root / "reports/layout-plan.json").read_text())
        assert plan[0]["new_path"] == "data/train/single/000000.tar"
        assert runner.state.rows("uploaded")[0]["remote_path"].startswith("data/dv-")
    finally:
        runner.close()


def test_repair_moves_server_files_updates_checkpoint_and_manifest_without_upload(tmp_path, sample):
    runner, hf = legacy_fixture(tmp_path, sample)
    try:
        expected_hashes = sorted(hashlib.sha256(value).hexdigest() for value in hf.files.values())
        assert runner.repair_paths() == 0
        assert set(hf.files) == {"data/train/single/000000.tar", "data/train/single/000001.tar"}
        assert sorted(hashlib.sha256(value).hexdigest() for value in hf.files.values()) == expected_hashes
        assert not hf.uploads
        assert runner.state.summary()["complete"]
        manifest = [json.loads(line) for line in (runner.root / "hf_docs/manifests/shards.jsonl").read_text().splitlines()]
        assert all(row["split"] == "train" and row["dataverse_directory"] == "train/dpx" for row in manifest)
        assert runner.execute() == 0
        assert runner.repair_paths() == 0
        assert not hf.uploads
    finally:
        runner.close()


def test_repair_refuses_remote_destination_collision_without_deleting_source(tmp_path, sample):
    runner, hf = legacy_fixture(tmp_path, sample)
    try:
        hf.files["data/train/single/000000.tar"] = b"different dataset content"
        before = dict(hf.files)
        with pytest.raises(ValueError, match="collision"):
            repair_layout(hf, runner.config, runner.state)
        assert hf.files == before
        assert runner.state.rows("uploaded")[0]["remote_path"].startswith("data/dv-")
    finally:
        runner.close()


def test_resume_when_remote_commit_succeeded_but_checkpoint_was_not_updated(tmp_path, sample):
    runner, hf = legacy_fixture(tmp_path, sample)
    try:
        for row in runner.state.layout_plan():
            hf.files[row["new_path"]] = hf.files.pop(row["old_path"])
        assert runner.repair_paths() == 0
        assert all(row["remote_path"].startswith("data/train/single/") for row in runner.state.rows("uploaded"))
        assert not hf.uploads
    finally:
        runner.close()


def test_index_refuses_colliding_shard_numbers_across_same_category_bundles(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample, count=1)
    cat = catalogue(bundle)
    cat["bundles"].append({**cat["bundles"][0], "id": 456,
                            "url": "https://dataverse.harvard.edu/api/v1/access/datafile/456"})
    runner = Runner(config(tmp_path / "work"), cat, downloader=local_downloader(bundle), progress=False)
    try:
        members = [dict(name="000000.tar", size_bytes=standard.stat().st_size, offset=512)]
        runner.state.register_index(123, members)
        with pytest.raises(ValueError, match="same HF path"):
            runner.state.register_index(456, members)
        assert runner.state.next_bundle()["id"] == 456
        with pytest.raises(ValueError, match="same HF path"):
            runner.index_next_bundle()
        assert not runner.state.summary()["bundles"].get("quarantined")
    finally:
        runner.close()


def test_reset_smoke_deletes_only_selected_verified_files_and_resmokes_new_layout(tmp_path, sample):
    runner, hf = legacy_fixture(tmp_path, sample)
    try:
        first = runner.state.layout_plan()[0]
        # Include a previously renamed copy and an unrelated dataset file.
        hf.files[first["new_path"]] = hf.files[first["old_path"]]
        other_path = "data/test/interact-indoor/999999.tar"
        hf.files[other_path] = b"other bundle content"
        before = dict(hf.files)
        assert runner.reset_smoke(delete_hf_files=True, dry_run=True) == 0
        assert hf.files == before
        assert len(runner.state.rows("uploaded")) == 2
        assert runner.reset_smoke(delete_hf_files=True) == 0
        assert hf.files == {other_path: b"other bundle content"}
        assert runner.state.next_bundle()["id"] == 123
        assert not runner.state.rows("uploaded")
        assert not list((runner.root / "pool").glob("*.tar"))
        assert runner.execute() == 0
        assert hf.uploads == ["data/train/single/000000.tar", "data/train/single/000001.tar"]
        assert hf.files[other_path] == b"other bundle content"
    finally:
        runner.close()


def test_reset_refuses_different_remote_bytes_and_preserves_checkpoint(tmp_path, sample):
    runner, hf = legacy_fixture(tmp_path, sample)
    try:
        old = runner.state.rows("uploaded")[0]["remote_path"]
        hf.files[old] = b"not the validated smoke shard"
        before = dict(hf.files)
        with pytest.raises(ValueError, match="refusing to delete"):
            runner.reset_smoke(delete_hf_files=True)
        assert hf.files == before
        assert len(runner.state.rows("uploaded")) == 2
    finally:
        runner.close()


def test_reset_keeps_other_bundle_checkpoints_and_accepts_already_deleted_files(tmp_path, sample):
    runner, hf = legacy_fixture(tmp_path, sample)
    try:
        source = {**runner.catalogue["bundles"][0], "id": 456, "directory": "test/gxl-indoor"}
        with runner.state.db:
            runner.state.db.execute("INSERT INTO bundles(id,metadata) VALUES (?,?)", (456, json.dumps(source)))
        payload = next(iter(hf.files.values()))
        runner.state.register_index(456, [dict(name="000000.tar", size_bytes=len(payload), offset=512)])
        other = runner.state.next_shard()
        runner.state.update_shard(other, status="uploaded", samples=2, sha256=hashlib.sha256(payload).hexdigest(), commit_oid="initial")
        runner.state.finish_bundle(456)
        hf.files[other["remote_path"]] = payload
        for row in runner.state.rows("uploaded"):
            if row["bundle_id"] == 123:
                hf.files.pop(row["remote_path"])
        assert runner.reset_smoke(delete_hf_files=True) == 0
        assert [row["bundle_id"] for row in runner.state.rows("uploaded")] == [456]
        assert hf.files[other["remote_path"]] == payload
        assert runner.state.next_bundle()["id"] == 123
    finally:
        runner.close()
