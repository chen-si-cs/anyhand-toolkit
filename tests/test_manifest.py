import hashlib
import io
import json
import tarfile
from pathlib import Path
import pytest
from anyhand_toolkit import write_shard
from anyhand_toolkit.manifest import (ShardRecord, build_manifest, save_manifest, load_manifest,
                                     verify_record, download_record, unpack_bundle, safe_relative_path)


def record(payload, path="part/000000.tar"):
    return ShardRecord(path, len(payload), hashlib.sha256(payload).hexdigest(), 1, "train", "https://example.org/shard.tar")


class Response(io.BytesIO):
    def __init__(self, payload, status=200, headers=None):
        super().__init__(payload)
        self.status = status
        self.headers = headers or {}


def test_manifest_build_and_verify(tmp_path, sample):
    write_shard(tmp_path / "000000.tar", [sample])
    records = build_manifest([tmp_path / "000000.tar"], tmp_path, split="eval", base_url="https://example.org/release")
    manifest = tmp_path / "manifest.json"
    save_manifest(manifest, records)
    assert load_manifest(manifest) == records
    assert records[0].samples == 1
    assert records[0].url == "https://example.org/release/000000.tar"
    verify_record(records[0], tmp_path)
    with (tmp_path / "000000.tar").open("r+b") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError, match="Checksum"):
        verify_record(records[0], tmp_path)


def test_bundle_manifest_has_no_sample_count(tmp_path):
    bundle = tmp_path / "bundle.tar"
    make_bundle(bundle, ["000000.tar"])
    records = build_manifest([bundle], tmp_path, bundles=True)
    assert records[0].samples is None
    verify_record(records[0], tmp_path)


@pytest.mark.parametrize("path", ["../x", "/x", "C:/x", "a\\b", "a/../b", "./x", "a//b", ""])
def test_manifest_rejects_unsafe_paths(path):
    with pytest.raises(ValueError):
        safe_relative_path(path)


def test_download_full_and_cached(tmp_path, monkeypatch):
    payload = b"dataset shard bytes"
    r = record(payload)
    calls = []
    def fetch(req, timeout):
        calls.append(req)
        return Response(payload, headers={"ETag": '"v1"'})
    monkeypatch.setattr("anyhand_toolkit.manifest.urlopen", fetch)
    path = download_record(r, tmp_path)
    assert path.read_bytes() == payload
    assert download_record(r, tmp_path) == path
    assert len(calls) == 1
    assert not path.with_name(path.name + ".part").exists()


def test_resume_range_and_etag(tmp_path, monkeypatch):
    payload = b"0123456789"
    r = record(payload, "000000.tar")
    (tmp_path / "000000.tar.part").write_bytes(payload[:4])
    (tmp_path / "000000.tar.part.json").write_text(json.dumps({"url": r.url, "sha256": r.sha256, "etag": '"v1"'}))
    def fetch(req, timeout):
        assert req.get_header("Range") == "bytes=4-"
        assert req.get_header("If-range") == '"v1"'
        return Response(payload[4:], 206, {"Content-Range": "bytes 4-9/10"})
    monkeypatch.setattr("anyhand_toolkit.manifest.urlopen", fetch)
    assert download_record(r, tmp_path).read_bytes() == payload


def test_server_ignores_range_restarts(tmp_path, monkeypatch):
    payload = b"0123456789"
    r = record(payload, "000000.tar")
    (tmp_path / "000000.tar.part").write_bytes(b"stale")
    monkeypatch.setattr("anyhand_toolkit.manifest.urlopen", lambda req, timeout: Response(payload))
    assert download_record(r, tmp_path).read_bytes() == payload


@pytest.mark.parametrize("response", [Response(b"wrong"), Response(b"0123", 206, {"Content-Range": "bytes 2-5/10"}), Response(b"012345678901")])
def test_failed_download_never_publishes(tmp_path, monkeypatch, response):
    r = record(b"0123456789", "000000.tar")
    monkeypatch.setattr("anyhand_toolkit.manifest.urlopen", lambda req, timeout: response)
    with pytest.raises(ValueError):
        download_record(r, tmp_path)
    assert not (tmp_path / "000000.tar").exists()


def test_complete_partial_finalizes_without_network(tmp_path, monkeypatch):
    payload = b"complete"
    r = record(payload, "000000.tar")
    (tmp_path / "000000.tar.part").write_bytes(payload)
    def forbidden(*args, **kwargs):
        raise AssertionError("Should not fetch complete partial")
    monkeypatch.setattr("anyhand_toolkit.manifest.urlopen", forbidden)
    assert download_record(r, tmp_path).read_bytes() == payload


def make_bundle(path, names, payload=b"tar bytes"):
    with tarfile.open(path, "w") as out:
        for name in names:
            m = tarfile.TarInfo(name)
            m.size = len(payload)
            out.addfile(m, io.BytesIO(payload))


def test_bundle_byte_preservation_and_no_overwrite(tmp_path):
    bundle = tmp_path / "bundle.tar"
    make_bundle(bundle, ["train/000000.tar", "train/000001.tar"])
    dest = tmp_path / "data"
    paths = unpack_bundle(bundle, dest)
    assert len(paths) == 2 and all(p.read_bytes() == b"tar bytes" for p in paths)
    with pytest.raises(FileExistsError):
        unpack_bundle(bundle, dest)


@pytest.mark.parametrize("names", [["../escape.tar"], ["a.tar", "a.tar"], ["a.tar", "notes.txt"]])
def test_bad_bundle_rejected_before_writes(tmp_path, names):
    bundle = tmp_path / "bundle.tar"
    make_bundle(bundle, names)
    with pytest.raises((ValueError, FileExistsError)):
        unpack_bundle(bundle, tmp_path / "data")
    assert not (tmp_path / "data").exists()


def test_bundle_rejects_symlink(tmp_path):
    bundle = tmp_path / "bundle.tar"
    with tarfile.open(bundle, "w") as out:
        m = tarfile.TarInfo("link.tar")
        m.type = tarfile.SYMTYPE
        m.linkname = "../escape.tar"
        out.addfile(m)
    with pytest.raises(ValueError):
        unpack_bundle(bundle, tmp_path / "data")

