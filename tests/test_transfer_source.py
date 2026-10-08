import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import requests
from anyhand_toolkit.transfer_source import (download_bundle, DownloadIntegrityError, discover,
                                            DataverseSession)


class Response:
    def __init__(self, payload=b"", status=200, headers=None, json_value=None, fail_after=False):
        self.payload, self.status_code, self.headers = payload, status, headers or {}
        self.json_value = json_value
        self.fail_after = fail_after
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def json(self): return self.json_value
    def iter_content(self, chunk_size):
        yield self.payload
        if self.fail_after:
            raise requests.ConnectionError("interrupted")


class Client:
    def __init__(self, response):
        self.response, self.calls = response, []
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def record(payload):
    return dict(id=123, filename="bundle.tar", size_bytes=len(payload), checksum_type="md5",
                checksum=hashlib.md5(payload).hexdigest(),
                url="https://dataverse.harvard.edu/api/v1/access/datafile/123")


def test_discovery_pins_actual_files_checksum_and_license(monkeypatch):
    payload = dict(status="OK", data=dict(versionState="DRAFT", license={"name": "CC0", "uri": "https://creativecommons.org/publicdomain/zero/1.0/"},
                   metadataBlocks={"citation": {"fields": [{"typeName": "title", "value": "AnyHand"}]}},
                   files=[{"directoryLabel": "train/dpx", "dataFile": {"id": 123, "filename": "outer.tar", "filesize": 5000,
                            "checksum": {"type": "MD5", "value": "a" * 32}}},
                          {"dataFile": {"id": 124, "filename": "notes.txt"}}]))
    client = Client(Response(json_value=payload))
    monkeypatch.setattr("anyhand_toolkit.transfer_source.session", lambda: client)
    catalogue = discover("https://dataverse.harvard.edu", "doi:10.7910/DVN/VBYEK3", ":draft")
    assert catalogue["is_draft"] and catalogue["version"] == ":draft"
    assert len(catalogue["bundles"]) == 1
    assert catalogue["bundles"][0]["checksum_type"] == "md5"
    assert catalogue["bundles"][0]["directory"] == "train/dpx"
    assert catalogue["source_license"]["name"] == "CC0"
    assert client.calls[0][1]["params"]["persistentId"] == "doi:10.7910/DVN/VBYEK3"
    assert "token" not in json.dumps(catalogue).lower()


def test_draft_guest_access_has_clear_error(monkeypatch):
    monkeypatch.setattr("anyhand_toolkit.transfer_source.session", lambda: Client(Response(status=401)))
    with pytest.raises(RuntimeError, match="DATAVERSE_TOKEN"):
        discover("https://dataverse.harvard.edu", "doi:10.7910/DVN/VBYEK3", ":draft")


def test_dataverse_resume_and_etag(tmp_path, monkeypatch):
    payload = b"0123456789"
    path = tmp_path / "bundle.tar"
    path.with_name("bundle.tar.part").write_bytes(payload[:4])
    path.with_name("bundle.tar.part.json").write_text(json.dumps({"checksum": record(payload)["checksum"], "etag": '"v1"'}))
    client = Client(Response(payload[4:], 206, {"Content-Range": "bytes 4-9/10"}))
    monkeypatch.setattr("anyhand_toolkit.transfer_source.session", lambda: client)
    assert download_bundle(record(payload), path).read_bytes() == payload
    assert client.calls[0][1]["headers"] == {"Range": "bytes=4-", "If-Range": '"v1"'}


def test_ignored_range_restarts_not_appends(tmp_path, monkeypatch):
    payload = b"0123456789"
    path = tmp_path / "bundle.tar"
    path.with_name("bundle.tar.part").write_bytes(b"old")
    monkeypatch.setattr("anyhand_toolkit.transfer_source.session", lambda: Client(Response(payload)))
    assert download_bundle(record(payload), path).read_bytes() == payload


def test_interrupted_download_preserves_partial(tmp_path, monkeypatch):
    path = tmp_path / "bundle.tar"
    monkeypatch.setattr("anyhand_toolkit.transfer_source.session", lambda: Client(Response(b"0123", fail_after=True)))
    with pytest.raises(requests.ConnectionError):
        download_bundle(record(b"0123456789"), path)
    assert path.with_name("bundle.tar.part").read_bytes() == b"0123"
    assert not path.exists()


@pytest.mark.parametrize("response", [Response(b"bad"), Response(b"0123456789", status=202),
                                       Response(b"0123456789", headers={"Content-Type": "text/html"}),
                                       Response(b"01234", 206, {"Content-Range": "bytes 2-6/10"})])
def test_bad_downloads_never_finalize(tmp_path, monkeypatch, response):
    path = tmp_path / "bundle.tar"
    monkeypatch.setattr("anyhand_toolkit.transfer_source.session", lambda: Client(response))
    with pytest.raises((DownloadIntegrityError, RuntimeError)):
        download_bundle(record(b"0123456789"), path)
    assert not path.exists()


def test_completed_partial_finalizes_without_network(tmp_path, monkeypatch):
    payload = b"completed"
    path = tmp_path / "bundle.tar"
    path.with_name("bundle.tar.part").write_bytes(payload)
    def forbidden(): raise AssertionError("Unexpected network access")
    monkeypatch.setattr("anyhand_toolkit.transfer_source.session", forbidden)
    assert download_bundle(record(payload), path).read_bytes() == payload


def test_dataverse_token_not_forwarded_to_another_host():
    client = DataverseSession()
    client.trust_env = False
    request = requests.Request("GET", "https://files.example.org/object", headers={"X-Dataverse-key": "private"}).prepare()
    client.rebuild_auth(request, SimpleNamespace(request=SimpleNamespace(url="https://dataverse.harvard.edu/file")))
    assert "X-Dataverse-key" not in request.headers
