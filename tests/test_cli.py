import json

from anyhand_toolkit import write_shard
from anyhand_toolkit.cli import main


def test_inspect_validate_and_manifest(tmp_path, sample, capsys):
    shard = tmp_path / "sample.tar"
    write_shard(shard, [sample])
    assert main(["inspect", str(shard), "--key", sample.key]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["samples"] == 1
    assert inspected["rgb_shape"] == [6, 8, 3]
    assert main(["validate", str(shard)]) == 0
    assert "Validated 1 samples" in capsys.readouterr().out
    manifest = tmp_path / "release.json"
    assert main(["manifest", str(shard), "--root", str(tmp_path), "--split", "test",
                 "--output", str(manifest)]) == 0
    assert main(["verify", str(manifest), "--root", str(tmp_path), "--split", "test", "--limit", "1"]) == 0
    assert main(["download", str(manifest), "--root", str(tmp_path), "--limit", "1"]) == 0
    assert main(["verify", str(manifest), "--root", str(tmp_path), "--split", "train"]) == 1
    assert "No manifest entries selected" in capsys.readouterr().err
    assert main(["verify", str(manifest), "--root", str(tmp_path), "--limit", "0"]) == 1
    shard.write_bytes(b"bad")
    assert main(["verify", str(manifest), "--root", str(tmp_path)]) == 1


def test_cli_download_release_jsonl(tmp_path, monkeypatch):
    from anyhand_toolkit.manifest import ShardRecord
    path = tmp_path / "release.jsonl"
    path.write_text(json.dumps(dict(path="data/test/one.tar", size_bytes=10,
                                   sha256="a" * 64, split="test", dataverse_file_id=123)))
    calls = []

    def download(record, root):
        calls.append((record, root))
        return tmp_path / record.path

    monkeypatch.setattr("anyhand_toolkit.cli.download_record", download)
    assert main(["download", str(path), "--root", str(tmp_path),
                 "--base-url", "https://example.org/resolve/main"]) == 0
    assert calls == [(ShardRecord("data/test/one.tar", 10, "a" * 64, split="test",
                                 url="https://example.org/resolve/main/data/test/one.tar"), str(tmp_path))]


def test_cli_preview(tmp_path, sample):
    shard = tmp_path / "sample.tar"
    write_shard(shard, [sample])
    image = tmp_path / "preview" / "sample.png"
    html = image.with_suffix(".html")
    assert main(["preview", str(shard), "--output", str(image), "--html", str(html)]) == 0
    assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "plotly" in html.read_text(encoding="utf-8").lower()


def test_cli_missing_shard_returns_error(tmp_path, capsys):
    assert main(["inspect", str(tmp_path / "missing.tar")]) == 1
    assert "anyhand:" in capsys.readouterr().err
