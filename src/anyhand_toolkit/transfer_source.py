"""Dataverse catalogue discovery and checksum-verified resumable downloads."""

import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import quote, urlparse
import requests


class DownloadIntegrityError(ValueError):
    pass


class DataverseSession(requests.Session):
    def rebuild_auth(self, prepared_request, response):
        super().rebuild_auth(prepared_request, response)
        if urlparse(prepared_request.url).netloc != urlparse(response.request.url).netloc:
            prepared_request.headers.pop("X-Dataverse-key", None)


def session():
    result = DataverseSession()
    result.headers.update({"User-Agent": "anyhand-toolkit-transfer/0.1", "Accept-Encoding": "identity"})
    if os.environ.get("DATAVERSE_TOKEN"):
        result.headers["X-Dataverse-key"] = os.environ["DATAVERSE_TOKEN"]
    return result


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def discover(base_url, persistent_id, version=":latest-published"):
    if not persistent_id.startswith(("doi:", "hdl:")):
        raise ValueError("Use the Dataverse persistent ID, e.g. doi:10.7910/DVN/XXXXXX")
    base_url = base_url.rstrip("/")
    if urlparse(base_url).scheme != "https":
        raise ValueError("Dataverse URL must use HTTPS")
    if not re.fullmatch(r":(?:draft|latest-published)|\d+\.\d+", version):
        raise ValueError("Version must be :latest-published, :draft, or a published number such as 1.0")
    url = f"{base_url}/api/v1/datasets/:persistentId/versions/{quote(version, safe=':')}"
    with session() as client:
        response = client.get(url, params={"persistentId": persistent_id}, timeout=(20, 60))
        if response.status_code != 200:
            raise RuntimeError(f"Dataverse discovery returned HTTP {response.status_code}; check DOI, version, and local DATAVERSE_TOKEN")
        payload = response.json()
    if payload.get("status") != "OK":
        raise RuntimeError("Dataverse API did not return OK")
    data = payload["data"]
    fields = data.get("metadataBlocks", {}).get("citation", {}).get("fields", [])
    title = next((f.get("value", "AnyHand") for f in fields if f.get("typeName") == "title"), "AnyHand")
    bundles = []
    for row in data.get("files", []):
        file = row["dataFile"]
        name = file["filename"]
        if not name.lower().endswith(".tar"):
            continue
        checksum = file.get("checksum", {})
        algorithm = checksum.get("type", "").lower().replace("-", "")
        if algorithm not in {"md5", "sha1", "sha256", "sha512"} or not checksum.get("value"):
            raise ValueError(f"Dataverse TAR file {file['id']} has no supported checksum")
        bundles.append(dict(id=int(file["id"]), filename=name, directory=row.get("directoryLabel", ""),
                            size_bytes=int(file["filesize"]), checksum_type=algorithm,
                            checksum=checksum["value"].lower(),
                            url=f"{base_url}/api/v1/access/datafile/{int(file['id'])}",
                            restricted=bool(row.get("restricted", False))))
    if not bundles:
        raise ValueError("No outer .tar bundles found in this Dataverse version")
    is_draft = data.get("versionState") == "DRAFT" or version == ":draft"
    version_name = ":draft" if is_draft else f"{data.get('versionNumber', 1)}.{data.get('versionMinorNumber', 0)}"
    return dict(schema_version=1, persistent_id=persistent_id, title=title, version=version_name,
                is_draft=is_draft, base_url=base_url, source_license=data.get("license"),
                bundles=sorted(bundles, key=lambda item: item["id"]))


def validate_catalogue(value):
    if value.get("schema_version") != 1 or not value.get("bundles"):
        raise ValueError("Expected a non-empty transfer catalogue with schema_version 1")
    seen = set()
    for row in value["bundles"]:
        if not isinstance(row["id"], int) or row["id"] <= 0 or row["id"] in seen:
            raise ValueError("Bundle IDs must be unique positive integers")
        seen.add(row["id"])
        if row["size_bytes"] <= 0:
            raise ValueError("Empty outer bundle")
        if urlparse(row["url"]).scheme != "https":
            raise ValueError("Bundle URLs must use HTTPS")
        # Tokens may only be supplied through the environment, never a catalogue.
        if urlparse(row["url"]).query:
            raise ValueError("Bundle URLs must not include query strings or tokens")
        if row["checksum_type"] not in {"md5", "sha1", "sha256", "sha512"}:
            raise ValueError("Unsupported source checksum")
        expected_length = hashlib.new(row["checksum_type"]).digest_size * 2
        if not re.fullmatch(r"[0-9a-f]{" + str(expected_length) + r"}", row["checksum"]):
            raise ValueError("Invalid source checksum")
    return value


def verify_bundle(path, record, progress=None):
    if Path(path).stat().st_size != record["size_bytes"]:
        raise DownloadIntegrityError("Outer bundle size mismatch")
    digest = hashlib.new(record["checksum_type"])
    done = 0
    if progress:
        progress(0, record["size_bytes"])
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, record["size_bytes"])
    if digest.hexdigest() != record["checksum"]:
        raise DownloadIntegrityError("Outer bundle checksum mismatch")


def download_bundle(record, destination, *, progress=None, verify_progress=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    sidecar = destination.with_name(destination.name + ".part.json")
    if destination.exists():
        if progress:
            progress(record["size_bytes"], record["size_bytes"])
        verify_bundle(destination, record, verify_progress)
        return destination
    if any(p.is_symlink() for p in (destination, partial, sidecar)):
        raise ValueError("Download paths must not be symlinks")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > record["size_bytes"]:
        raise DownloadIntegrityError("Partial outer bundle is oversized")
    state = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    if state.get("checksum") not in (None, record["checksum"]):
        raise DownloadIntegrityError("Partial file belongs to another source version")
    if offset < record["size_bytes"]:
        headers = {}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            if state.get("etag"):
                headers["If-Range"] = state["etag"]
        with session() as client, client.get(record["url"], headers=headers, stream=True, timeout=(20, 60)) as response:
            if response.status_code == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if not match or int(match[1]) != offset or int(match[2]) != record["size_bytes"] - 1 or int(match[3]) != record["size_bytes"]:
                    raise DownloadIntegrityError("Unexpected download Content-Range")
                mode = "ab"
            elif response.status_code == 200:
                offset, mode = 0, "wb"
            else:
                raise RuntimeError(f"Dataverse download returned HTTP {response.status_code}")
            if "text/html" in response.headers.get("Content-Type", "").lower():
                raise RuntimeError("Dataverse returned an HTML page instead of a TAR")
            atomic_json(sidecar, dict(checksum=record["checksum"], etag=response.headers.get("ETag")))
            if progress:
                progress(offset, record["size_bytes"])
            with partial.open(mode) as stream:
                for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                    if not chunk:
                        continue
                    offset += len(chunk)
                    if offset > record["size_bytes"]:
                        raise DownloadIntegrityError("Download exceeded the source size")
                    stream.write(chunk)
                    if progress:
                        progress(offset, record["size_bytes"])
                stream.flush()
                os.fsync(stream.fileno())
    if progress:
        progress(offset, record["size_bytes"])
    verify_bundle(partial, record, verify_progress)
    os.replace(partial, destination)
    sidecar.unlink(missing_ok=True)
    return destination
