"""Audit a published release without downloading the TAR payloads."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import re


def shard_id(name):
    match = re.fullmatch(r"(.*?)(\d+)\.tar", PurePosixPath(name).name)
    if match is None:
        raise ValueError(f"Unrecognized standard TAR filename: {name}")
    return match[1], int(match[2])


def compact_ranges(values):
    result = []
    for value in sorted(set(values)):
        if result and result[-1][1] + 1 == value:
            result[-1][1] = value
        else:
            result.append([value, value])
    return result


def audit_inventory(rows, remote, summary, *, catalogue=None):
    """Compare manifest, immutable HF metadata, and optional pinned source.

    Numbering is checked within each folder using the numeric suffix; an
    indoor_ prefix change does not introduce a new numeric sequence.
    """
    counts = Counter(row["path"] for row in rows)
    expected = {row["path"]: row for row in rows}
    missing = sorted(set(expected) - set(remote))
    extra = sorted(set(remote) - set(expected))
    mismatched = []
    invalid_records = []
    groups = defaultdict(list)
    source_members = defaultdict(list)
    for row in rows:
        path = row["path"]
        prefix, number = shard_id(path)
        groups[str(PurePosixPath(path).parent)].append((prefix, number))
        source_members[row["dataverse_file_id"]].append(row)
        if row.get("samples") != 1024 or not re.fullmatch(r"[0-9a-f]{64}", row.get("sha256", "")):
            invalid_records.append(path)
        if path in remote and remote[path] != (row["size_bytes"], row["sha256"]):
            mismatched.append(path)
    folders = []
    for folder, entries in sorted(groups.items()):
        ids = [number for _, number in entries]
        gaps = sorted(set(range(0, max(ids) + 1)) - set(ids))
        prefixes = defaultdict(list)
        for prefix, number in entries:
            prefixes[prefix].append(number)
        folders.append(dict(folder=folder, tar_count=len(entries), samples=len(entries) * 1024,
                            first_id=min(ids), last_id=max(ids), missing_id_count=len(gaps),
                            missing_id_ranges=compact_ranges(gaps),
                            duplicate_numeric_ids=sorted(i for i, n in Counter(ids).items() if n > 1),
                            filename_prefixes=[dict(prefix=p, count=len(ns), first_id=min(ns), last_id=max(ns))
                                               for p, ns in sorted(prefixes.items())]))
    source = None
    if catalogue is not None:
        sources = {bundle["id"]: bundle for bundle in catalogue["bundles"]}
        issues = []
        source_groups = defaultdict(set)
        unparsed = []
        for identifier, bundle in sources.items():
            match = re.fullmatch(r"(.*?)(\d+)_(\d+)\.tar", PurePosixPath(bundle["filename"]).name)
            if not match:
                unparsed.append(identifier)
                continue
            _, first, last = match.groups()
            first, last = int(first), int(last)
            if last < first or last - first > 100000:
                raise ValueError(f"Invalid bundle range: {bundle['filename']}")
            wanted = set(range(first, last + 1))
            source_groups[bundle.get("directory", "")].update(wanted)
            members = source_members.get(identifier, [])
            actual = [shard_id(row["member"])[1] for row in members]
            wrong_metadata = [row["path"] for row in members
                              if row["dataverse_bundle"] != bundle["filename"] or
                              row.get("dataverse_directory", "") != bundle.get("directory", "")]
            duplicates = sorted(n for n, count in Counter(actual).items() if count > 1)
            if set(actual) != wanted or duplicates or wrong_metadata:
                issues.append(dict(bundle_id=identifier, directory=bundle.get("directory", ""),
                                   bundle=bundle["filename"], missing_ids=sorted(wanted - set(actual)),
                                   unexpected_ids=sorted(set(actual) - wanted), duplicate_ids=duplicates,
                                   metadata_mismatch=wrong_metadata))
        source = dict(persistent_id=catalogue["persistent_id"], version=catalogue["version"],
                      catalogue_bundle_count=len(sources), represented_bundle_count=len(source_members),
                      missing_bundle_ids=sorted(set(sources) - set(source_members)),
                      unexpected_bundle_ids=sorted(set(source_members) - set(sources)),
                      bundle_range_issues=issues, unparsed_bundle_ids=unparsed,
                      numbering=[dict(directory=directory, present_id_count=len(ids), last_id=max(ids),
                                      missing_id_ranges=compact_ranges(set(range(max(ids) + 1)) - ids))
                                 for directory, ids in sorted(source_groups.items())])
        source["all_catalogued_ranges_present"] = not any(source[key] for key in (
            "missing_bundle_ids", "unexpected_bundle_ids", "bundle_range_issues", "unparsed_bundle_ids"))
    samples = sum(row["samples"] for row in rows)
    summary_matches = (summary.get("shards", {}).get("uploaded") == len(rows) and
                       summary.get("uploaded_samples") == samples and
                       not any(n for status, n in summary.get("shards", {}).items() if status != "uploaded") and
                       not any(n for status, n in summary.get("bundles", {}).items() if status != "done"))
    if source is not None:
        summary_matches = summary_matches and summary.get("bundles", {}).get("done") == source["catalogue_bundle_count"]
    clean = not (missing or extra or mismatched or invalid_records or any(n > 1 for n in counts.values()))
    return dict(audited_at_utc=datetime.now(timezone.utc).isoformat(),
                method="HF LFS size/SHA-256 metadata at one immutable revision; no TAR payloads downloaded or decoded",
                numbering_scope="Per folder, numeric filename suffix, from zero to highest observed ID",
                manifest_tar_count=len(rows), remote_tar_count=len(remote), samples=samples,
                total_size_bytes=sum(identity[0] for identity in remote.values()),
                missing_remote_paths=missing, unexpected_remote_paths=extra,
                size_or_sha256_mismatch=sorted(mismatched), invalid_manifest_records=invalid_records,
                duplicate_manifest_paths=sorted(path for path, n in counts.items() if n > 1),
                summary_matches_inventory=summary_matches, remote_matches_manifest=clean,
                numbering_consecutive=all(not f["missing_id_count"] and not f["duplicate_numeric_ids"] for f in folders),
                numbering_gap_count=sum(f["missing_id_count"] for f in folders), folders=folders,
                pinned_source=source,
                caveat="Source completeness refers only to the supplied pinned catalogue. Numbering gaps do not prove missing content beyond that catalogue; sample counts come from the previously validated manifest.")


def fetch_audit(api, repo_id, *, revision="main", catalogue=None):
    from huggingface_hub import RepoFile, hf_hub_download
    head = api.repo_info(repo_id, repo_type="dataset", revision=revision).sha
    def read(name):
        return Path(hf_hub_download(repo_id, name, repo_type="dataset", revision=head, token=api.token)).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in read("manifests/shards.jsonl").splitlines() if line.strip()]
    summary = json.loads(read("transfer_summary.json"))
    remote = {}
    for item in api.list_repo_tree(repo_id, repo_type="dataset", revision=head, recursive=True):
        if isinstance(item, RepoFile) and item.path.lower().endswith(".tar"):
            lfs = item.lfs
            sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            remote[item.path] = (item.size, sha)
    report = audit_inventory(rows, remote, summary, catalogue=catalogue)
    report.update(repo_id=repo_id, revision=head)
    return report, rows, summary


def main(argv=None):
    import argparse
    from huggingface_hub import HfApi
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="chen-si-02/AnyHand-Dataset")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--catalogue", type=Path, help="Original pinned Dataverse catalogue; do not rediscover")
    parser.add_argument("--output", type=Path, default=Path("outputs/release-audit.json"))
    args = parser.parse_args(argv)
    catalogue = json.loads(args.catalogue.read_text(encoding="utf-8")) if args.catalogue else None
    report, _, _ = fetch_audit(HfApi(), args.repo_id, revision=args.revision, catalogue=catalogue)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for folder in report["folders"]:
        print(f"{folder['folder']}: {folder['tar_count']} TARs, IDs {folder['first_id']}..{folder['last_id']}, {folder['missing_id_count']} gaps")
    print(f"Remote hashes match manifest: {report['remote_matches_manifest']}; report: {args.output.resolve()}")
    if not report["remote_matches_manifest"] or not report["summary_matches_inventory"]:
        return 2
    if report["pinned_source"] is not None and not report["pinned_source"]["all_catalogued_ranges_present"]:
        return 2
    return 1 if not report["numbering_consecutive"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
