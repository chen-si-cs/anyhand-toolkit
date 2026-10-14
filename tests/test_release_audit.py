from copy import deepcopy
from anyhand_toolkit.release_audit import audit_inventory


def records():
    return [dict(path=f"data/train/interact-indoor/{prefix}{i:06d}.tar", size_bytes=10, sha256="a" * 64,
                 samples=1024, dataverse_file_id=7, dataverse_bundle="indoor_000000_000002.tar",
                 dataverse_directory="train/graspxl_indoor", member=f"{prefix}{i:06d}.tar")
            for i, prefix in [(0, ""), (1, ""), (2, "indoor_")]]


def inventory(rows):
    return {r["path"]: (r["size_bytes"], r["sha256"]) for r in rows}


def summary(n):
    return dict(shards={"uploaded": n}, bundles={"done": 1}, uploaded_samples=n * 1024)


def catalogue():
    return dict(persistent_id="doi:test", version=":draft", bundles=[
        dict(id=7, filename="indoor_000000_000002.tar", directory="train/graspxl_indoor")])


def test_prefix_switch_is_consecutive_and_bundle_prefix_need_not_match():
    rows = records()
    report = audit_inventory(rows, inventory(rows), summary(3), catalogue=catalogue())
    assert report["numbering_consecutive"]
    assert report["remote_matches_manifest"]
    assert report["pinned_source"]["all_catalogued_ranges_present"]


def test_gap_in_manifest_is_not_a_missing_upload_but_is_missing_from_source_range():
    rows = records()[::2]
    report = audit_inventory(rows, inventory(rows), summary(2), catalogue=catalogue())
    assert report["remote_matches_manifest"]
    assert report["folders"][0]["missing_id_ranges"] == [[1, 1]]
    assert report["pinned_source"]["bundle_range_issues"][0]["missing_ids"] == [1]


def test_remote_missing_extra_and_corruption_are_reported():
    rows = records()
    remote = inventory(rows)
    del remote[rows[0]["path"]]
    remote[rows[1]["path"]] = (10, "b" * 64)
    remote["data/train/unexpected.tar"] = (10, "a" * 64)
    report = audit_inventory(rows, remote, summary(3))
    assert not report["remote_matches_manifest"]
    assert report["missing_remote_paths"] == [rows[0]["path"]]
    assert report["size_or_sha256_mismatch"] == [rows[1]["path"]]
    assert report["unexpected_remote_paths"] == ["data/train/unexpected.tar"]


def test_duplicate_numeric_id_different_prefixes_is_detected():
    rows = records()
    duplicate = deepcopy(rows[0])
    duplicate.update(path="data/train/interact-indoor/indoor_000000.tar", member="indoor_000000.tar")
    rows.append(duplicate)
    report = audit_inventory(rows, inventory(rows), summary(4), catalogue=catalogue())
    assert not report["numbering_consecutive"]
    assert report["folders"][0]["duplicate_numeric_ids"] == [0]
    assert report["pinned_source"]["bundle_range_issues"][0]["duplicate_ids"] == [0]


def test_summary_and_missing_whole_bundle_are_checked():
    rows = records()
    source = catalogue()
    source["bundles"].append(dict(id=8, filename="000003_000004.tar", directory="train/graspxl_indoor"))
    report = audit_inventory(rows, inventory(rows), summary(4), catalogue=source)
    assert not report["summary_matches_inventory"]
    assert report["pinned_source"]["missing_bundle_ids"] == [8]
