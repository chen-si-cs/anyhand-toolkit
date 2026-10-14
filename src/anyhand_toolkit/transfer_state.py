"""Durable transfer state. Uploaded records outlive cache cleanup."""

import hashlib
import json
from pathlib import Path
import sqlite3
from .transfer_layout import shard_remote_path, source_directory, check_unique_paths


class State:
    def __init__(self, path, catalogue, config):
        self.target_split = config.get("target_split")
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS bundles (
            id INTEGER PRIMARY KEY, metadata TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
            indexed INTEGER NOT NULL DEFAULT 0, error TEXT);
          CREATE TABLE IF NOT EXISTS shards (
            bundle_id INTEGER NOT NULL, name TEXT NOT NULL, ordinal INTEGER NOT NULL,
            offset INTEGER NOT NULL, size_bytes INTEGER NOT NULL, remote_path TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending', local_path TEXT, sha256 TEXT,
            samples INTEGER, commit_oid TEXT, error TEXT, PRIMARY KEY (bundle_id, name));
          CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY, time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            type TEXT NOT NULL, details TEXT NOT NULL);
        """)
        identity = dict(catalogue=catalogue, repo_id=config["repo_id"],
                        expected_samples=config["expected_samples"], require_mask=config["require_mask"])
        if self.target_split is not None:
            identity["target_split"] = self.target_split
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        existing = self.db.execute("SELECT value FROM settings WHERE key='identity'").fetchone()
        if existing and existing["value"] != digest:
            self.db.close()
            raise ValueError("Work directory belongs to a different source/target/validation policy; use another directory")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO settings VALUES ('identity', ?)", (digest,))
            for row in catalogue["bundles"]:
                self.db.execute("INSERT OR IGNORE INTO bundles (id, metadata) VALUES (?, ?)",
                                (row["id"], json.dumps(row)))

    def close(self):
        self.db.close()

    def event(self, kind, details):
        with self.db:
            self.db.execute("INSERT INTO events (type, details) VALUES (?, ?)", (kind, json.dumps(details)))

    def next_bundle(self, max_id=None):
        return self.db.execute("SELECT * FROM bundles WHERE status='pending' AND (? IS NULL OR id<=?) ORDER BY id LIMIT 1",
                               (max_id, max_id)).fetchone()

    def bundle(self, identifier):
        row = self.db.execute("SELECT * FROM bundles WHERE id=?", (identifier,)).fetchone()
        return json.loads(row["metadata"])

    def register_index(self, identifier, members):
        planned = self.layout_plan(include_unchanged=True)
        source = self.bundle(identifier)
        planned.extend(dict(bundle_id=identifier, name=member["name"],
                            new_path=shard_remote_path(source, member["name"], self.target_split)) for member in members)
        check_unique_paths(planned)
        with self.db:
            for ordinal, member in enumerate(members):
                remote = shard_remote_path(source, member["name"], self.target_split)
                self.db.execute("""INSERT OR IGNORE INTO shards
                  (bundle_id,name,ordinal,offset,size_bytes,remote_path) VALUES (?,?,?,?,?,?)""",
                  (identifier, member["name"], ordinal, member["offset"], member["size_bytes"], remote))
            self.db.execute("UPDATE bundles SET indexed=1,status='indexed' WHERE id=?", (identifier,))

    def layout_plan(self, include_unchanged=False):
        result = []
        sources = {}
        for row in self.db.execute("SELECT * FROM shards ORDER BY bundle_id,ordinal"):
            if row["bundle_id"] not in sources:
                sources[row["bundle_id"]] = self.bundle(row["bundle_id"])
            result.append({**dict(row), "old_path": row["remote_path"],
                           "new_path": shard_remote_path(sources[row["bundle_id"]], row["name"], self.target_split)})
        check_unique_paths(result)
        return result if include_unchanged else [row for row in result if row["old_path"] != row["new_path"]]

    def apply_layout_changes(self, changes, commit=None):
        if any(row["status"] == "uploaded" for row in changes) and not commit:
            raise ValueError("Uploaded paths require a verified remote commit before checkpoint updates")
        with self.db:
            for row in changes:
                self.db.execute("UPDATE shards SET remote_path=?,commit_oid=COALESCE(?,commit_oid) WHERE bundle_id=? AND name=?",
                                (row["new_path"], commit if row["status"] == "uploaded" else None,
                                 row["bundle_id"], row["name"]))
            if changes:
                self.db.execute("DELETE FROM settings WHERE key='remote_audit_commit'")

    def reset_bundles(self, identifiers):
        with self.db:
            for identifier in identifiers:
                self.db.execute("DELETE FROM shards WHERE bundle_id=?", (identifier,))
                self.db.execute("UPDATE bundles SET status='pending',indexed=0,error=NULL WHERE id=?", (identifier,))
            self.db.execute("DELETE FROM settings WHERE key='remote_audit_commit'")

    def next_shard(self, max_id=None):
        return self.db.execute("""SELECT shards.* FROM shards JOIN bundles ON bundles.id=shards.bundle_id
          WHERE shards.status='pending' AND bundles.status!='quarantined'
          AND (? IS NULL OR bundle_id<=?)
          ORDER BY bundle_id,ordinal LIMIT 1""", (max_id, max_id)).fetchone()

    def rows(self, status):
        return self.db.execute("SELECT * FROM shards WHERE status=? ORDER BY bundle_id,ordinal", (status,)).fetchall()

    def update_shard(self, row, **changes):
        if not set(changes) <= {"status", "local_path", "sha256", "samples", "commit_oid", "error"}:
            raise ValueError("Unsupported state field")
        columns = ",".join(f"{name}=?" for name in changes)
        with self.db:
            self.db.execute(f"UPDATE shards SET {columns} WHERE bundle_id=? AND name=?",
                            (*changes.values(), row["bundle_id"], row["name"]))
            self.db.execute("DELETE FROM settings WHERE key='remote_audit_commit'")

    def quarantine_bundle(self, identifier, error):
        with self.db:
            self.db.execute("UPDATE bundles SET status='quarantined',error=? WHERE id=?", (error, identifier))
            self.db.execute("UPDATE shards SET status='quarantined',error=? WHERE bundle_id=? AND status='pending'",
                            (error, identifier))

    def finish_bundle(self, identifier):
        row = self.db.execute("SELECT indexed FROM bundles WHERE id=?", (identifier,)).fetchone()
        pending = self.db.execute("SELECT COUNT(*) FROM shards WHERE bundle_id=? AND status='pending'", (identifier,)).fetchone()[0]
        if row["indexed"] and not pending:
            with self.db:
                self.db.execute("UPDATE bundles SET status='done' WHERE id=? AND status!='quarantined'", (identifier,))
            return True
        return False

    def pool(self):
        row = self.db.execute("SELECT COUNT(*),COALESCE(SUM(size_bytes),0) FROM shards WHERE status='ready'").fetchone()
        return row[0], row[1]

    def retry_quarantine(self):
        with self.db:
            self.db.execute("DELETE FROM settings WHERE key='remote_audit_commit'")
            self.db.execute("UPDATE bundles SET status=CASE WHEN indexed=1 THEN 'indexed' ELSE 'pending' END,error=NULL WHERE status='quarantined'")
            self.db.execute("UPDATE shards SET status='pending',error=NULL WHERE status='quarantined'")
            self.db.execute("UPDATE bundles SET status='indexed' WHERE id IN (SELECT DISTINCT bundle_id FROM shards WHERE status='pending') AND indexed=1")

    def mark_remote_audit(self, commit):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO settings VALUES ('remote_audit_commit', ?)", (commit,))

    def summary(self):
        statuses = {row["status"]: row["n"] for row in self.db.execute("SELECT status,COUNT(*) AS n FROM shards GROUP BY status")}
        bundles = {row["status"]: row["n"] for row in self.db.execute("SELECT status,COUNT(*) AS n FROM bundles GROUP BY status")}
        samples = self.db.execute("SELECT COALESCE(SUM(samples),0) FROM shards WHERE status='uploaded'").fetchone()[0]
        finished = not statuses.get("ready", 0) and not statuses.get("pending", 0) and not bundles.get("pending", 0) and not bundles.get("indexed", 0)
        audit = self.db.execute("SELECT value FROM settings WHERE key='remote_audit_commit'").fetchone()
        return dict(shards=statuses, bundles=bundles, uploaded_samples=samples, pipeline_finished=finished,
                    remote_audit_commit=audit["value"] if audit else None,
                    complete=finished and bool(audit) and not statuses.get("quarantined", 0) and not bundles.get("quarantined", 0))

    def export_manifest(self, path):
        with Path(path).open("w", encoding="utf-8") as stream:
            for row in self.rows("uploaded"):
                source = self.bundle(row["bundle_id"])
                folder = row["remote_path"].split("/")[1:-1]
                split = folder[0] if folder and folder[0] in {"train", "test", "val", "validation", "eval"} else None
                record = dict(path=row["remote_path"], size_bytes=row["size_bytes"], sha256=row["sha256"],
                              samples=row["samples"], split=split, dataverse_directory=source_directory(source),
                              dataverse_file_id=row["bundle_id"], dataverse_bundle=source["filename"],
                              member=row["name"], source_url=source["url"])
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
