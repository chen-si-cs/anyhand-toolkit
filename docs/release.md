# Preparing a public dataset release

1. Publish the dataset license, source-asset attribution, paper citation, DOI,
   and split definitions. Toolkit MIT licensing does not grant dataset rights.
2. Validate every original shard with `anyhand validate`. Preserve those files;
   the toolkit writer is for subsets and conversions, not regenerating originals.
3. Build the standard-shard manifest with size, SHA-256, sample count, split,
   and stable direct-download URL. Pin HF URLs to a commit for reproducibility.
   For Dataverse, use persistent file access URLs resolved for the released DOI.
   A per-file Dataverse URL can be entered directly into each manifest record;
   a common base URL is optional, not required.
4. If distributing outer bundles, publish a second manifest of bundle files
   with size, checksum, URL, and `samples: null`. Keep the inner-shard manifest
   for verification after unpacking. Put each shard in exactly one bundle and
   document the mapping, e.g. an extra CSV of bundle path and inner shard path.
5. Publish a small example subset users can download before committing to 2 TB.
   Include its license/citation, not model weights or licensed MANO assets.
6. Complete the toolkit README's final dataset links and citation. On HF, add
   a dataset card with schema/units, uses, limitations, and a preview. Nested
   bundles and legacy `.pyd` annotations do not guarantee HF viewer support.
7. Add the toolkit installation link to the main model repo using
   [model-repo-integration.md](model-repo-integration.md).
8. Create the GitHub repo, push the toolkit, run CI, and tag a toolkit release.
   Keep data files out of Git; do not use git submodules just to install Python.

## Manifest schema (version 1)

```json
{
  "schema_version": 1,
  "shards": [
    {
      "path": "train/000000.tar",
      "size_bytes": 123456,
      "sha256": "REPLACE_WITH_ACTUAL_64_CHARACTER_LOWERCASE_SHA256",
      "samples": 4096,
      "split": "train",
      "url": "https://HOST/DIRECT_DOWNLOAD_URL"
    }
  ]
}
```

This is a schema illustration, not a downloadable manifest. Generate actual
records from real files; the example checksum is deliberately invalid.
Relative paths use `/`, may contain subdirectories, and cannot contain `..`,
backslashes, or drive letters. Direct URLs must use HTTP(S). Release manifests
can be committed to Git alongside the small toolkit.

## Download behavior

`anyhand download` filters by split and optional shard limit, then processes
files sequentially. It sends Range and If-Range/ETag when resuming if available.
A server returning a full response restarts the partial file. The final SHA-256
must always match, even if the server changes between requests. If interrupted,
rerun the same command. If a partial file has the wrong checksum or is oversized,
inspect/remove that partial file explicitly before retrying. Existing final
files with incorrect content are not overwritten.

The manifest tool does not enumerate Dataverse records or choose a license.
Those details must come from the final publication. Authenticated downloads,
remote random access, global training shuffles, and archive repair are outside
the initial toolkit's scope.

