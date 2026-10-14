# AnyHand Toolkit

Read, download, inspect, and visualize the **original AnyHand TAR dataset**
without installing a hand reconstruction model, renderer, or MANO assets.

For model training and inference, see the
[AnyHand model repository](https://github.com/chen-si-cs/AnyHandPlus-Dpeth-Estimation).

This toolkit is designed for lightweight dataset access, inspection, validation,
and visualization. It can be installed independently or alongside the model
repository.

## Install

Python 3.10 or newer is required.

From this repository:

```bash
python -m pip install -e .

# Includes Matplotlib, Plotly, and JupyterLab for the example notebook:
python -m pip install -e ".[notebook]"
```

The core reader depends only on NumPy and Pillow. PyTorch is optional and can be
provided by your existing model environment.

No model weights, renderer, MANO assets, or other licensed body/hand assets are
required.

## Read a sample

```python
from anyhand_toolkit import Shard, camera_intrinsics, project_points

with Shard("data/000000.tar") as shard:
    print(len(shard), shard.keys[:3])
    sample = shard[0]                      # also shard["00000000"]

image = sample.rgb                        # H x W x 3 uint8, RGB order
depth = sample.depth_m                    # H x W float32, metres; invalid = NaN
mask = sample.mask                        # original grayscale mask, or None
labels = sample.annotation                # original dictionary; no crop/normalization

joints = labels["keypoints_3d"][:, :3]    # 21 x 3, camera coordinates, metres
K = camera_intrinsics(labels, image.shape)
uv = project_points(joints, K)            # full-image pixel coordinates
```

`sample.annotations` preserves the original list of hands, while
`sample.annotation` requires the sample to contain exactly one hand.

Images and annotations remain in the original full-image coordinate system.
For datasets or exporters using different camera conventions, pass the actual
camera intrinsic matrix `K` instead of inferring it from a scalar focal length.

## Explore the notebook

Open
[`notebooks/01_explore_anyhand.ipynb`](notebooks/01_explore_anyhand.ipynb):

```bash
jupyter lab notebooks/01_explore_anyhand.ipynb
```

Set `SHARD_PATH` in the first code cell to any standard AnyHand shard, or set
the `ANYHAND_SHARD` environment variable before starting Jupyter.

The notebook demonstrates:

- RGB visualization with numbered 2D joints
- metric depth visualization
- grayscale masks
- 3D-to-2D joint reprojection
- an interactive Plotly 3D hand skeleton
- an interactive depth point cloud
- a read/write round trip through a temporary subset TAR

Only one sample is decoded for the visualization examples.

You can also generate previews directly from the command line:

```bash
anyhand inspect data/000000.tar

anyhand preview data/000000.tar \
    --key 00000000 \
    --output outputs/sample.png \
    --html outputs/hand.html

anyhand validate data/000000.tar
```

Generated HTML previews include Plotly and can therefore be viewed offline.
Install the `viz` or `notebook` extra to use visualization commands.

## Iterate over large datasets

```python
from anyhand_toolkit import iter_samples

for sample in iter_samples("data/train/*.tar"):
    # Samples are decoded on demand; no image files are extracted.
    image, labels = sample.rgb, sample.annotation
```

`iter_samples` accepts a single path, directory, glob pattern, or list of paths.

For standard AnyHand TAR files, all members belonging to one sample must be
adjacent, as written by the original dataset converter. For manually
reorganized TAR files with interleaved members, use the indexed `Shard` reader
instead.

Sample keys may repeat across shards. Use `sample.uid`, which combines the shard
path and sample key, when a globally unique identifier is required.

For multi-worker loading, partition shards using `worker_id` and `num_workers`
to avoid processing the same samples multiple times. See
[`examples/pytorch_loader.py`](examples/pytorch_loader.py) for a PyTorch
`IterableDataset` example with distributed rank and worker partitioning.

The example intentionally does not impose batching, augmentation, cropping,
shuffling, or epoch-length policies. These are model- and training-specific and
should remain in the training pipeline.

Each worker should open its own `Shard`; `Shard` instances are not thread-safe.

## Download and verify a release

AnyHand releases may provide a JSON manifest containing direct-download URLs,
file sizes, sample counts, and SHA-256 checksums.

Users can download an entire split or a small subset:

```bash
anyhand download manifests/release.json \
    --root data \
    --split train \
    --limit 2

anyhand verify manifests/release.json \
    --root data \
    --split train \
    --limit 2
```

Downloads are sequential and resumable through `.part` files. Files are checked
against the manifest before finalization, and existing files must match the
expected metadata.

The downloader supports public HTTP(S) URLs, including direct links hosted on
Dataverse or Hugging Face. Authentication and gated-download workflows are not
currently implemented.

Use only one downloader process per destination directory.

### Dataverse TAR-of-TAR bundles

Large Dataverse releases may package multiple dataset shards inside a larger TAR
archive.

Download the outer bundle first, then extract only the original inner shards:

```bash
anyhand unpack downloads/bundle-000.tar --output data/train
```

This preserves the inner TAR files byte-for-byte. The command does **not**
extract individual samples.

For safety, existing files, unsafe paths, symbolic links, and non-TAR bundle
members are rejected.

For automated bundle downloads, maintainers may publish a separate manifest for
the outer TAR files with `samples: null`:

```bash
anyhand manifest --bundles ...
```

A typical release workflow is therefore:

```text
download outer bundles
        ↓
unpack original inner TAR shards
        ↓
verify inner shards against the release manifest
        ↓
read with Shard or iter_samples
```

Bundle extraction is atomic per inner shard, rather than per entire bundle.

### Generate release manifests

Maintainers can generate a manifest directly from local standard shards:

```bash
anyhand manifest "data/train/*.tar" \
    --root data \
    --split train \
    --output train.json
```

Once the final hosting location is known, a direct-download prefix can be added:

```bash
anyhand manifest "data/train/*.tar" \
    --root data \
    --split train \
    --output train.json \
    --base-url https://huggingface.co/datasets/OWNER/REPO/resolve/COMMIT/data
```

Replace `OWNER`, `REPO`, and `COMMIT` with the final release location.

Generating SHA-256 checksums for a complete multi-terabyte release necessarily
requires reading the dataset once.

Dataset split definitions should be published explicitly by the dataset owner
rather than inferred from filenames.

## Format and conventions

A standard AnyHand sample contains:

```text
00000000.jpg           RGB image
00000000.depth.png     uint16 depth map
00000000.mask.png      optional grayscale mask
00000000.data.pyd      pickle containing [annotation_dict]
```

The reader also supports:

- `.jpeg` or `.png` RGB images
- missing depth maps
- missing masks
- annotation files containing a dictionary directly instead of a one-element list

The writer emits lossless PNG RGB images while preserving the legacy annotation
format.

Keypoints use full-image pixel coordinates in 2D and OpenCV camera coordinates
(X right, Y down, Z forward) in 3D, measured in metres. Stored 3D joints already
include the camera translation; do not add `cam_t` again. Metric depth is
computed using `depth_scale_to_m`, with invalid depth values represented as NaN.

These utilities operate on the **original AnyHand shards**, not Blender v2
shards.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Continuous integration tests Python 3.10 and 3.12 on Linux and Windows using
small synthetic fixtures.

To validate a real local shard:

```bash
python scripts/validate_real_shard.py /path/to/000000.tar
```

## License and citation

The toolkit source code is released under the MIT License; see
[`LICENSE`](LICENSE).

The toolkit license does **not** automatically grant rights to the AnyHand
dataset or any third-party assets used to create it. Dataset users must follow
the license distributed with the official dataset release.

The final public release should include:

- the AnyHand paper citation
- the dataset DOI
- the dataset license
- the official download locations

## Migrate Harvard Dataverse bundles to Hugging Face on Windows 11

The transfer runner downloads one outer bundle at a time, unpacks its inner
standard TARs into an isolated staging area, fully validates every sample,
and fills a bounded cache. It then uploads the valid shards **sequentially**.
The default cache holds at most **200 unuploaded standard TARs** (also bounded
by 150 GiB). After HF confirms a shard's size and SHA-256, that local cached
copy is deleted. The source Dataverse files are never changed.

The runner downloads one big TAR at a time, processes its inner shards, and
deletes that big TAR before starting the next. A full pool is uploaded before
more shards are extracted. Restart cleanup removes completed outer bundles
left behind by an interrupted deletion. The 200-file limit applies to the
validated unuploaded pool; the active outer bundle, quarantined bad bytes,
and upload caches have separate space requirements.

### 1. Prepare the machine and the HF dataset

Install Git and 64-bit Python 3.10+ (3.12 recommended), or activate a Conda environment with a supported Python. Copy or
clone this toolkit repository onto the new machine. Ensure these transfer
scripts have been pushed to the toolkit's GitHub repo before cloning it there:

```powershell
git clone https://github.com/chen-si-cs/anyhand-toolkit.git
cd anyhand-toolkit
Copy-Item transfer.example.json transfer.local.json
notepad transfer.local.json
```

In [Hugging Face's new-dataset page](https://huggingface.co/new-dataset), choose
the account/organization and dataset name and select **Public**. The script
uses an existing dataset; it does not create one or change its visibility.
Ensure that the **owning account/organization** has enough storage for the
approximately 2 TB release.

Create an HF token in [access-token settings](https://huggingface.co/settings/tokens)
with write permission for that dataset. `migrate.ps1` invokes `hf auth login`
when needed. The token stays local; do not put it into the JSON configuration.

For the current Dataverse source, the persistent ID is
`doi:10.7910/DVN/VBYEK3` and the selected version is **draft**. Guest API access
returns 401. Sign into Harvard Dataverse as the dataset owner/collaborator and
get an API token from the account's API Token page. The wrapper prompts for
it as hidden input. A preview-link token or browser session ID is **not** an API
credential. Do not put those into configuration, Git, or the HF dataset card.

### 2. Configure paths, cache size, and license

In `transfer.local.json`, set:

- `repo_id`: the actual `username/dataset-name` or `organization/dataset-name`.
- `work_dir`: a dedicated directory on a disk with enough free space, e.g.
  `D:/AnyHand-transfer`. Choose an existing drive on your machine.
- `pool_size`: `200` for the requested cache. Use `-MaxBundles 1` to test one outer TAR.
- `expected_samples`: `1024` (an incomplete shard is quarantined).
- `dataset_license`: `dataverse` to inherit the actual license URI returned by
  the API. If it is unavailable, set the actual HF license identifier manually;
  no dataset license is assumed from the toolkit's MIT license.
- `paper_citation`: the final citation, when available.

The example intentionally selects `version: ":draft"` and
`allow_draft_source: true` for this source. Running `run` publishes the selected
source files to your **public** HF dataset. After Dataverse publication, use a
specific published version such as `"1.0"` and set `allow_draft_source` to false.

At roughly 500 MB per shard, 200 shards occupy around 100 GB before overhead.
Allow additional space for one outer bundle, an extraction candidate, a 10 GiB
quarantine budget, HF upload cache, and free-space headroom. About **150 GB or
more free space** is a reasonable starting estimate, rather than a guarantee;
the actual source file sizes determine the requirement. The runner checks free
space before downloading/extracting and stops safely if space is insufficient.
`max_pool_gib` can trigger upload before reaching 200 files. Corrupt payloads
beyond `quarantine_gib` are discarded locally; diagnostic reports remain.

### 3. Discover, review, and run

The PowerShell wrapper uses an activated Conda environment directly. Otherwise it creates an isolated environment on first use, preferring python on PATH and falling back to the optional Windows py launcher. Pass -PythonExe C:\path\to\python.exe to select a bootstrap interpreter explicitly. If
PowerShell blocks local scripts, use this one-invocation execution-policy
option; it does not change the machine's persistent policy:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate.ps1 -Action discover -Config .\transfer.local.json
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate.ps1 -Action prepare-card -Config .\transfer.local.json
```

`discover` pins the bundle IDs, byte sizes, checksums, and version in
`<work_dir>/catalogue.json`. Inspect that file to confirm the selected source
list. Finish adding files to Dataverse before discovery; the catalogue is not
silently refreshed during a transfer. An existing state directory cannot be
reused with a different catalogue, target dataset, or sample-count policy.

`prepare-card` writes **local previews** under `<work_dir>/hf_docs/`:

- `README.md`: HF dataset card with the source DOI/version, license, format,
  reader instructions, current release status, uses, and limitations.
- `manifests/shards.jsonl`: verified uploaded shard paths, SHA-256, sample counts,
  and original bundle/member provenance.
- `transfer_summary.json`: counts and the final remote audit commit, when done.

Review the card, then run the transfer:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate.ps1 -Action run -Config .\transfer.local.json
```

This publishes those metadata files automatically, keeps them updated after
upload batches, and performs a final remote SHA-256 audit. It never uploads the
local SQLite database, tokens, staging files, or private quarantine reports.
No train/test split is guessed from filenames. The original pickle labels are
preserved, so automatic HF dataset preview is disabled in the card.

You can prepare the local pool **without uploading anything**:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate.ps1 -Action fill -Config .\transfer.local.json
```

### Test the first big TAR

After discovery and configuration, process only the **first outer TAR**:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate.ps1 -Action run -Config .\transfer.local.json -MaxBundles 1
```

This downloads one big TAR, extracts and validates all its inner standard TARs
(normally ten), then uploads the valid ones to the configured public HF dataset.
Leave `pool_size` at 200. To keep the validated TARs locally for inspection,
use `-Action fill -MaxBundles 1` instead; `fill` stops early if the cache limit is
reached. Afterwards, the limited `run` uploads the prepared shards.

“First” means the lowest Dataverse file ID in the pinned catalogue, not the
alphabetically first filename. The source ID/name is printed before download.
The limit also applies when resuming: it always selects the same first bundle.
It never downloads or uploads later bundles. Remove `-MaxBundles 1` to continue
the full release using the same work directory and checkpoints. The HF card
continues to show a partial release while later bundles remain pending.

Separate live progress bars show bundles processed, download bytes, source
checksum bytes, indexing, inner shards handled, extraction bytes, validation
samples (up to 1,024), shard SHA-256 bytes, and confirmed HF uploads. Hugging
Face also displays its native upload progress. Archive operations run in child
processes; uploads stay sequential. Stage bars reset for each file. Use an
interactive terminal for multiple lines; redirected output suppresses the
toolkit bars. Add `-NoProgress` to disable bars for `fill` or `run`.

### 4. Reset the smoke test or repair the HF layout

The release preserves the Dataverse split folders and renames category folders:
`dpx` -> `single`, `gxl-indoor` -> `interact-indoor`, and
`gxl-ourdoor`/`gxl-outdoor` -> `interact-outdoor`. The source names
`graspxl_env` -> `interact-env` and `graspxl_indoor` -> `interact-indoor`
are also recognized. For example,
`train/dpx/000000_000009.tar` containing `000000.tar` uploads as
`data/train/single/000000.tar`. Original directories, bundle IDs, and member
names remain in the manifest. Duplicate destination names stop indexing.

To delete the first smoke bundle's verified HF files and reset its local
checkpoints, stop the uploader and use the **same config and work directory**:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate.ps1 -Action reset-smoke -Config .\transfer.local.json -MaxBundles 1 -DeleteHFFiles
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate.ps1 -Action run -Config .\transfer.local.json -MaxBundles 1
```

Linux equivalent:

```bash
bash scripts/linux/migrate.sh reset-smoke --config transfer.local.json --max-bundles 1 --delete-hf-files
bash scripts/linux/migrate.sh run --config transfer.local.json --max-bundles 1
```

Reset deletes only old/new shard paths belonging to the first pinned bundle
whose remote size/SHA-256 match its checkpoint, then clears its local cache
and shard state. Other bundles and unrelated HF files are preserved. It works
if you already deleted the smoke files manually. Omit `-DeleteHFFiles` or
`--delete-hf-files` for a local-only reset; it leaves HF files untouched.
Add `-DryRun` or `--dry-run` to write `reports/reset-smoke-plan.json` without
deleting or resetting anything. HF documentation is refreshed after a remote
reset; the pinned source catalogue is retained, so do not rediscover.

To keep existing validated uploads and only change their paths instead:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate.ps1 -Action repair-layout -Config .\transfer.local.json
```

```bash
bash scripts/linux/migrate.sh repair-layout --config transfer.local.json
```

Repair copies LFS objects on HF's server and removes the old paths in the same
commit. It verifies size/SHA-256 and updates checkpoints, manifest, and card,
without downloading or re-uploading the TAR payloads. It resumes if the remote
move completed before the local checkpoint update. Use `-DryRun`/`--dry-run`
to inspect `reports/layout-plan.json` first. Upgraded runs with legacy uploaded
paths stop until you repair them or reset the smoke test.

### 5. Resume and handle problematic archives

Rerun the same `run` command after interruption. Dataverse downloads resume
through `.part` files, SQLite preserves validation/upload state, and matching
existing HF files are recognized rather than uploaded twice. Different remote
content at the same path is not overwritten. Upload or authentication failures
stop the pipeline while retaining the ready cache. They are not treated as
corrupt dataset files.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate.ps1 -Action status -Config .\transfer.local.json
```

Each unpack/validation operation runs in its own child process. On Windows,
a Job Object limits worker memory (default 2 GiB); a timeout (default 300 s),
member-size limits, fixed output filenames, and strict TAR checks contain
failures. This is process/resource isolation, not an OS security sandbox for
hostile code. Use only your official dataset files. Credential environment
variables are stripped from workers.

Checks cover the Dataverse outer-file checksum, TAR headers and end markers,
exactly 1,024 unique samples, matching RGB/depth/label names, full image decoding,
PNG CRCs, uint16 depth and dimensions, label shapes/finite labelled coordinates,
and masks when present. Set `require_mask: true` if masks are mandatory for your
release. A corrupt inner shard is quarantined and other shards continue. A
corrupt outer index quarantines that whole bundle and later bundles continue.

Failures produce local JSON reports in `<work_dir>/reports/` and, within the
byte budget, retain the bad bytes in `<work_dir>/quarantine/`. If any items were
quarantined, `run` exits with code **2** and the HF card marks the mirror partial.
A complete mirror is declared only after the final remote audit succeeds and
there are no quarantined items. Network/setup failures exit with code 1.

After fixing a worker/configuration problem, requeue failures explicitly:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate.ps1 -Action retry-quarantine -Config .\transfer.local.json
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate.ps1 -Action run -Config .\transfer.local.json
```

This retains already uploaded/validated records. Genuinely broken source data
must be fixed in Dataverse and transferred from a new pinned catalogue/work
directory; retrying unchanged corrupt bytes cannot repair them.

### Python/CLI equivalent

```powershell
py -3.12 -m venv .venv-transfer
.\.venv-transfer\Scripts\python.exe -m pip install -e ".[transfer]"
.\.venv-transfer\Scripts\hf.exe auth login
# For a draft, also set DATAVERSE_TOKEN locally (the wrapper prompts securely).
.\.venv-transfer\Scripts\anyhand-transfer.exe discover --config transfer.local.json
.\.venv-transfer\Scripts\anyhand-transfer.exe prepare-card --config transfer.local.json
.\.venv-transfer\Scripts\anyhand-transfer.exe run --config transfer.local.json
```

To check a single standard shard in the same isolated worker:

```powershell
.\.venv-transfer\Scripts\anyhand-transfer.exe check-shard D:\data\000000.tar --expected-samples 1024
```

Run only one uploader per work directory/target repository. Keep `state.sqlite3`,
`catalogue.json`, and reports after completion; they are small provenance and
resume records. Files on Dataverse and confirmed files on HF are not deleted.

## Migrate on a remote Linux machine

Use Python 3.10+ (3.12 recommended), Bash, and `tmux`. Copy the current toolkit
to the server or clone the updated repository after these scripts are pushed.
Start tmux before activating Conda or a Python virtual environment:

```bash
tmux new -s anyhand-transfer
cd ~/anyhand-toolkit
conda activate anyhand-transfer  # an existing Python 3.10+ environment
python -m pip install -e '.[transfer]'
# Without Conda: python3 -m venv .venv-transfer; source .venv-transfer/bin/activate
```

Create `transfer.local.json` from the example if it does not already exist.
Set your actual HF `repo_id` and a writable Linux `work_dir`, such as
`/mnt/data/AnyHand-transfer`; keep `pool_size: 200`. The source, license,
storage, and public-HF requirements described above also apply here.

```bash
bash scripts/linux/migrate.sh discover --config transfer.local.json
bash scripts/linux/migrate.sh prepare-card --config transfer.local.json
# First-big-TAR test:
bash scripts/linux/migrate.sh run --config transfer.local.json --max-bundles 1
# After success, continue with the same config and checkpoints:
bash scripts/linux/migrate.sh run --config transfer.local.json
```

The Bash launcher uses active Conda/venv or creates `.venv-transfer`, and
prompts locally for a missing draft Dataverse API token and HF login. Add
`--no-progress` to `fill`/`run` for plain output. Use `fill --max-bundles 1`
instead of `run` to inspect validated files before uploading.

Detach with **Ctrl+B, then D** and reconnect with
`tmux attach -t anyhand-transfer` after SSH login. Progress bars remain in that
terminal. Run `status --config transfer.local.json` through the same launcher
to inspect checkpoints when no transfer is running. tmux does not preserve
ephemeral storage or extend cluster job allocations; use persistent storage.

Linux archive workers use `RLIMIT_AS` to cap virtual address space before
archive decoding, with the same configured timeout. The default memory budget
is 2 GiB; inherited tighter limits are preserved. Worker BLAS thread pools
use one thread. As on Windows, this is resource/process isolation and not an
OS security sandbox for hostile code.

### Audit a completed Hugging Face release

With the transfer dependencies installed and HF access authenticated, compare
the actual remote TAR inventory and LFS size/SHA-256 metadata with the published
manifest. Numeric IDs are checked per folder, including filename-prefix changes:

```bash
python -m anyhand_toolkit.release_audit --repo-id chen-si-02/AnyHand-Dataset --catalogue /path/to/transfer-work/catalogue.json --output outputs/release-audit.json
```

On Windows, supply the same command with your original catalogue path, such as
`E:/AnyHand-transfer/catalogue.json`. The catalogue argument is optional; without
it, the audit cannot verify source bundle coverage. This command downloads only
release metadata and does not download or decode TAR payloads. Use the pinned
catalogue from the completed transfer rather than rediscovering the source.
Exit code 0 means the inventory checks pass and numbering is consecutive, 1
means inventory checks pass but numeric gaps exist, and 2 means an inventory,
summary, or source-range mismatch. The report lists missing IDs and distinguishes
source-catalogue gaps from missing uploads.

## Test-set transfer on Windows

The dedicated test runner transfers Dataverse `doi:10.7910/DVN/B5HHNR` into
`chen-si-02/AnyHand-Dataset`, under these folders beside `data/train/`:

| Source folder | HF folder |
|:--|:--|
| `test/dpx_envmap` | `data/test/single-env` |
| `test/dpx_indoor` | `data/test/single-indoor` |
| `test/graspxl_envmap` | `data/test/interact-env` |
| `test/graspxl_indoor` | `data/test/interact-indoor` |

Create your local profile from `transfer.test.example.json` and set `work_dir`
to a dedicated directory on the machine doing the transfer:

```powershell
Copy-Item .\transfer.test.example.json .\transfer.test.local.json
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate-test.ps1 -Action discover
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate-test.ps1 -Action run -MaxBundles 1
```

After the smoke test succeeds, resume all source files using the same profile:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate-test.ps1 -Action run
```

An activated Conda environment is used directly. Otherwise the launcher sets up
`.venv-transfer` using Python on PATH; `-PythonExe` can select the bootstrap
interpreter. A draft Dataverse API token is prompted locally with hidden input.
It is separate from the preview-link token. HF authentication uses your locally
saved token or a login prompt. No token belongs in the profile or Git.

The runner accepts uncompressed TAR-of-TAR bundles and standard TARs. It
checks exactly `expected_samples` RGB/depth/annotation triplets (1,024 by
default), then uploads one validated standard TAR and verifies remote size and
SHA-256 before deleting it. It temporarily holds at most the current source
archive and one extracted candidate/ready shard. It never fills a 200-shard pool.
Separate progress bars cover downloading, checksums, indexing, extraction,
validation, and upload confirmation. The 4-GiB shard size cap is configurable.

On success, upload failure, or handled interruption, temporary downloaded,
extracted, and corrupt bytes are removed. Checkpoints, source catalogue, and
small reports remain. After a force-kill or power loss, rerunning clears stale
payloads first; the current source archive is downloaded again. Confirmed
uploads are skipped. Archive workers retain the existing timeout/memory limits.

Uploads publish `manifests/test_shards.jsonl` and `transfer_summary_test.json`.
Training metadata keeps its existing paths. The test runner never updates the
HF README automatically, including after the final upload. Prepare and review
the README change separately, then publish it explicitly:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate-test.ps1 -Action prepare-readme
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\migrate-test.ps1 -Action publish-readme
```

The prepared file is `WORK_DIR/hf_docs/README-test-update.md`. It preserves the
existing card and adds a test inventory section. Publication refuses an outdated
plan if the source inventory or remote repository changed after preparation.
Use `-Action status` to inspect checkpoints, or `-Action retry-quarantine` to
requeue failed sources/shards before rerunning `-Action run`.

### Test-set transfer on Linux / Bash

From the toolkit root, use an activated Conda/venv environment or let the
launcher create `.venv-transfer`:

```bash
bash scripts/linux/migrate-test.sh discover
bash scripts/linux/migrate-test.sh run --max-bundles 1
bash scripts/linux/migrate-test.sh run
```

The launcher creates `transfer.test.linux.local.json` from the Linux example on
first use, with temporary data and checkpoints under `transfer-work/test/`.
Existing local settings are preserved. Use `--config /path/to/profile.json` to
select another Linux profile, or edit `work_dir` to use a larger local disk.
The same immediate-upload, payload-cleanup, validation, and README-separation
behavior applies as in the Windows test runner.

For an SSH connection, run inside `tmux` so the transfer survives disconnection.
Dataverse credentials are requested with a hidden prompt, and HF login is reused
or prompted locally. `ANYHAND_PYTHON` can select a specific interpreter.

After transfer, prepare the README, review
`transfer-work/test/hf_docs/README-test-update.md`, and publish separately:

```bash
bash scripts/linux/migrate-test.sh prepare-readme
bash scripts/linux/migrate-test.sh publish-readme
```

Use `status` to inspect checkpoints or `retry-quarantine` to requeue failed
items. Progress bars are enabled; add `--no-progress` to `run` to disable them.
