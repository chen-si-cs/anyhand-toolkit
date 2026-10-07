# AnyHand Toolkit

Read, download, inspect, and visualize the **original AnyHand TAR dataset**
without installing a hand reconstruction model, renderer, or MANO assets.

For model training/inference, see the
[AnyHand model repository](https://github.com/chen-si-cs/AnyHandPlus-Dpeth-Estimation).
For data generation, see the
[original create_data pipeline](https://github.com/chen-si-cs/HandPose-Estimation-DataGen).
This toolkit is independent of both and can be installed into their environments.

## Install

Python 3.10 or newer. From this repository:

```bash
python -m pip install -e .
# Includes Matplotlib, Plotly, and JupyterLab for the example notebook:
python -m pip install -e ".[notebook]"
```

The core reader needs only NumPy and Pillow. PyTorch is optional and supplied by
your model environment. No model weights or licensed body/hand assets are needed.

## Read a sample

```python
from anyhand_toolkit import Shard, camera_intrinsics, project_points

with Shard("data/000000.tar") as shard:
    print(len(shard), shard.keys[:3])
    sample = shard[0]                       # also shard["00000000"]

image = sample.rgb                         # H x W x 3 uint8, RGB order
depth = sample.depth_m                     # H x W float32 metres; invalid = NaN
mask = sample.mask                         # original grayscale mask, or None
labels = sample.annotation                 # original dictionary, no crop/normalization
joints = labels["keypoints_3d"][:, :3]     # 21 x 3, camera coordinates, metres
K = camera_intrinsics(labels, image.shape)
uv = project_points(joints, K)             # full-image pixel coordinates
```

`sample.annotations` preserves the original list of hands. `sample.annotation`
requires exactly one hand. Images remain in full-image coordinates. The example
shard is square; for exporters with other camera conventions, pass their actual
`K` instead of inferring it from a scalar focal length.

## Explore the notebook

Open [notebooks/01_explore_anyhand.ipynb](notebooks/01_explore_anyhand.ipynb):

```bash
jupyter lab notebooks/01_explore_anyhand.ipynb
```

Set `SHARD_PATH` in its first code cell to any standard shard. The notebook shows
RGB with numbered 2D joints, metric depth, the mask, 3D-to-2D reprojection,
an interactive Plotly 3D skeleton and depth point cloud, and a read/write round
trip to a temporary subset TAR. It reads just one sample for the visualizations.
You can also set the `ANYHAND_SHARD` environment variable before starting Jupyter.

Generate previews from the terminal:

```bash
anyhand inspect data/000000.tar
anyhand preview data/000000.tar --key 00000000 --output outputs/sample.png --html outputs/hand.html
anyhand validate data/000000.tar
```

The HTML contains Plotly itself, so it can be viewed offline. Install the `viz`
or `notebook` extra to use preview/visualization commands.

## Iterate large datasets

```python
from anyhand_toolkit import iter_samples

for sample in iter_samples("data/train/*.tar"):
    # Samples are decoded on demand; no image files are extracted.
    image, labels = sample.rgb, sample.annotation
```

`iter_samples` accepts a path, directory, glob, or list of paths. Standard TAR
members for each sample must be adjacent, as written by the original converter.
For manually reorganized/interleaved members, use indexed `Shard` instead.

Keys can repeat across shards: use `sample.uid` (shard path + key) as the unique
identity. Partition shards with `worker_id` and `num_workers` to avoid duplicate
samples in workers. See [examples/pytorch_loader.py](examples/pytorch_loader.py)
for a PyTorch `IterableDataset` including distributed rank/worker partitioning.
Its example uses no batching or augmentation; model-specific cropping,
batching, shuffling, and distributed epoch lengths belong in the training code.
Opening one `Shard` per worker is required; instances are not thread-safe.

## Download and verify a release

Release maintainers supply a JSON manifest with direct-download URLs, sizes, and
SHA-256 checksums. Users can select a split or a small subset:

```bash
anyhand download manifests/release.json --root data --split train --limit 2
anyhand verify manifests/release.json --root data --split train --limit 2
```

Downloads are sequential, resumable through `.part` files, and checked before
finalization. Existing files must match the manifest. This supports public
HTTP(S) direct URLs from Dataverse or Hugging Face; authentication and gated
downloads are not implemented. Use one downloader per destination directory.
The current repository contains no dataset download URLs: the release DOI,
license, and hosting locations must be supplied by the dataset owner.

For **Dataverse TAR-of-TARs bundles**, download the bundle first, then unpack only
the inner shards:

```bash
anyhand unpack downloads/bundle-000.tar --output data/train
```

Original inner TAR bytes are preserved. Existing files, unsafe paths, links,
and non-TAR files in bundles are rejected. This command does not unpack samples.
For automated bundle downloading, a separate manifest may list the outer TAR
files with `samples: null` (generate with `anyhand manifest --bundles`), followed by `unpack` and verification against the
inner-shard manifest. Bundle unpacking is atomic per shard, not per entire bundle.

Maintainers can generate a manifest directly from local standard shards:

```bash
anyhand manifest "data/train/*.tar" --root data --split train --output train.json
# Add a public direct-download prefix when the final location is known:
anyhand manifest "data/train/*.tar" --root data --split train --output train.json --base-url https://huggingface.co/datasets/OWNER/REPO/resolve/COMMIT/data
```

The last URL is a template: replace OWNER, REPO, and COMMIT with the actual
release location. Hashing a complete 2 TB release necessarily reads those bytes
once. Split definitions should be published by the dataset owner, not inferred
from filenames. See [docs/release.md](docs/release.md) for the release checklist.

## Format and conventions

Each original sample normally has:

```text
00000000.jpg           RGB image
00000000.depth.png     uint16 depth
00000000.mask.png      optional grayscale mask
00000000.data.pyd      pickle containing [annotation_dict]
```

The reader also accepts `.jpeg`/`.png` RGB, absent depth/masks, and a direct
annotation dictionary. The writer emits lossless PNG RGB and the same legacy
annotation format. See [docs/format.md](docs/format.md) for the label schema and
coordinate/unit details. These are the original shards, not Blender v2 shards.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

CI tests Python 3.10/3.12 on Linux and Windows, using small synthetic fixtures.
For checking a real local shard:

```bash
python scripts/validate_real_shard.py /path/to/000000.tar
```

## License and citation

Toolkit code is MIT-licensed; see [LICENSE](LICENSE). This does **not** license
the dataset or third-party assets. Users must follow the dataset's released
license. Add the final paper citation, Dataverse DOI, dataset license, and HF
location before announcing the public dataset release.

