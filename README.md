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
