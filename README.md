# AnyHand Toolkit

Lightweight tools for the [AnyHand v1 dataset](https://huggingface.co/datasets/chen-si-02/AnyHand-Dataset): download, read, validate, and visualize RGB-D TAR shards.
The reader needs only NumPy and Pillow. Model weights, PyTorch, renderers, and MANO assets are not required.

[Dataset](https://huggingface.co/datasets/chen-si-02/AnyHand-Dataset) · [Project](https://chen-si-cs.github.io/projects/AnyHand/) · [Paper](https://arxiv.org/abs/2603.25726) · [Model code](https://github.com/chen-si-cs/AnyHand)

## Install

Python 3.10 or newer:

```bash
git clone https://github.com/chen-si-cs/anyhand-toolkit.git
cd anyhand-toolkit
python -m pip install -e .
```

Optional extras:

```bash
python -m pip install -e ".[download,viz]"
python -m pip install -e ".[notebook]"
```

`download` adds the Hugging Face CLI; `viz` adds Matplotlib and Plotly; `notebook` adds visualization and JupyterLab.

## Download one shard

Install the `download` extra, then choose a file from the [dataset](https://huggingface.co/datasets/chen-si-02/AnyHand-Dataset/tree/main/data):

```bash
hf download chen-si-02/AnyHand-Dataset data/test/single-indoor/000000.tar --repo-type dataset --local-dir ./AnyHand
```

The public dataset can be downloaded without logging in. `hf auth login` is optional for authenticated downloads.
For reproducible experiments, add `--revision <commit>` and save that revision with your configuration.
Select training paths from the published manifests instead of constructing consecutive filenames.

## Read samples

```python
from anyhand_toolkit import Shard, camera_intrinsics, project_points

with Shard("AnyHand/data/test/single-indoor/000000.tar") as shard:
    print(len(shard), shard.keys[:3])
    sample = shard[0]

rgb = sample.rgb                        # H x W x 3 uint8, RGB order
depth = sample.depth_m                  # H x W float32 metres; invalid = NaN
mask = sample.mask                      # original grayscale mask, or None
labels = sample.annotation              # one hand; use .annotations for a list
K = camera_intrinsics(labels, rgb.shape)
uv = project_points(labels["keypoints_3d"], K)
```

`Shard` indexes a local, uncompressed TAR for random access. Decoded arrays remain usable after the context closes.
For iteration over a directory, glob, or list of shards:

```python
from anyhand_toolkit import iter_samples

for sample in iter_samples("AnyHand/data/test/**/*.tar"):
    print(sample.uid, sample.rgb.shape)
```

Samples are decoded one at a time; standard release shards keep each sample's members adjacent.
Keys can repeat between shards, so use `sample.uid` for identity.
For parallel loading, pass `worker_id` and `num_workers` to partition shards. An optional [PyTorch example](examples/pytorch_loader.py) handles DataLoader workers and distributed ranks; install PyTorch separately in your training environment.

## Inspect and visualize

```bash
anyhand inspect AnyHand/data/test/single-indoor/000000.tar
anyhand validate "AnyHand/data/test/**/*.tar"
anyhand preview AnyHand/data/test/single-indoor/000000.tar --output outputs/sample.png --html outputs/hand.html
```

`preview` requires `viz` and saves RGB, depth, mask, and projected-joint views, plus optional interactive 3D joints and a depth point cloud.
Use `--key 00000010` with `inspect` or `preview` to select a sample.
Every command is also available through `python -m anyhand_toolkit`.

The [example notebook](notebooks/01_explore_anyhand.ipynb) also demonstrates hand crops, camera projection, interactive 3D visualization, and a lossless subset round trip:

```bash
jupyter lab notebooks/01_explore_anyhand.ipynb
```

Set `SHARD_PATH` in its first code cell, or set the `ANYHAND_SHARD` environment variable to a local shard before starting Jupyter.

## Verify and download with manifests

The toolkit accepts both published JSONL inventories and its own versioned JSON manifests.
Download the official inventories with the Hugging Face CLI:

```bash
hf download chen-si-02/AnyHand-Dataset manifests/shards.jsonl manifests/test_shards.jsonl --repo-type dataset --local-dir ./AnyHand
anyhand download AnyHand/manifests/test_shards.jsonl --root AnyHand --limit 1 --base-url https://huggingface.co/datasets/chen-si-02/AnyHand-Dataset/resolve/main
anyhand verify AnyHand/manifests/test_shards.jsonl --root AnyHand --limit 1
```

`--split train` or `--split test` filters records; `--limit N` selects the first N matching entries in manifest order.
The manifest downloader resumes HTTP partial files and verifies byte size and SHA-256 before publishing each file locally. An existing destination must pass those checks before it is reused.
For a pinned release, use the same commit in `hf download --revision` and the `--base-url .../resolve/<commit>` URL.
The manifest downloader supports public HTTP(S) files. For private or gated repositories, use the authenticated Hugging Face CLI.

Build an inventory for a local subset:

```bash
anyhand manifest "AnyHand/data/test/**/*.tar" --root AnyHand --split test --output subset.json
anyhand verify subset.json --root AnyHand
```

## Write a subset

```python
from anyhand_toolkit import Shard, write_shard

with Shard("AnyHand/data/test/single-indoor/000000.tar") as shard:
    write_shard("subset.tar", [shard[0], shard[1]])
```

`write_shard` refuses overwrites, retains annotation values and raw depth, and stores RGB as lossless PNG.

## Data conventions

See the [format reference](docs/format.md) for annotation fields, coordinates, depth units, and metadata loading.
Images stay in full-image coordinates. Stored 3D joints already include camera translation; do not add `cam_t` again.
Depth combines rendered foreground with estimated background and should not be treated as uniformly exact ground truth.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/validate_real_shard.py AnyHand/data/test/single-indoor/000000.tar
python scripts/execute_notebook.py AnyHand/data/test/single-indoor/000000.tar
```

Tests use small generated samples and require no dataset download. The two scripts above additionally check a local release shard and execute the notebook.
GitHub Actions runs tests on Linux and Windows with Python 3.10 and 3.12, including core-only installation and wheel checks.

## License and citation

Toolkit code: [MIT](LICENSE). Dataset: [CC BY-NC-ND 4.0](https://huggingface.co/datasets/chen-si-02/AnyHand-Dataset#license-and-citation), with separate terms for third-party assets.
For research using AnyHand, use the paper citation on the [dataset card](https://huggingface.co/datasets/chen-si-02/AnyHand-Dataset#license-and-citation).
