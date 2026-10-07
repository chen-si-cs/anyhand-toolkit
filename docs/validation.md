# Initial validation

Validated on the supplied original AnyHand `dpx_envmap/000000.tar`.
This document records observed results; it does not distribute that shard.

- Samples: **1,024**; TAR members: **4,096**.
- RGB: **336 x 336 x 3**, uint8.
- Depth: **336 x 336**, uint16; conversion scale **0.001 m per unit**.
- Masks: present, grayscale.
- Joint labels: **21 x 3** 2D and **21 x 4** 3D, including confidence columns.
- Full-shard sequential decode and indexed sample access: passed.
- Reprojection checks across **21,504 joints**: mean error
  **0.0000058763 px**, maximum **0.0000130464 px**.
- Notebook: every code cell executed successfully, including the Matplotlib
  images, Plotly 3D output, and subset-TAR write/read assertions.
- Tests: **36 passed**, including download resume/restart, checksum failures,
  unsafe TAR paths, restricted metadata decoding, and metric projection.
- Wheel build and editable install with command-line entry point: passed.
- Real-shard reading checked with NumPy **1.26.4** / Pillow **10.3.0** and
  NumPy **2.3.5** / Pillow **12.3.0**.

The complete production dataset and remote release endpoints were not supplied,
so their schemas, download behavior, and checksums remain to be validated before
public release. CI uses small generated samples and never downloads the dataset.

To reproduce against your local shard:

```bash
python -m pytest -q
anyhand validate /path/to/000000.tar
python scripts/validate_real_shard.py /path/to/000000.tar
python scripts/execute_notebook.py /path/to/000000.tar
```

