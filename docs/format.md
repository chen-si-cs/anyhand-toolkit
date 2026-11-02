# AnyHand v1 format

The [dataset card](https://huggingface.co/datasets/chen-si-02/AnyHand-Dataset) describes the dataset, splits, license, and citation.
The published JSONL manifests list the exact downloadable shard paths, sizes, sample counts, and SHA-256 digests.

## Files

Each standard release TAR contains 1,024 samples. Members of a sample share a key and appear together:

```text
00000000.jpg          RGB (.jpg, .jpeg, or .png)
00000000.depth.png    uint16 depth
00000000.mask.png     optional grayscale foreground mask
00000000.data.pyd     legacy NumPy-pickle annotations
```

Read shards directly; extracting individual files is unnecessary.
`Shard` supports indexed access to local uncompressed TARs. `iter_samples` streams samples from local shards and requires adjacent members per sample.

| Attribute | Value |
| --- | --- |
| `sample.key` | Original basename within a shard |
| `sample.uid` | Shard path plus key; keys alone are not globally unique |
| `sample.rgb` | `H x W x 3`, RGB `uint8` |
| `sample.depth_raw` | `H x W`, original `uint16`, or `None` |
| `sample.depth_m` | `H x W`, `float32` metres, invalid pixels `NaN`, or `None` |
| `sample.mask` | Original `H x W` grayscale values, or `None` |
| `sample.annotations` | Original nonempty list of hand dictionaries |
| `sample.annotation` | Convenience accessor requiring exactly one hand |

## Annotation conventions

| Field | Convention |
| --- | --- |
| `keypoints_2d` | 21 full-image `(u, v)` positions, usually with a confidence column |
| `keypoints_3d` | 21 camera-space `(X, Y, Z)` positions in metres, usually with a confidence column |
| `focal_length` | Scalar focal length in pixels in the legacy square-image release |
| `cam_t` | Already reflected in stored camera-space joints; do not add it again |
| `betas` | Original hand shape parameters |
| `hand_pose` | Original 48-value hand pose parameters |
| `depth_scale_to_m` | Per-sample multiplier converting raw depth to metres |
| `depth_invalid_code` | Invalid raw-depth value, normally zero |

Additional fields are retained unchanged. Confidence columns describe annotation availability or weight; they are not a verified visibility or occlusion mask.

Camera axes follow OpenCV: **X right, Y down, Z forward**. The joint topology uses wrist 0 followed by five four-joint fingers; the toolkit applies no joint permutation or wrist normalization.
`camera_intrinsics` prefers an explicit `K`; otherwise it uses `focal_length` and the image centre `(W/2, H/2)`, with `camera_center` when provided.
For other exporters, provide their authoritative `K`.

`project_points` accepts `N x 3` or `N x 4` camera-space points and returns full-image pixel coordinates, with invalid or nonpositive Z mapped to `NaN`.
`unproject_depth` interprets metric depth as axial camera Z, supports a mask and stride, and returns camera-space points with their pixel coordinates.

## Depth

`sample.depth_m` multiplies raw depth by `depth_scale_to_m` and maps `depth_invalid_code` to `NaN`.
It requires the stored scale rather than guessing units from pixel values. Optional depth and masks remain `None` when absent.

Foreground hand/arm depth is rendered. Background depth is estimated with MoGe-2 and composited; boundaries may contain artifacts.
Use the supplied foreground mask when a task requires foreground supervision.

## Metadata loading

The legacy `.data.pyd` payload uses NumPy pickle. The toolkit restricts supported globals, validates annotation types, rejects object arrays, and limits metadata payload size.
This is a compatibility reader, not a general sandbox for hostile pickle files. Use trusted dataset shards and avoid unrestricted `pickle.load` on arbitrary data.

## Manifests

The release uses one JSON object per line. The toolkit reads the public fields `path`, `size_bytes`, `sha256`, `samples`, and `split`; source-provenance columns are not needed for reading or downloading.
Supply `--base-url` to resolve a JSONL record's repository-relative `path` to a public download URL.

`anyhand manifest` writes a JSON object with `schema_version: 1` and a `shards` list of those fields plus optional `url`.
Paths must be portable, relative, and contained in the selected root. Duplicate paths are rejected.
