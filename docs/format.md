# Original AnyHand shard format

The supplied reference `dpx_envmap/000000.tar` contains **1,024 samples** and
4,096 members. Its RGB/depth/mask resolution is 336 x 336. Production shards may
contain other sample counts and resolutions; the toolkit reads the actual data.

Members are flat files grouped by their eight-digit sample key. Keys identify
samples within a shard only. TAR-of-TARs distribution bundles are a separate
packaging layer and must be unpacked before using `Shard`/`iter_samples`.

## Labels

| Field | Shape/type | Meaning |
|---|---|---|
| `keypoints_2d` | `(21, 3)` float32 | Full-image `(u, v, confidence)` in pixels |
| `keypoints_3d` | `(21, 4)` float32 | Camera-space `(X, Y, Z, confidence)` in metres |
| `joints_3d` | `(21, 3)` float32 | Camera-space joint positions in metres |
| `right` | bool | Hand side |
| `betas` | `(10,)` float32 | MANO shape coefficients |
| `has_betas` | bool | Shape annotation availability |
| `hand_pose` | `(48,)` float32 | 16 axis-angle rotations, including camera-composed root |
| `has_hand_pose` | bool | Pose annotation availability |
| `cam_t` | `(3,)` float32 | Translation used when constructing camera-space geometry |
| `focal_length` | scalar | Legacy square-image focal length in pixels |
| `center`, `GT_center` | `(2,)` float32 | Crop-centre parameters, pixels |
| `scale`, `GT_scale` | `(2,)` float32 | Legacy model crop-scale parameters |
| `depth_unit` | string | Descriptive stored depth unit; `mm` in the reference |
| `depth_scale_to_m` | float | Multiply raw depth by this to get metres; `0.001` in reference |
| `depth_invalid_code` | integer | Invalid raw-depth code; `0` in reference |
| `verts_3d` | optional `(778, 3)` | Camera-space vertices, present in some converter versions |

The sample provided has all the fields above except `verts_3d`. The toolkit
preserves every supported annotation field; it does not require MANO forward
kinematics to display the stored joints. Additional numeric/string fields are
preserved. It does not reconstruct a mesh from shape/pose.

Crop scales have exporter/model-specific normalization. The original converter
uses expansion factors around a width/height divided by 200; do not treat these
as a tight bounding-box width or apply them without the matching model loader.
The toolkit preserves them unchanged and renders full images.

## Coordinates and projection

OpenCV camera coordinates: **X right, Y down, Z forward**. Points are in metres.
Image `u` increases to the right and `v` downwards. For the reference shard:

```text
u = fx * X / Z + W / 2
v = fy * Y / Z + H / 2
fx = fy = focal_length
```

Stored `keypoints_3d` and `joints_3d` already include the camera translation.
**Do not add `cam_t` to them again.** Do not subtract the wrist before projecting.
Confidence is kept separate from XYZ; it is an annotation weight/availability
indicator, not a verified image-occlusion mask. Behind-camera/nonfinite points
project to NaN. The reference's stored 2D and projected 3D joints agree to
floating-point precision; `scripts/validate_real_shard.py` reports the actual error.

The visualization follows the original evaluation loader's 21-joint topology:
wrist 0, followed by five chains `1–4`, `5–8`, `9–12`, `13–16`, `17–20`.
The first chain is thumb, followed by index, middle, ring, and little finger.
Joint indices are shown in the notebook; no label permutation is applied.

Scalar focal length + image-centre reconstruction is intended for these legacy
square images. A non-square exporter may use different fx/fy or principal
points: provide its actual 3 x 3 `K` explicitly. `camera_intrinsics` prefers a
stored `K`, or accepts `[fx, fy]` and `camera_center` when available.

## Depth and masks

`depth_raw` is preserved as uint16. `depth_m` uses `depth_scale_to_m` and changes
the invalid raw-depth code into NaN. The PNG must not be normalized to [0, 1]
or converted to uint8 before decoding metric depth. ImageIO/Pillow versions can
decode 16-bit PNGs as int32; the reader validates the range and returns uint16.

Depth includes scene/background values. The sample contains values as large as
11 m; do not use the entire map as a hand-only surface. For a hand point cloud,
use the optional mask to select foreground pixels. Masks are preserved as stored
grayscale values (0/255 in the reference). The toolkit uses `mask > 0` for the
optional point cloud; it does not reinterpret the mask as joint visibility.

`unproject_depth` interprets depth as axial camera Z. Depth from a different
exporter that stores ray distance must be converted before using this helper.

## Legacy pickle handling

`.data.pyd` uses Python pickle, normally a one-element list containing a dict
with NumPy arrays. The reader uses a restricted NumPy-global allowlist rather
than unrestricted `pickle.load`; arbitrary class imports and persistent
references are rejected. Numeric arrays, scalars, lists, dictionaries, strings,
and primitive values are supported. Object/structured/string arrays are rejected.
NumPy 1.x/2.x protocols 4/5 are supported; protocol 2 codecs globals are rejected.

This decoder is **not a sandbox against malicious resource exhaustion**. Read
files from the official release and verify its manifest checksums. TAR metadata
members are limited to 8 MiB and image members to 64 MiB. Files are never
extracted by the reader. Future releases can migrate annotations to JSON/NPZ,
but this toolkit's writer intentionally preserves the original model-compatible
pickle format.

