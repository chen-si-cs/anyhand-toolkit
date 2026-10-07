"""Full-image projection in OpenCV camera coordinates, with metric depth."""

import numpy as np


def camera_intrinsics(annotation, image_shape):
    """Prefer stored K; otherwise use focal_length and the image centre.

    The legacy square-image shards use fx=fy=focal_length and cx=W/2, cy=H/2.
    For other exporters/non-square images, supply their authoritative K.
    """
    if "K" in annotation:
        K = np.asarray(annotation["K"], dtype=np.float64)
    else:
        focal = np.asarray(annotation["focal_length"], dtype=float).reshape(-1)
        if len(focal) not in (1, 2):
            raise ValueError("focal_length must be a scalar or [fx, fy]")
        fx, fy = (focal[0], focal[-1])
        height, width = image_shape[:2]
        centre = annotation.get("camera_center", [width / 2, height / 2])
        K = np.array([[fx, 0, centre[0]], [0, fy, centre[1]], [0, 0, 1]], dtype=float)
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Expected finite 3 x 3 camera intrinsics with positive focal lengths")
    if not np.allclose(K[2], [0, 0, 1]):
        raise ValueError("K must have last row [0, 0, 1]")
    return K


def project_points(points, K):
    """Project N x 3/4 camera-space points; z<=0 maps to NaN.

    X points right, Y down, Z forward. Input positions are already in camera
    coordinates; cam_t is not applied here. Confidence columns are ignored.
    """
    points = np.asarray(points, dtype=float)
    K = np.asarray(K, dtype=float)
    if points.ndim != 2 or points.shape[1] not in (3, 4) or K.shape != (3, 3):
        raise ValueError("Expected N x 3/4 points and 3 x 3 K")
    xyz = points[:, :3]
    uv = np.full((len(points), 2), np.nan)
    valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
    projected = xyz[valid] @ K.T
    uv[valid] = projected[:, :2] / projected[:, 2:3]
    return uv


def unproject_depth(depth_m, K, *, mask=None, stride=4):
    """Return Nx3 camera-space XYZ and Nx2 pixel coordinates for valid depth.

    Depth is axial Z, not Euclidean distance along the camera ray.
    """
    depth = np.asarray(depth_m)
    K = np.asarray(K, dtype=float)
    if depth.ndim != 2 or stride < 1 or not isinstance(stride, int) or K.shape != (3, 3):
        raise ValueError("Expected 2D depth, positive integer stride, and 3 x 3 K")
    if mask is not None and np.shape(mask) != depth.shape:
        raise ValueError("Mask shape must match depth")
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0)
    if mask is not None:
        valid &= np.asarray(mask)[::stride, ::stride] > 0
    pixels = np.column_stack([u[valid], v[valid]])
    rays = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(K).T
    xyz = rays * (z[valid] / rays[:, 2])[:, None]
    return xyz.astype(np.float32), pixels

