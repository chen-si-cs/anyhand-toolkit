"""Optional Matplotlib previews and interactive Plotly 3D views."""

import numpy as np
from .geometry import camera_intrinsics, project_points, unproject_depth

# The original AnyHand evaluation loader uses this wrist/five-finger topology.
FINGER_CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
                 (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
FINGER_COLORS = ("#e76f51", "#e9c46a", "#2a9d8f", "#457b9d", "#9b5de5")


def draw_keypoints(ax, keypoints, *, annotate=False, linestyle="-", alpha=1):
    points = np.asarray(keypoints)
    if points.ndim != 2 or points.shape[0] != 21 or points.shape[1] not in (2, 3):
        raise ValueError("Expected 21 x 2/3 image keypoints")
    valid = np.isfinite(points[:, :2]).all(axis=1)
    if points.shape[1] == 3:
        valid &= points[:, 2] > 0
    for chain, color in zip(FINGER_CHAINS, FINGER_COLORS):
        for a, b in zip(chain[:-1], chain[1:]):
            if valid[a] and valid[b]:
                ax.plot(points[[a, b], 0], points[[a, b], 1], color=color,
                        linewidth=2, linestyle=linestyle, alpha=alpha)
        ids = [i for i in chain[1:] if valid[i]]
        ax.scatter(points[ids, 0], points[ids, 1], color=color, s=18, alpha=alpha)
    if valid[0]:
        ax.scatter(*points[0, :2], color="white", edgecolor="black", s=25)
    if annotate:
        for i in np.flatnonzero(valid):
            ax.annotate(str(i), points[i, :2], color="white", fontsize=8,
                        xytext=(3, 3), textcoords="offset points",
                        bbox=dict(facecolor="black", alpha=.45, pad=.5, edgecolor="none"))


def projection_error(sample, *, annotation_index=0):
    meta = sample.annotations[annotation_index]
    stored = np.asarray(meta["keypoints_2d"])
    xyz = np.asarray(meta["keypoints_3d"])
    projected = project_points(xyz, camera_intrinsics(meta, sample.rgb.shape))
    valid = np.isfinite(projected).all(axis=1) & np.isfinite(stored[:, :2]).all(axis=1)
    if stored.shape[1] > 2:
        valid &= stored[:, 2] > 0
    if xyz.shape[1] > 3:
        valid &= xyz[:, 3] > 0
    errors = np.linalg.norm(projected[valid] - stored[valid, :2], axis=1)
    return errors


def plot_sample(sample, *, annotation_index=0, annotate=True):
    """RGB/labels, metric depth, mask, and projected 3D labels."""
    import matplotlib.pyplot as plt
    meta = sample.annotations[annotation_index]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), constrained_layout=True)
    axes[0].imshow(sample.rgb)
    draw_keypoints(axes[0], meta["keypoints_2d"], annotate=annotate)
    axes[0].set_title("RGB + stored 2D joints")
    depth = sample.depth_m
    if depth is not None:
        finite = depth[np.isfinite(depth)]
        vmin, vmax = np.percentile(finite, [2, 98]) if len(finite) else (0, 1)
        image = axes[1].imshow(np.ma.masked_invalid(depth), cmap="viridis", vmin=vmin, vmax=vmax)
        fig.colorbar(image, ax=axes[1], fraction=.046, label="Depth (m)")
        axes[1].set_title("Metric depth (2–98% display range)")
    else:
        axes[1].set_title("Depth unavailable")
    if sample.mask is not None:
        axes[2].imshow(sample.mask, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Mask" if sample.mask is not None else "Mask unavailable")
    axes[3].imshow(sample.rgb)
    projected = project_points(meta["keypoints_3d"], camera_intrinsics(meta, sample.rgb.shape))
    draw_keypoints(axes[3], meta["keypoints_2d"], alpha=.35)
    confidence = np.asarray(meta["keypoints_3d"])
    if confidence.shape[1] > 3:
        projected = np.column_stack([projected, confidence[:, 3]])
    draw_keypoints(axes[3], projected, linestyle="--")
    errors = projection_error(sample, annotation_index=annotation_index)
    axes[3].set_title(f"3D → 2D: mean error {errors.mean():.4f} px" if len(errors) else "No valid projections")
    height, width = sample.rgb.shape[:2]
    for ax in axes:
        ax.set_xlim(-.5, width - .5)
        ax.set_ylim(height - .5, -.5)
        ax.set_axis_off()
    fig.suptitle(f"{sample.key} · {'right' if meta.get('right') else 'left'} hand", fontsize=14)
    return fig


def plot_hand_crop(sample, *, annotation_index=0, padding=16):
    """Magnify the labelled hand while keeping full-image pixel coordinates."""
    import matplotlib.pyplot as plt
    points = np.asarray(sample.annotations[annotation_index]["keypoints_2d"])
    valid = np.isfinite(points[:, :2]).all(axis=1)
    if points.shape[1] > 2:
        valid &= points[:, 2] > 0
    if not valid.any():
        raise ValueError("No valid image keypoints for a crop")
    height, width = sample.rgb.shape[:2]
    x0, y0 = np.maximum(np.floor(points[valid, :2].min(axis=0) - padding), [0, 0]).astype(int)
    x1, y1 = np.minimum(np.ceil(points[valid, :2].max(axis=0) + padding), [width, height]).astype(int)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Keypoint crop does not intersect the image")
    extent = (x0 - .5, x1 - .5, y1 - .5, y0 - .5)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
    axes[0].imshow(sample.rgb[y0:y1, x0:x1], extent=extent)
    draw_keypoints(axes[0], points, annotate=True)
    axes[0].set_title("Hand detail · joint indices")
    if sample.depth_m is not None:
        depth = sample.depth_m[y0:y1, x0:x1].copy()
        if sample.mask is not None:
            depth[sample.mask[y0:y1, x0:x1] == 0] = np.nan
        im = axes[1].imshow(np.ma.masked_invalid(depth), extent=extent, cmap="viridis")
        fig.colorbar(im, ax=axes[1], fraction=.046, label="Depth (m)")
        axes[1].set_title("Foreground metric depth")
    else:
        axes[1].set_title("Depth unavailable")
    for ax in axes:
        ax.set_xlim(x0 - .5, x1 - .5)
        ax.set_ylim(y1 - .5, y0 - .5)
        ax.set_xlabel("Full-image u (pixels)")
        ax.set_ylabel("Full-image v (pixels)")
    return fig


def plot_hand_3d(sample, *, annotation_index=0, point_cloud=False, stride=8):
    """Interactive camera-space skeleton, optionally with masked depth points.

    Drag to rotate; hover over joints for index and metric coordinates.
    """
    import plotly.graph_objects as go
    meta = sample.annotations[annotation_index]
    joints = np.asarray(meta["keypoints_3d"])
    if joints.shape[0] != 21 or joints.ndim != 2 or joints.shape[1] not in (3, 4):
        raise ValueError("Expected 21 x 3/4 camera-space joints")
    valid = np.isfinite(joints[:, :3]).all(axis=1)
    if joints.shape[1] == 4:
        valid &= joints[:, 3] > 0
    fig = go.Figure()
    if point_cloud and sample.depth_m is not None:
        K = camera_intrinsics(meta, sample.rgb.shape)
        xyz, pixels = unproject_depth(sample.depth_m, K, mask=sample.mask, stride=stride)
        colors = sample.rgb[pixels[:, 1], pixels[:, 0]]
        fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers",
                                  marker=dict(size=2, color=[f"rgb({r},{g},{b})" for r, g, b in colors], opacity=.45),
                                  name="Depth surface", hoverinfo="skip"))
    for index, (chain, color) in enumerate(zip(FINGER_CHAINS, FINGER_COLORS)):
        coords = joints[list(chain), :3].copy()
        coords[~valid[list(chain)]] = np.nan
        fig.add_trace(go.Scatter3d(x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
                                  mode="lines+markers", name=f"Finger {index + 1}",
                                  line=dict(color=color, width=6), marker=dict(size=4, color=color),
                                  text=[f"Joint {i}" for i in chain],
                                  hovertemplate="%{text}<br>X=%{x:.4f} m<br>Y=%{y:.4f} m<br>Z=%{z:.4f} m<extra></extra>"))
    fig.update_layout(title=f"{sample.key} · camera-space joints and depth",
                      scene=dict(xaxis_title="X right (m)", yaxis_title="Y down (m)",
                                 zaxis_title="Z forward (m)", aspectmode="data",
                                 camera=dict(up=dict(x=0, y=-1, z=0), eye=dict(x=.8, y=-.7, z=-1.3))),
                      height=650, margin=dict(l=0, r=0, t=50, b=0))
    return fig

