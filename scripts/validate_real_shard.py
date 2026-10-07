"""Validate every sample and report camera reprojection error on a real shard."""

import argparse
import json
import numpy as np
from anyhand_toolkit import Shard, iter_samples
from anyhand_toolkit.visualization import projection_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shard")
    parser.add_argument("--max-error", type=float, default=.1, help="Maximum reprojection error in pixels")
    args = parser.parse_args()
    count, pixels, sum_error, worst = 0, 0, 0., 0.
    with Shard(args.shard) as shard:
        indexed_count = len(shard)
        first = shard[0]
    for sample in iter_samples(args.shard):
        assert sample.rgb.dtype == np.uint8
        if sample.depth_raw is not None:
            assert sample.depth_raw.dtype == np.uint16
            assert sample.depth_m.dtype == np.float32
        for index, meta in enumerate(sample.annotations):
            assert np.shape(meta["keypoints_2d"]) in {(21, 2), (21, 3)}
            assert np.shape(meta["keypoints_3d"]) in {(21, 3), (21, 4)}
            errors = projection_error(sample, annotation_index=index)
            if len(errors):
                sum_error += float(errors.sum())
                worst = max(worst, float(errors.max()))
                pixels += len(errors)
        count += 1
    assert count == indexed_count
    if not count or not pixels:
        raise ValueError("No samples or valid joint projections")
    report = dict(samples=count, projected_joints=pixels, image_shape=list(first.rgb.shape),
                  mean_reprojection_error_px=sum_error / pixels, max_reprojection_error_px=worst)
    print(json.dumps(report, indent=2))
    if worst > args.max_error:
        raise ValueError(f"Reprojection error exceeds {args.max_error} px")


if __name__ == "__main__":
    main()

