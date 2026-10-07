"""Optional PyTorch iterable adapter; requires torch in the model environment.

    python examples/pytorch_loader.py /path/to/shards

Decode one sample at a time and partition shards across distributed ranks and
DataLoader workers. Training-specific crops/augmentation belong in your model.
"""

import argparse
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from anyhand_toolkit import iter_samples


class AnyHandDataset(IterableDataset):
    def __init__(self, shards, *, rank=0, world_size=1):
        self.shards = shards
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        worker = get_worker_info()
        local_id = worker.id if worker else 0
        local_count = worker.num_workers if worker else 1
        worker_id = self.rank * local_count + local_id
        total_workers = self.world_size * local_count
        for sample in iter_samples(self.shards, worker_id=worker_id, num_workers=total_workers):
            meta = sample.annotation
            yield {"uid": sample.uid,
                   "image": torch.from_numpy(sample.rgb.copy()).permute(2, 0, 1).float() / 255,
                   "depth_m": torch.from_numpy(sample.depth_m.copy()) if sample.depth_m is not None else None,
                   "keypoints_2d": torch.from_numpy(np.asarray(meta["keypoints_2d"]).copy()),
                   "keypoints_3d": torch.from_numpy(np.asarray(meta["keypoints_3d"]).copy())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("shards", nargs="+")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    # batch_size=None permits variable image sizes and absent depth.
    loader = DataLoader(AnyHandDataset(args.shards), batch_size=None, num_workers=args.workers)
    for index, sample in enumerate(loader):
        print(sample["uid"], tuple(sample["image"].shape), tuple(sample["keypoints_3d"].shape))
        if index == 4:
            break

