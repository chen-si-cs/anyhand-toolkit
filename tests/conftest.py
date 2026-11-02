import io
import pickle
import tarfile

import numpy as np
import pytest
from PIL import Image
from anyhand_toolkit import Sample


@pytest.fixture
def sample():
    xyz = np.column_stack([np.linspace(-.02, .02, 21), np.linspace(-.03, .03, 21), np.ones(21)])
    uv = xyz[:, :2] * 100 + [4, 3]
    meta = dict(keypoints_2d=np.column_stack([uv, np.ones(21)]).astype(np.float32),
                keypoints_3d=np.column_stack([xyz, np.ones(21)]).astype(np.float32),
                joints_3d=xyz.astype(np.float32), focal_length=np.float64(100),
                depth_scale_to_m=.001, depth_invalid_code=0, depth_unit="mm", right=True,
                cam_t=np.array([10, 20, 30], dtype=np.float32),
                betas=np.zeros(10, dtype=np.float32), hand_pose=np.zeros(48, dtype=np.float32))
    depth = np.full((6, 8), 1000, dtype=np.uint16)
    depth[0, 0] = 0
    return Sample("00000000", np.full((6, 8, 3), 120, dtype=np.uint8), depth,
                  np.full((6, 8), 255, dtype=np.uint8), [meta])



@pytest.fixture
def make_shard():
    def create(path, samples):
        with tarfile.open(path, "w") as archive:
            for sample in samples:
                fields = {".data.pyd": pickle.dumps(sample.annotations, protocol=4)}
                for suffix, array in ((".png", sample.rgb), (".depth.png", sample.depth_raw), (".mask.png", sample.mask)):
                    if array is not None:
                        stream = io.BytesIO()
                        Image.fromarray(array).save(stream, format="PNG")
                        fields[suffix] = stream.getvalue()
                for suffix, payload in fields.items():
                    member = tarfile.TarInfo(sample.key + suffix)
                    member.size = len(payload)
                    archive.addfile(member, io.BytesIO(payload))
        return path
    return create
