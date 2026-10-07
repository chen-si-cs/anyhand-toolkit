from dataclasses import replace
import io
import pickle
import tarfile
import numpy as np
import pytest
from anyhand_toolkit import Shard, iter_samples, write_shard, camera_intrinsics, project_points, unproject_depth
from anyhand_toolkit.metadata import loads_metadata, MetadataError
from anyhand_toolkit.cli import main


def test_roundtrip_and_units(tmp_path, sample):
    path = tmp_path / "000000.tar"
    write_shard(path, [sample])
    with Shard(path) as shard:
        assert len(shard) == 1 and shard.keys == (sample.key,)
        actual = shard[0]
        np.testing.assert_array_equal(actual.rgb, sample.rgb)
        np.testing.assert_array_equal(actual.depth_raw, sample.depth_raw)
        np.testing.assert_array_equal(actual.mask, sample.mask)
        np.testing.assert_array_equal(actual.annotation["keypoints_3d"], sample.annotation["keypoints_3d"])
        assert actual.depth_raw.dtype == np.uint16
        assert np.isnan(actual.depth_m[0, 0])
        assert actual.depth_m[1, 1] == pytest.approx(1)
        assert actual.depth_m.dtype == np.float32
        assert actual.uid.endswith("::00000000")
    assert len(list(iter_samples(path))) == 1
    assert main(["validate", str(path)]) == 0


def test_projection_uses_camera_space_without_cam_t(sample):
    K = camera_intrinsics(sample.annotation, sample.rgb.shape)
    uv = project_points(sample.annotation["keypoints_3d"], K)
    np.testing.assert_allclose(uv, sample.annotation["keypoints_2d"][:, :2], atol=1e-6)
    assert np.isnan(project_points([[1, 2, 0], [1, 2, -1]], K)).all()


def test_unproject_roundtrip_and_mask(sample):
    K = camera_intrinsics(sample.annotation, sample.rgb.shape)
    mask = sample.mask.copy()
    mask[1, 1] = 0
    xyz, pixels = unproject_depth(sample.depth_m, K, mask=mask, stride=1)
    assert len(xyz) == 46
    np.testing.assert_allclose(project_points(xyz, K), pixels, atol=1e-6)
    assert np.all(xyz[:, 2] == 1)


def test_K_and_nonsquare_focal(sample):
    np.testing.assert_allclose(camera_intrinsics({"focal_length": [100, 200]}, (6, 8, 3)),
                               [[100, 0, 4], [0, 200, 3], [0, 0, 1]])
    K = np.array([[100, 1, 4], [0, 100, 3], [0, 0, 1]])
    np.testing.assert_array_equal(camera_intrinsics({"K": K}, sample.rgb.shape), K)
    with pytest.raises(ValueError):
        camera_intrinsics({"focal_length": -1}, sample.rgb.shape)


def test_worker_partition_and_identity(tmp_path, sample):
    for i in range(5):
        write_shard(tmp_path / f"{i:06d}.tar", [sample])
    workers = [list(iter_samples(tmp_path, worker_id=i, num_workers=2)) for i in range(2)]
    assert [len(w) for w in workers] == [3, 2]
    assert len({s.uid for w in workers for s in w}) == 5
    with pytest.raises(ValueError):
        list(iter_samples(tmp_path, worker_id=2, num_workers=2))
    with pytest.raises(FileNotFoundError):
        list(iter_samples(tmp_path / "absent*.tar"))


def test_writer_refuses_overwrite_and_bad_data(tmp_path, sample):
    path = tmp_path / "out.tar"
    write_shard(path, [sample])
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_shard(path, [sample])
    assert path.read_bytes() == original
    with pytest.raises(ValueError):
        write_shard(tmp_path / "duplicate.tar", [sample, sample])
    assert not (tmp_path / "duplicate.tar").exists()
    with pytest.raises(ValueError):
        write_shard(tmp_path / "bad.tar", [replace(sample, depth_raw=sample.depth_raw.astype(float))])
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize("protocol", [2, 4, 5])
def test_numpy_metadata_protocols(sample, protocol):
    # Protocol 2 uses a codecs global to represent byte strings and is intentionally rejected.
    payload = pickle.dumps(sample.annotations, protocol=protocol)
    if protocol == 2:
        with pytest.raises(MetadataError):
            loads_metadata(payload)
    else:
        labels = loads_metadata(payload)
        np.testing.assert_array_equal(labels[0]["betas"], sample.annotation["betas"])


def test_reject_arbitrary_pickle_globals_and_object_arrays():
    with pytest.raises(MetadataError, match="Unsupported pickle global"):
        loads_metadata(b"cos\nsystem\n.")
    with pytest.raises(MetadataError):
        loads_metadata(pickle.dumps([{"unsafe": np.array([object()], dtype=object)}]))
    with pytest.raises(MetadataError):
        loads_metadata(b"corrupt")


def test_interleaved_reader_has_explicit_failure(tmp_path, sample):
    original = tmp_path / "source.tar"
    write_shard(original, [sample, replace(sample, key="00000001")])
    with tarfile.open(original) as src:
        members = src.getmembers()
        data = [(m.name, src.extractfile(m).read()) for m in members]
    interleaved = tmp_path / "interleaved.tar"
    with tarfile.open(interleaved, "w") as out:
        for index in [0, 4, 1, 5, 2, 6, 3, 7]:
            name, payload = data[index]
            m = tarfile.TarInfo(name)
            m.size = len(payload)
            out.addfile(m, io.BytesIO(payload))
    with Shard(interleaved) as src:
        assert len(src) == 2
        assert src[0].key == sample.key
    with pytest.raises(ValueError):
        list(iter_samples(interleaved))


def test_shard_rejects_paths_links_and_outer_tars(tmp_path):
    for index, name in enumerate(["../x.jpg", "inner.tar", "directory/x.jpg"]):
        path = tmp_path / f"bad{index}.tar"
        with tarfile.open(path, "w") as out:
            m = tarfile.TarInfo(name)
            m.size = 1
            out.addfile(m, io.BytesIO(b"x"))
        with pytest.raises(ValueError):
            Shard(path)


def test_missing_depth_and_scale(sample):
    assert replace(sample, depth_raw=None).depth_m is None
    meta = dict(sample.annotation)
    meta.pop("depth_scale_to_m")
    with pytest.raises(ValueError, match="Missing depth_scale"):
        replace(sample, annotations=[meta]).depth_m
    with pytest.raises(ValueError, match="Multiple hands"):
        replace(sample, annotations=[meta, meta]).annotation


def test_visualization(sample):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from anyhand_toolkit.visualization import plot_sample, plot_hand_crop, plot_hand_3d, projection_error
    assert max(projection_error(sample)) < 1e-5
    fig = plot_sample(sample)
    assert len(fig.axes) == 5
    plt.close(fig)
    crop = plot_hand_crop(sample)
    assert len(crop.axes) == 3
    plt.close(crop)
    interactive = plot_hand_3d(sample, point_cloud=True, stride=1)
    assert len(interactive.data) == 6

