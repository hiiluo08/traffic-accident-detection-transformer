# ruff: noqa: E402

import pytest

h5py = pytest.importorskip("h5py")
np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from traffic_accident.data.hdf5_dataset import AccidentHDF5Dataset, collate_fn


def write_sample_h5(path):
    with h5py.File(path, "w") as h5f:
        h5f.create_group("features")
        h5f.create_group("bboxes")
        h5f.create_group("flow_mags")
        h5f.create_group("physical_dynamics")
        metadata = h5f.create_group("metadata")
        h5f["features"].create_dataset("video_1", data=np.ones((4, 1538), dtype=np.float32))
        h5f["bboxes"].create_dataset("video_1", data=b"[]")
        h5f["flow_mags"].create_dataset("video_1", data=b"[]")
        h5f["physical_dynamics"].create_dataset("video_1", data=np.zeros((4, 2), dtype=np.float32))
        meta = metadata.create_group("video_1")
        meta.create_dataset("peak_frame", data=10)
        meta.create_dataset("bbox_x", data=1.25)
        meta.create_dataset("bbox_y", data=-0.25)
        meta.create_dataset("crash_type", data=2)
        meta.create_dataset("is_synthetic", data=False)


def test_hdf5_dataset_pads_and_clamps_spatial_target(tmp_path):
    h5_path = tmp_path / "sample.h5"
    write_sample_h5(h5_path)

    dataset = AccidentHDF5Dataset(h5_path, ["video_1"], max_len=6)
    features, temp, spat, cls_lbl, mask, vid, start_idx = dataset[0]

    assert features.shape == (6, 1538)
    assert temp.shape == (6,)
    assert torch.equal(spat, torch.tensor([1.0, 0.0]))
    assert cls_lbl.item() == 2
    assert mask.tolist() == [False, False, False, False, True, True]
    assert vid == "video_1"
    assert start_idx.item() == 0


def test_collate_fn_stacks_tensor_fields(tmp_path):
    h5_path = tmp_path / "sample.h5"
    write_sample_h5(h5_path)

    dataset = AccidentHDF5Dataset(h5_path, ["video_1"], max_len=6)
    batch = collate_fn([dataset[0], dataset[0]])

    assert batch[0].shape == (2, 6, 1538)
    assert batch[1].shape == (2, 6)
    assert batch[2].shape == (2, 2)
    assert batch[3].shape == (2,)
    assert batch[4].shape == (2, 6)
    assert batch[5] == ("video_1", "video_1")
    assert batch[6].shape == (2,)


def test_hdf5_dataset_centers_and_truncates_around_peak(tmp_path):
    h5_path = tmp_path / "sample_truncated.h5"
    total_len = 10
    feat_dim = 1538
    max_len = 6
    peak_frame = 20
    frame_sample_rate = 2

    features = np.zeros((total_len, feat_dim), dtype=np.float32)
    features[:, 0] = np.arange(total_len, dtype=np.float32)

    with h5py.File(h5_path, "w") as h5f:
        h5f.create_group("features")
        h5f.create_group("bboxes")
        h5f.create_group("flow_mags")
        h5f.create_group("physical_dynamics")
        metadata = h5f.create_group("metadata")

        h5f["features"].create_dataset("video_1", data=features)
        h5f["bboxes"].create_dataset("video_1", data=b"[]")
        h5f["flow_mags"].create_dataset("video_1", data=b"[]")
        h5f["physical_dynamics"].create_dataset("video_1", data=np.zeros((total_len, 2), dtype=np.float32))

        meta = metadata.create_group("video_1")
        meta.create_dataset("peak_frame", data=peak_frame)
        meta.create_dataset("bbox_x", data=0.5)
        meta.create_dataset("bbox_y", data=0.5)
        meta.create_dataset("crash_type", data=1)
        meta.create_dataset("is_synthetic", data=False)

    dataset = AccidentHDF5Dataset(
        h5_path,
        ["video_1"],
        frame_sample_rate=frame_sample_rate,
        max_len=max_len,
        sigma=1.0,
    )
    cropped_features, temp_lbl, *_rest, start_idx = dataset[0]

    peak_idx = peak_frame // frame_sample_rate
    expected_start_idx = min(max(peak_idx - max_len // 2, 0), total_len - max_len)

    assert start_idx.item() == expected_start_idx
    assert cropped_features[:, 0].tolist() == list(range(expected_start_idx, expected_start_idx + max_len))

    adjusted_peak = peak_idx - expected_start_idx
    assert temp_lbl.argmax().item() == adjusted_peak
