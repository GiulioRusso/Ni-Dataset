"""Metrics, statistics masks, patient-aware splitting and volume metadata."""

import json
import logging

import numpy as np
import pandas as pd
import pytest
from conftest import save_nifti

from nidataset.analysis import (
    compare_volumes,
    compute_volume_statistics,
    split_dataset,
)
from nidataset.utility import dataset_images_info, volume_info

ZEROS = np.zeros((4, 4, 4), np.uint8)


def _voxel(*idx):
    data = ZEROS.copy()
    data[idx] = 1
    return data


def test_hausdorff_mm_uses_spacing(tmp_path, caplog):
    a = save_nifti(tmp_path / "a.nii.gz", _voxel(0, 0, 0))
    b = save_nifti(tmp_path / "b.nii.gz", _voxel(0, 0, 2))  # spacing along this axis: 4 mm
    res = compare_volumes(a, b, metrics=["hausdorff", "hausdorff_mm"])
    assert res == {"hausdorff": 2.0, "hausdorff_mm": 8.0}
    assert "different affines" not in caplog.text
    c = save_nifti(tmp_path / "c.nii.gz", _voxel(0, 0, 0), np.eye(4))
    compare_volumes(a, c, metrics=["dice"])
    assert "different affines" in caplog.text
    small = save_nifti(tmp_path / "s.nii.gz", np.ones((2, 2, 2), np.uint8))
    with pytest.raises(ValueError, match="mask"):
        compare_volumes(a, b, mask_path=small)


def test_statistics_mask_lookup(tmp_path, caplog):
    data = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    for name in ("same", "suffix", "nomask"):
        save_nifti(tmp_path / "in" / f"{name}.nii.gz", data)
    save_nifti(tmp_path / "m" / "same.nii.gz", _voxel(0, 0, 1))
    save_nifti(tmp_path / "m" / "suffix_mask.nii.gz", _voxel(0, 0, 2))
    out = compute_volume_statistics(str(tmp_path / "in"), str(tmp_path / "m"), output_path=str(tmp_path / "o"))
    df = pd.read_csv(out)
    assert dict(zip(df["FILENAME"], df["MEAN"])) == {"same.nii.gz": 1.0, "suffix.nii.gz": 2.0}
    assert "nomask.nii.gz" in caplog.text
    scan = str(tmp_path / "in" / "same.nii.gz")
    with pytest.raises(ValueError, match="empty"):
        compute_volume_statistics(scan, save_nifti(tmp_path / "empty.nii.gz", ZEROS))
    with pytest.raises(ValueError, match="shape"):
        compute_volume_statistics(scan, save_nifti(tmp_path / "small.nii.gz", np.ones((2, 2, 2), np.uint8)))


def test_stats_and_compare_output_path_rules(tmp_path):
    a = save_nifti(tmp_path / "in" / "a.nii.gz", _voxel(0, 0, 0))
    folder, out = str(tmp_path / "in"), str(tmp_path / "o")
    for call in (
        lambda: compute_volume_statistics(folder),
        lambda: compute_volume_statistics(a, output_path=out),
        lambda: compare_volumes(folder, folder),
        lambda: compare_volumes(folder, folder, mask_path=a, output_path=out),
        lambda: compare_volumes(a, a, output_path=out),
    ):
        with pytest.raises(ValueError):
            call()


def test_split_by_patient_with_masks(tmp_path, caplog):
    for p in range(5):
        for scan in range(3):
            save_nifti(tmp_path / "in" / f"pat{p}_s{scan}.nii.gz", ZEROS)
            if (p, scan) != (0, 0):
                save_nifti(tmp_path / "m" / f"pat{p}_s{scan}_mask.nii.gz", ZEROS)
    out = tmp_path / "o"
    splits = split_dataset(
        str(tmp_path / "in"),
        str(out),
        (0.6, 0.2, 0.2),
        copy_files=True,
        patient_regex=r"(pat\d+)_",
        mask_folder=str(tmp_path / "m"),
    )
    assert [len(splits[k]) for k in ("train", "val", "test")] == [9, 3, 3]
    for subset, files in splits.items():
        others = {f[:4] for k, v in splits.items() if k != subset for f in v}
        assert not others & {f[:4] for f in files}
        assert sorted(p.name for p in (out / subset).glob("*.nii.gz")) == sorted(files)
        expected = sorted(f.replace(".nii.gz", "_mask.nii.gz") for f in files if f != "pat0_s0.nii.gz")
        assert sorted(p.name for p in (out / subset / "masks").iterdir()) == expected
    assert "No mask found for pat0_s0" in caplog.text
    with pytest.raises(ValueError, match="pat0_s0"):
        split_dataset(str(tmp_path / "in"), str(out), patient_regex=r"^case\d+")


def test_split_validation_and_empty_subset(tmp_path, caplog):
    save_nifti(tmp_path / "in" / "a.nii.gz", ZEROS)
    with pytest.raises(ValueError, match="3 values"):
        split_dataset(str(tmp_path / "in"), str(tmp_path / "o"), ratios=(0.5, 0.2))
    with caplog.at_level(logging.WARNING):
        split_dataset(str(tmp_path / "in"), str(tmp_path / "o"), ratios=(0.5, 0.5, 0.0))
    assert "'train' is empty" in caplog.text and "'test' is empty" not in caplog.text


def test_info_reports_on_disk_dtype_and_volume_info(tmp_path):
    data = np.full((4, 5, 6), -7, np.int16)
    data[0, 0, 0] = 9
    path = save_nifti(tmp_path / "in" / "v.nii.gz", data)
    (row,) = dataset_images_info(str(tmp_path / "in"), str(tmp_path / "o"))
    assert str(row[3]) == "int16"
    info = volume_info(path)
    assert json.loads(json.dumps(info)) == info
    assert info == {
        "file": "v.nii.gz",
        "shape": [4, 5, 6],
        "spacing": [2.0, 3.0, 4.0],
        "orientation": "RPS",
        "dtype": "int16",
        "min": -7,
        "max": 9,
        "size_mm": [8.0, 15.0, 24.0],
        "sform_code": 2,
        "qform_code": 0,
    }
