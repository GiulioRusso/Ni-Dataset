"""Shared load/save helpers: exact label values and orientation warnings."""

import logging

import nibabel as nib
import numpy as np
import pytest

from nidataset._helpers import find_mask, list_nifti_files, load_volume, save_volume, warn_if_not_xyz


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int64, np.float32, bool])
def test_save_volume_is_exact_under_an_integer_header(tmp_path, dtype):
    header = nib.Nifti1Header()
    header.set_data_dtype(np.uint8)
    data = np.arange(27).reshape(3, 3, 3).astype(dtype)
    out = save_volume(data, np.eye(4), header, str(tmp_path / "v.nii.gz"))
    img, back = load_volume(out)
    assert np.array_equal(back, data)
    assert img.get_data_dtype() not in (np.int64, np.uint64)


def test_appledouble_files_are_not_scans(tmp_path):
    for name in ("a.nii.gz", "._a.nii.gz"):
        (tmp_path / name).write_bytes(b"")
    assert list_nifti_files(str(tmp_path)) == ["a.nii.gz"]


@pytest.mark.parametrize("diag, warns", [((-1, 1, 1), False), (None, True)])
def test_warn_if_not_xyz(caplog, diag, warns):
    affine = np.diag([*diag, 1]) if diag else np.eye(4)[[1, 0, 2, 3]]
    with caplog.at_level(logging.WARNING, logger="nidataset"):
        warn_if_not_xyz(affine, "x.nii.gz")
    assert bool(caplog.records) is warns


def test_find_mask_priority(tmp_path):
    (tmp_path / "c").mkdir()
    # lowest priority first: each new file takes over from the previous one
    for rel in ("c/c_mask.nii.gz", "c_mask.nii.gz", "c.nii.gz"):
        (tmp_path / rel).write_bytes(b"")
        assert find_mask(str(tmp_path), "c.nii.gz") == str(tmp_path / rel)
    assert find_mask(str(tmp_path), "c.nii.gz", same_name=False) == str(tmp_path / "c_mask.nii.gz")
    assert find_mask(str(tmp_path), "d.nii.gz") is None
