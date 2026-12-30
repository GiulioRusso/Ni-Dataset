"""The shared folder loop: file vs folder return, skipping bad files, re-raising when all fail."""

import inspect
import os

import numpy as np
import pytest
from conftest import save_nifti

import nidataset as nid


def _folder(tmp_path, good=2, bad=0):
    for i in range(good):
        save_nifti(tmp_path / "in" / f"good{i}.nii.gz", np.ones((3, 3, 3), np.uint8))
    for i in range(bad):
        (tmp_path / "in" / f"bad{i}.nii.gz").write_bytes(b"not a nifti")
    return str(tmp_path / "in")


def test_file_returns_path_and_folder_returns_list(tmp_path):
    folder = _folder(tmp_path)
    one = nid.flip_volume(os.path.join(folder, "good0.nii.gz"), str(tmp_path / "a"))
    assert isinstance(one, str)
    assert len(nid.flip_volume(folder, str(tmp_path / "b"))) == 2
    assert len(nid.flip_volume(nii_path=folder, output_path=str(tmp_path / "c"), axis=1)) == 2
    assert list(inspect.signature(nid.flip_volume).parameters) == ["nii_path", "output_path", "axis", "debug"]


@pytest.mark.parametrize("func", [nid.flip_volume, nid.generate_brain_mask, nid.crop_and_pad, nid.mip])
def test_bad_file_is_skipped(tmp_path, caplog, func):
    assert len(func(_folder(tmp_path, bad=1), str(tmp_path / "o"))) == 2
    assert "bad0.nii.gz" in caplog.text


def test_all_failures_reraise_the_first_error(tmp_path):
    folder = _folder(tmp_path)
    with pytest.raises(ValueError, match="axis"):
        nid.flip_volume(folder, str(tmp_path / "o"), axis=7)
    with pytest.raises(ValueError, match="interpolation"):
        nid.resample_to_spacing(folder, str(tmp_path / "o"), interpolation="cubic")


def test_missing_paths_raise(tmp_path):
    (tmp_path / "empty").mkdir()
    for path in ("empty", "missing", "missing.nii.gz"):
        with pytest.raises(FileNotFoundError):
            nid.flip_volume(str(tmp_path / path), str(tmp_path / "o"))


def test_missing_companions_are_skipped_not_raised(tmp_path, caplog):
    folder = _folder(tmp_path)
    (tmp_path / "masks").mkdir()
    masks = str(tmp_path / "masks")
    assert nid.apply_mask(folder, masks, str(tmp_path / "a")) == []
    assert nid.overlay_mask_on_volume(folder, masks, str(tmp_path / "b")) == []
    assert nid.register_CTA(folder, masks, "t", "tm", str(tmp_path / "c")) == []
    assert "good0" in caplog.text
