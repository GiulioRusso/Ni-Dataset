"""Label-safety of volume ops, bounding boxes, masking, remapping and brain-mask errors."""

import logging

import nibabel as nib
import numpy as np
import pytest
from conftest import save_nifti

import nidataset as nid


def _labels():
    data = np.zeros((8, 7, 6), dtype=np.uint8)
    data[1:4, 1:3, 1:3] = 1
    data[5:7, 4:6, 3:5] = 2
    return data


def _data(path):
    return np.asarray(nib.load(path).dataobj)


def test_crop_and_pad_keeps_labels_exact(tmp_path):
    src = save_nifti(tmp_path / "m.nii.gz", _labels())
    img = nib.load(nid.crop_and_pad(src, str(tmp_path / "o"), target_shape=(8, 8, 8)))
    out = np.asarray(img.dataobj)
    assert out.dtype == np.uint8
    assert dict(zip(*np.unique(out, return_counts=True))) == {0: 492, 1: 12, 2: 8}
    np.testing.assert_allclose(img.get_qform(), img.get_sform(), atol=1e-4)


def test_swap_views_keeps_labels_exact(tmp_path):
    src = save_nifti(tmp_path / "m.nii.gz", _labels())
    out = _data(nid.swap_nifti_views(src, str(tmp_path / "o"), "axial", "sagittal"))
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(np.unique(out), [0, 1, 2])


def test_crop_and_pad_then_bounding_boxes_finds_lesion(tmp_path):
    src = save_nifti(tmp_path / "m.nii.gz", _labels())
    cropped = nid.crop_and_pad(src, str(tmp_path / "o"), target_shape=(8, 8, 8))
    boxes = _data(nid.extract_bounding_boxes(cropped, str(tmp_path / "b"), volume_threshold=1))
    assert (boxes == 255).sum() == 12


def test_bounding_boxes_default_voxel_size_is_header_spacing(tmp_path):
    # 8 voxels of 2x3x4 mm = 192 mm3; the old fixed (3, 3, 3) default gave 216.
    data = np.zeros((6, 6, 6), dtype=np.uint8)
    data[1:3, 1:3, 1:3] = 1
    src = save_nifti(tmp_path / "masks" / "m.nii.gz", data)
    assert not _data(nid.extract_bounding_boxes(src, str(tmp_path / "a"), volume_threshold=200)).any()
    assert _data(nid.extract_bounding_boxes(src, str(tmp_path / "e"), (3, 3, 3), volume_threshold=200)).any()
    for threshold, count in ((200, "0"), (190, "1")):
        nid.extract_bounding_boxes_dataset(str(tmp_path / "masks"), str(tmp_path / "d"), volume_threshold=threshold)
        assert (tmp_path / "d" / "bounding_boxes_stats.csv").read_text().split()[-1] == f"TOTAL_BOUNDING_BOXES,{count}"


@pytest.mark.parametrize("threshold", [None, (100, 200)])
def test_brain_mask_without_foreground_raises(tmp_path, threshold):
    src = save_nifti(tmp_path / "z.nii.gz", np.zeros((6, 6, 6), np.float32))
    with pytest.raises(ValueError, match="no foreground"):
        nid.volume.generate_brain_mask(src, str(tmp_path / "o"), threshold=threshold)


def test_heatmap_warns_on_affine_mismatch(tmp_path, caplog):
    data = np.ones((3, 3, 3), np.float32)
    save_nifti(tmp_path / "in" / "a.nii.gz", data)
    save_nifti(tmp_path / "in" / "b.nii.gz", data, np.eye(4))
    with caplog.at_level(logging.WARNING, logger="nidataset"):
        nid.generate_heatmap_volume(str(tmp_path / "in"), str(tmp_path / "o"))
    assert "different affines" in caplog.text


@pytest.mark.parametrize(("outside", "dtype"), [(0, np.uint8), (-1000, np.int16), (0.5, np.float32)])
def test_apply_mask_values_and_dtype(tmp_path, outside, dtype):
    data = np.full((4, 4, 4), 7, dtype=np.uint8)
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[1:3, 1:3, 1:3] = 3
    src = save_nifti(tmp_path / "v.nii.gz", data)
    out = nid.volume.apply_mask(src, save_nifti(tmp_path / "k.nii.gz", mask), str(tmp_path / "o"), outside)
    assert out.endswith("v_masked.nii.gz")
    got = _data(out)
    assert got.dtype == dtype
    np.testing.assert_array_equal(got, np.where(mask > 0, 7, outside))


def test_apply_mask_shape_mismatch_and_dataset(tmp_path, caplog):
    data = np.ones((3, 3, 3), np.uint8)
    for name in ("a", "b", "c"):
        save_nifti(tmp_path / "scans" / f"{name}.nii.gz", data)
    save_nifti(tmp_path / "masks" / "a.nii.gz", data)
    save_nifti(tmp_path / "masks" / "b_mask.nii.gz", data)
    with caplog.at_level(logging.WARNING, logger="nidataset"):
        outs = nid.volume.apply_mask_dataset(str(tmp_path / "scans"), str(tmp_path / "masks"), str(tmp_path / "o"))
    assert len(outs) == 2 and "c.nii.gz" in caplog.text
    other = save_nifti(tmp_path / "other.nii.gz", np.ones((2, 3, 3), np.uint8))
    with pytest.raises(ValueError, match="Shape mismatch"):
        nid.volume.apply_mask(str(tmp_path / "scans" / "a.nii.gz"), other, str(tmp_path / "o"))


def test_remap_labels(tmp_path):
    data = _labels()
    src = save_nifti(tmp_path / "in" / "m.nii.gz", data)
    swapped = _data(nid.volume.remap_labels(src, str(tmp_path / "a"), mapping={"1": 2, "2": 1}))
    np.testing.assert_array_equal(swapped, np.select([data == 1, data == 2], [2, 1], 0))
    big = _data(nid.volume.remap_labels(src, str(tmp_path / "b"), mapping={1: 1000}))
    assert np.issubdtype(big.dtype, np.integer) and sorted(np.unique(big)) == [0, 2, 1000]
    (path,) = nid.volume.remap_labels_dataset(str(tmp_path / "in"), str(tmp_path / "c"), {2: 0}, binarize=True)
    assert path.endswith("m_remapped.nii.gz")
    np.testing.assert_array_equal(_data(path), (data == 1).astype(np.uint8))
    with pytest.raises(ValueError):
        nid.volume.remap_labels(src, str(tmp_path / "d"))
