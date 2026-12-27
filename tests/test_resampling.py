"""Resampling geometry, interpolation and edge behaviour."""

import itertools

import nibabel as nib
import numpy as np
import pytest
from conftest import AFFINE, save_nifti

from nidataset.preprocessing import resample_to_spacing, resample_to_spacing_dataset, resampling, resampling_dataset

SHAPE = (14, 12, 10)


def _both(src, out, size=(21, 9, 17), spacing=(1.5, 2.0, 2.5), **kwargs):
    return [
        resampling(src, str(out / "a"), size, **kwargs),
        resample_to_spacing(src, str(out / "b"), spacing, **kwargs),
    ]


def _corners(path):
    """World positions of the outer corners of the field of view."""
    img = nib.load(path)
    ijk = np.array(list(itertools.product(*[(-0.5, n - 0.5) for n in img.shape])))
    return ijk @ img.affine[:3, :3].T + img.affine[:3, 3]


def _centroid(path):
    img = nib.load(path)
    data = img.get_fdata()
    ijk = [(np.indices(data.shape)[a] * data).sum() / data.sum() for a in range(3)]
    return img.affine[:3, :3] @ ijk + img.affine[:3, 3]


def test_field_of_view_and_blob_stay_in_place(tmp_path):
    grid = np.indices(SHAPE)
    blob = 100 * np.exp(-sum((grid[i] - c) ** 2 for i, c in enumerate((6, 5, 4))) / (2 * 1.5**2))
    src = save_nifti(tmp_path / "v.nii.gz", blob.astype(np.float32))
    # 14*2 x 12*3 x 10*4 mm: these sizes and spacings divide the field of view exactly
    for out in _both(src, tmp_path, size=(28, 9, 20), spacing=(1.0, 4.0, 2.0)):
        np.testing.assert_allclose(_corners(out), _corners(src), atol=1e-4)
        np.testing.assert_allclose(_centroid(out), _centroid(src), atol=0.15)


def test_spacing_is_exact_size_rounded_and_centred(tmp_path):
    src = save_nifti(tmp_path / "v.nii.gz", np.zeros(SHAPE, np.float32))
    out = resample_to_spacing(src, str(tmp_path / "o"), 3.0)
    assert out.endswith("v_resampled_spacing.nii.gz")
    img = nib.load(out)
    assert img.shape == (9, 12, 13)  # 28/3, 36/3, 40/3
    np.testing.assert_allclose(img.header.get_zooms(), (3, 3, 3))
    np.testing.assert_allclose(_corners(out).mean(0), _corners(src).mean(0), atol=1e-4)
    assert nib.load(resample_to_spacing(src, str(tmp_path / "big"), 1000)).shape == (1, 1, 1)
    for bad in (0, (1, 2), -1.0):
        with pytest.raises(ValueError, match="spacing"):
            resample_to_spacing(src, str(tmp_path / "o"), bad)


@pytest.mark.parametrize("factor", [2, 3])
@pytest.mark.parametrize("hole", [False, True])
def test_no_dark_border(tmp_path, factor, hole):
    data = np.full((12, 12, 12), 500, np.int16)
    if hole:
        data[6, 6, 6] = 0
    src = save_nifti(tmp_path / "v.nii.gz", data)
    for interpolation in ("bspline", "linear", "nearest"):
        for out in (
            resampling(src, str(tmp_path / "a"), (12 * factor,) * 3, interpolation=interpolation),
            resample_to_spacing(src, str(tmp_path / "b"), np.array([2, 3, 4]) / factor, interpolation),
        ):
            got = np.asarray(nib.load(out).dataobj)
            assert got.dtype == np.int16
            for axis in range(3):
                faces = np.take(got, [0, -1], axis=axis)
                np.testing.assert_allclose(faces, 500, atol=1, err_msg=f"{interpolation} {out}")


def test_nearest_keeps_labels(tmp_path):
    data = np.zeros(SHAPE, np.uint8)
    data[2:6, 2:6, 2:6] = 3
    data[8:12, 6:10, 5:9] = 200
    src = save_nifti(tmp_path / "m.nii.gz", data)
    for out in _both(src, tmp_path, interpolation="nearest"):
        assert set(np.unique(np.asarray(nib.load(out).dataobj))) == {0, 3, 200}
    with pytest.raises(ValueError, match="interpolation"):
        resampling(src, str(tmp_path / "x"), (4, 4, 4), interpolation="cubic")


def test_dataset_versions(tmp_path):
    for name in ("a", "b"):
        save_nifti(tmp_path / "in" / f"{name}.nii.gz", np.eye(4, dtype=np.uint8)[:, :, None].repeat(4, 2))
    folder = str(tmp_path / "in")
    outs = resample_to_spacing_dataset(folder, str(tmp_path / "s"), 2.0, "nearest")
    assert len(outs) == 2
    outs += resampling_dataset(folder, str(tmp_path / "r"), (8, 8, 8), "folder", False, "nearest")
    assert all(set(np.unique(np.asarray(nib.load(p).dataobj))) <= {0, 1} for p in outs)
    with pytest.raises(ValueError):
        resample_to_spacing_dataset(folder, str(tmp_path / "s"), interpolation="cubic")
    np.testing.assert_allclose(nib.load(outs[0]).affine[:3, :3], np.diag([1, -1, 1]) * np.abs(AFFINE[0, 0]))
