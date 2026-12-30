"""Tests for nidataset.preprocessing on synthetic volumes (FSL-dependent ones marked ``fsl``)."""

import os
import shutil

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk
from conftest import save_nifti
from scipy.ndimage import maximum_filter1d

import nidataset as nid

# Fast + stable on the tiny synthetic volumes (see examples/ct_pipeline/pipeline.yaml).
FAST_REG = {"number_iterations": 20, "metric_sampling_percentage": 1.0}


@pytest.mark.parametrize(("view", "axis"), [("axial", 2), ("coronal", 1), ("sagittal", 0)])
def test_mip_is_sliding_window_max(tmp_path, view, axis):
    data = np.random.default_rng(0).random((7, 6, 5)).astype(np.float32)
    src = save_nifti(tmp_path / "v.nii.gz", data)
    out = nid.mip(src, str(tmp_path / "o"), window_size=1, view=view)
    assert os.path.basename(out) == f"v_mip_{view}.nii.gz"
    img = nib.load(out)
    np.testing.assert_allclose(img.get_fdata(), maximum_filter1d(data, size=3, axis=axis, mode="nearest"))
    np.testing.assert_allclose(img.affine, nib.load(src).affine)


@pytest.mark.parametrize(("saving_mode", "rel"), [("case", "case01/axial"), ("view", "axial")])
def test_mip_dataset_layout(ct_dataset, tmp_path, saving_mode, rel):
    paths = nid.mip(ct_dataset["images"], str(tmp_path / "o"), window_size=2, saving_mode=saving_mode)
    assert len(paths) == 2
    assert os.path.isfile(tmp_path / "o" / rel / "case01_mip_axial.nii.gz")
    with pytest.raises(ValueError):
        nid.mip(ct_dataset["images"], str(tmp_path / "x"), saving_mode="bogus")


def test_resampling_shape_and_range(ct_dataset, tmp_path):
    src = os.path.join(ct_dataset["images"], "case01.nii.gz")
    out = nid.resampling(src, str(tmp_path / "o"), desired_volume=(20, 20, 16))
    img = nib.load(out)
    assert img.shape == (20, 20, 16)
    before = nib.load(src).get_fdata()
    assert before.min() <= img.get_fdata().min() and img.get_fdata().max() <= before.max()  # clamped
    np.testing.assert_allclose(img.header.get_zooms(), (2.0, 2.0, 3.0), rtol=1e-5)  # same field of view
    with pytest.raises(ValueError, match="three values"):
        nid.resampling(src, str(tmp_path / "o"), desired_volume=(20, 20))


@pytest.mark.parametrize(
    ("saving_mode", "rel"), [("case", "case02/case02_resampled.nii.gz"), ("folder", "case02_resampled.nii.gz")]
)
def test_resampling_dataset_layout(ct_dataset, tmp_path, saving_mode, rel):
    nid.resampling(ct_dataset["images"], str(tmp_path / "o"), (16, 16, 8), saving_mode=saving_mode)
    assert nib.load(str(tmp_path / "o" / rel)).shape == (16, 16, 8)


def test_registration_chain_case_mode(ct_dataset, tmp_path):
    reg = str(tmp_path / "reg")
    nid.register_CTA(
        ct_dataset["images"],
        ct_dataset["masks"],
        ct_dataset["template"],
        ct_dataset["template_mask"],
        reg,
        saving_mode="case",
        cleanup=True,
        **FAST_REG,
    )
    template_shape = nib.load(ct_dataset["template"]).shape
    for case in ("case01", "case02"):
        assert nib.load(os.path.join(reg, case, f"{case}_registered.nii.gz")).shape == template_shape
        assert os.path.isfile(os.path.join(reg, case, f"{case}_transformation.tfm"))
        assert not os.path.exists(os.path.join(reg, case, f"{case}_gaussian_filtered.nii.gz"))  # cleanup

    masks = nid.register_mask(ct_dataset["masks"], reg, reg, str(tmp_path / "m"), saving_mode="case")
    assert len(masks) == 2
    mask = nib.load(masks[0])
    assert mask.shape == template_shape
    assert set(np.unique(mask.get_fdata())) <= {0.0, 1.0}  # nearest neighbour keeps labels

    anns = nid.register_annotation(
        ct_dataset["annotations"], reg, reg, str(tmp_path / "a"), recalculate_bbox=True, saving_mode="case"
    )
    assert len(anns) == 2
    ann = nib.load(anns[0]).get_fdata()
    assert ann.shape == template_shape
    # recalculated bbox is a solid box
    idx = np.argwhere(ann > 0)
    lo, hi = idx.min(0), idx.max(0)
    assert (ann[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] > 0).all()


def test_register_mask_skips_cases_without_transform(ct_dataset, tmp_path, caplog):
    out = nid.register_mask(ct_dataset["masks"], str(tmp_path), str(tmp_path), str(tmp_path / "m"))
    assert out == []
    assert "Transformation file not found" in caplog.text


def test_registration_rejects_bad_saving_mode(ct_dataset, tmp_path):
    with pytest.raises(ValueError):
        nid.register_CTA(ct_dataset["images"], ct_dataset["masks"], "t", "tm", str(tmp_path), saving_mode="bogus")
    for func, folder in (
        (nid.register_mask, ct_dataset["masks"]),
        (nid.register_annotation, ct_dataset["annotations"]),
    ):
        with pytest.raises(ValueError):
            func(folder, str(tmp_path), str(tmp_path), str(tmp_path / "o"), saving_mode="bogus")


def test_register_cta_missing_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        nid.register_CTA("a.nii.gz", "b.nii.gz", "c.nii.gz", "d.nii.gz", str(tmp_path))


def test_skull_cta_missing_input(ct_dataset, tmp_path):
    with pytest.raises(FileNotFoundError):
        nid.skull_CTA(str(tmp_path / "missing.nii.gz"), str(tmp_path / "o"))
    with pytest.raises(ValueError):
        nid.skull_CTA(ct_dataset["images"], str(tmp_path / "o"), saving_mode="bogus")


@pytest.mark.fsl
def test_skull_cta_runs_with_fsl(ct_dataset, tmp_path):
    # Folder name has a space: FSL works in a temp dir, so this must still succeed.
    out_dir = tmp_path / "with space"
    paths = nid.skull_CTA(ct_dataset["images"], str(out_dir), saving_mode="folder", cleanup=True)
    assert len(paths) == 2
    stripped = nib.load(paths[0]).get_fdata()
    assert stripped.min() >= 0 and stripped.max() <= 200  # clip_value default
    assert sorted(os.listdir(out_dir / "masks")) == ["case01_mask.nii.gz", "case02_mask.nii.gz"]


@pytest.mark.parametrize("layout", ["nested", "beside_scans"])
def test_register_cta_folder_finds_masks(ct_dataset, tmp_path, layout):
    if layout == "nested":  # skull_CTA "case" layout
        masks = str(tmp_path / "skull")
        for case in ("case01", "case02"):
            os.makedirs(os.path.join(masks, case))
            shutil.copy(os.path.join(ct_dataset["masks"], f"{case}_mask.nii.gz"), os.path.join(masks, case))
    else:  # the scan's own name must never be taken as its mask
        masks = ct_dataset["images"]
        for name in os.listdir(ct_dataset["masks"]):
            shutil.copy(os.path.join(ct_dataset["masks"], name), masks)
    paths = nid.register_CTA(
        ct_dataset["images"],
        masks,
        ct_dataset["template"],
        ct_dataset["template_mask"],
        str(tmp_path / "o"),
        **FAST_REG,
    )
    assert [os.path.basename(p) for p in paths] == ["case01_registered.nii.gz", "case02_registered.nii.gz"]


@pytest.mark.fsl
@pytest.mark.parametrize("saving_mode", ["case", "folder"])
def test_skull_cta_masks_feed_register_cta(ct_dataset, tmp_path, saving_mode):
    skull = tmp_path / "skull"
    nid.skull_CTA(ct_dataset["images"], str(skull), saving_mode=saving_mode)
    assert not list(skull.rglob("*_skulled_mask*"))  # BET's own name never reaches the output
    paths = nid.register_CTA(
        ct_dataset["images"],
        str(skull / "masks" if saving_mode == "folder" else skull),
        ct_dataset["template"],
        ct_dataset["template_mask"],
        str(tmp_path / "reg"),
        **FAST_REG,
    )
    assert len(paths) == 2


def test_save_nifti_helper_roundtrip(tmp_path):
    p = save_nifti(tmp_path / "a" / "b.nii.gz", np.ones((2, 2, 2), np.float32))
    assert nib.load(p).shape == (2, 2, 2)


def _register(ct_dataset, out, **kwargs):
    nid.register_CTA(
        os.path.join(ct_dataset["images"], "case02.nii.gz"),
        os.path.join(ct_dataset["masks"], "case02_mask.nii.gz"),
        ct_dataset["template"],
        ct_dataset["template_mask"],
        str(out),
        **kwargs,
    )
    return sitk.ReadTransform(str(out / "case02_transformation.tfm")).GetParameters()


def test_registration_is_reproducible_with_a_seed(ct_dataset, tmp_path):
    first = _register(ct_dataset, tmp_path / "a", number_iterations=30, metric_sampling_percentage=0.3)
    second = _register(ct_dataset, tmp_path / "b", number_iterations=30, metric_sampling_percentage=0.3)
    np.testing.assert_allclose(first, second, atol=1e-9)  # float noise only
    with pytest.raises(ValueError, match="positive"):
        _register(ct_dataset, tmp_path / "c", random_seed=0)  # SimpleITK's wall-clock sentinel


def test_registration_honours_explicit_learning_rate(ct_dataset, tmp_path):
    # learning_rate=0 -> the optimizer cannot move: rotation stays at the initializer's 0.
    params = _register(ct_dataset, tmp_path / "a", learning_rate=0.0, **FAST_REG)
    assert params[:3] == (0.0, 0.0, 0.0)
    moved = _register(ct_dataset, tmp_path / "b", **FAST_REG)  # estimated rate
    assert moved[:3] != (0.0, 0.0, 0.0)


def test_mip_keeps_dtype_and_warns_on_orientation(tmp_path, caplog):
    src = save_nifti(tmp_path / "v.nii.gz", np.arange(27, dtype=np.int16).reshape(3, 3, 3), np.eye(4)[[2, 1, 0, 3]])
    out = nid.mip(src, str(tmp_path / "o"), window_size=1)
    assert np.asarray(nib.load(out).dataobj).dtype == np.int16
    assert caplog.text.count("has orientation") == 1


@pytest.mark.parametrize(("fill_value", "expected"), [(None, -1000), (-5.0, -5)])
def test_registration_fill_value(ct_dataset, tmp_path, fill_value, expected):
    # A template that reaches far beyond the scan: the extra voxels are outside its field of view.
    src = os.path.join(ct_dataset["images"], "case01.nii.gz")
    img = nib.load(src)
    data = img.get_fdata()
    data[data < 5] = -1000
    scan = save_nifti(tmp_path / "scan.nii.gz", data.astype(np.float32), img.affine)
    big = img.affine.copy()
    big[:3, 3] -= 30
    template = save_nifti(tmp_path / "t.nii.gz", np.pad(data, 30).astype(np.float32), big)
    mask = os.path.join(ct_dataset["masks"], "case01_mask.nii.gz")
    template_mask = save_nifti(tmp_path / "tm.nii.gz", np.pad(nib.load(mask).get_fdata(), 30).astype(np.uint8), big)
    out = nid.register_CTA(scan, mask, template, template_mask, str(tmp_path / "o"), fill_value=fill_value, **FAST_REG)
    assert nib.load(out).get_fdata()[0, 0, 0] == expected


def _identity_transform(tmp_path):
    path = str(tmp_path / "id.tfm")
    sitk.WriteTransform(sitk.Euler3DTransform(), path)
    return path


def test_register_annotation_keeps_one_box_per_lesion(tmp_path):
    data = np.zeros((20, 20, 20), np.int16)
    data[2:5, 2:5, 2:5] = 1
    data[10:13, 10:13, 10:13] = 1  # second lesion, same label
    data[15:18, 2:6, 2:4] = 300
    src = save_nifti(tmp_path / "p_bbox.nii.gz", data)
    ref = save_nifti(tmp_path / "ref.nii.gz", np.zeros_like(data))
    out = nid.register_annotation(src, _identity_transform(tmp_path), ref, str(tmp_path / "out.nii.gz"))
    got = np.asarray(nib.load(out).dataobj)
    assert np.issubdtype(got.dtype, np.integer)
    np.testing.assert_array_equal(got, data)


def test_register_datasets_strip_only_the_suffix(tmp_path):
    prefix = "a_mask_b_bbox_c"
    zeros = np.zeros((4, 4, 4), np.uint8)
    save_nifti(tmp_path / "masks" / f"{prefix}_mask.nii.gz", zeros)
    save_nifti(tmp_path / "ann" / f"{prefix}_bbox.nii.gz", zeros)
    reg = tmp_path / "reg"
    save_nifti(reg / f"{prefix}_registered.nii.gz", zeros)
    sitk.WriteTransform(sitk.Euler3DTransform(), str(reg / f"{prefix}_transformation.tfm"))
    for func, folder in ((nid.register_mask, "masks"), (nid.register_annotation, "ann")):
        out = func(str(tmp_path / folder), str(reg), str(reg), str(tmp_path / "o"), saving_mode="folder")
        assert len(out) == 1
