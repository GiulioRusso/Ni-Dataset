"""Regression tests for nidataset.transforms: dtypes, fill values and DICOM conversion."""

import glob
import os
import shutil

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk

import nidataset.transforms as tr

AFFINE = np.array([[2.0, 0, 0, 10.0], [0, -3.0, 0, 20.0], [0, 0, 4.0, 30.0], [0, 0, 0, 1.0]])


def _save(path, data, affine=AFFINE):
    nib.save(nib.Nifti1Image(data, affine), str(path))
    return str(path)


def _data(path):
    return nib.load(path).get_fdata()


def _rand(low, high, dtype, shape=(8, 7, 5), seed=0):
    return np.random.default_rng(seed).integers(low, high, shape).astype(dtype)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16])
def test_float_results_are_not_quantised(tmp_path, dtype):
    data = _rand(0, 200, dtype)
    src = _save(tmp_path / "v.nii.gz", data)
    x = data.astype(float)
    cases = [
        (tr.intensity_normalization(src, str(tmp_path / "z")), (x - x.mean()) / x.std()),
        (tr.windowing(src, str(tmp_path / "w"), preset="brain"), np.clip(x, 0, 80) / 80),
        (tr.rescale_intensity(src, str(tmp_path / "r")), (x - x.min()) / (x.max() - x.min())),
    ]
    for out, want in cases:
        assert nib.load(out).get_data_dtype() == np.float32
        np.testing.assert_allclose(_data(out), want, atol=1e-5)


def test_histogram_keeps_ties(tmp_path):
    data = _rand(1, 100, np.float32)
    data[:4] = 0  # constant background
    src = _save(tmp_path / "v.nii.gz", data)
    ref = _save(tmp_path / "ref.nii.gz", np.random.default_rng(1).normal(50, 10, (6, 6, 6)).astype(np.float32))
    out = _data(tr.intensity_normalization(src, str(tmp_path / "o"), method="histogram", reference_path=ref))
    assert len(np.unique(out[:4])) == 1
    assert len(np.unique(out)) <= len(np.unique(data))


@pytest.mark.parametrize("width", [0, -10])
def test_windowing_rejects_non_positive_width(tmp_path, width):
    src = _save(tmp_path / "v.nii.gz", _rand(0, 100, np.int16))
    with pytest.raises(ValueError, match="window_width"):
        tr.windowing(src, str(tmp_path / "o"), window_center=40, window_width=width)


def test_resampling_fill_value(tmp_path):
    ct = np.full((6, 6, 4), 40, np.int16)
    ct[0] = -1000
    src = _save(tmp_path / "ct.nii.gz", ct, np.eye(4))
    ref = _save(tmp_path / "ref.nii.gz", np.zeros((10, 6, 4), np.int16), np.eye(4))  # 4 planes outside
    tfm = str(tmp_path / "id.tfm")
    sitk.WriteTransform(sitk.Euler3DTransform(), tfm)

    for kwargs, fill in (({}, -1000), ({"fill_value": 7}, 7)):
        outs = [
            tr.resample_to_reference(src, ref, str(tmp_path / "a"), **kwargs),
            tr.resample_to_reference(str(tmp_path), ref, str(tmp_path / "b"), **kwargs)[0],
            tr.apply_transform(src, tfm, ref, str(tmp_path / "c"), **kwargs),
        ]
        for out in outs:
            assert np.all(_data(out)[6:] == fill), out


@pytest.mark.parametrize("name", ["case.01.npz", "case.01.npy"])
def test_numpy_to_nifti_keeps_dots_in_name(tmp_path, name):
    path = str(tmp_path / name)
    (np.savez if name.endswith("npz") else np.save)(path, np.zeros((3, 3, 3), np.float32))
    assert os.path.basename(tr.numpy_to_nifti(path, str(tmp_path / "o"))) == "case.01.nii.gz"


@pytest.mark.parametrize("dtype", [np.int64, bool])
def test_numpy_to_nifti_int64_and_bool(tmp_path, dtype):
    data = _rand(0, 2, dtype)
    np.save(tmp_path / "a.npy", data)
    np.testing.assert_array_equal(_data(tr.numpy_to_nifti(str(tmp_path / "a.npy"), str(tmp_path / "o"))), data)


def test_numpy_to_nifti_float_with_integer_reference(tmp_path):
    ref = _save(tmp_path / "ref.nii.gz", _rand(0, 100, np.uint8, (3, 3, 3)))
    data = np.linspace(-0.5, 1.5, 27).reshape(3, 3, 3)
    np.save(tmp_path / "a.npy", data)
    out = tr.numpy_to_nifti(str(tmp_path / "a.npy"), str(tmp_path / "o"), reference_nifti=ref)
    np.testing.assert_allclose(_data(out), data, atol=1e-12)


def _slices(series_dir):
    reader = sitk.ImageFileReader()
    out = []
    for fn in sorted(glob.glob(os.path.join(series_dir, "*.dcm"))):
        reader.SetFileName(fn)
        reader.ReadImageInformation()
        out.append({k: reader.GetMetaData(k).strip() for k in reader.GetMetaDataKeys()})
    return out


def test_dicom_uids_and_slice_tags(tmp_path):
    src = _save(tmp_path / "v.nii.gz", _rand(0, 100, np.int16))
    first = _slices(tr.nifti_to_dicom(src, str(tmp_path / "a")))
    second = _slices(tr.nifti_to_dicom(src, str(tmp_path / "b")))
    for tag in ("0020|000d", "0020|000e", "0020|0052"):
        assert len({s[tag] for s in first}) == 1, tag
        assert first[0][tag] != second[0][tag], tag
    sops = [s["0008|0018"] for s in first + second]
    assert len(set(sops)) == len(sops)
    for uid in [*sops, first[0]["0020|000e"]]:
        assert len(uid) <= 64 and all(p == "0" or not p.startswith("0") for p in uid.split("."))
    for s in first:
        assert float(s["0018|0050"]) == 4.0 and float(s["0018|0088"]) == 4.0


def _roundtrip(tmp_path, data):
    src = _save(tmp_path / "v.nii.gz", data)
    series = tr.nifti_to_dicom(src, str(tmp_path / "dcm"))
    got = nib.as_closest_canonical(nib.load(tr.dicom_to_nifti(series, str(tmp_path / "back"))))
    want = nib.as_closest_canonical(nib.load(src))
    np.testing.assert_allclose(got.affine, want.affine, atol=1e-3)
    return series, got.get_fdata(), want.get_fdata()


@pytest.mark.parametrize(
    "dtype,low,high",
    [
        (np.int16, -32768, 32767),
        (np.uint16, 0, 65535),
        (np.uint8, 0, 256),
        (np.int32, 0, 60000),
        (np.float32, -1000, 3000),
    ],
)
def test_dicom_integer_roundtrip_is_exact(tmp_path, dtype, low, high):
    data = _rand(low, high, dtype)
    data[0, 0, :2] = low, high - 1
    _, got, want = _roundtrip(tmp_path, data)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("low,high", [(0.0, 1.0), (-1000.3, 3000.7), (-5e5, 2e6)])
def test_dicom_scaled_roundtrip_within_one_slope_step(tmp_path, low, high):
    data = np.random.default_rng(0).uniform(low, high, (8, 7, 5)).astype(np.float32)
    data[0, 0, :2] = low, high
    series, got, want = _roundtrip(tmp_path, data)
    slope = float(_slices(series)[0]["0028|1053"])
    assert 0 < slope < (high - low) / 30000
    np.testing.assert_allclose(got, want, rtol=0, atol=slope)


def _two_series(tmp_path):
    """A folder mixing a 5-slice and a 3-slice series."""
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    for name, depth in (("a", 5), ("b", 3)):
        src = _save(tmp_path / f"{name}.nii.gz", _rand(0, 100, np.int16, (8, 7, depth)))
        for fn in glob.glob(os.path.join(tr.nifti_to_dicom(src, str(tmp_path / "tmp"), name), "*.dcm")):
            shutil.copy(fn, mixed / f"{name}_{os.path.basename(fn)}")
    return mixed


def test_dicom_multiple_series_need_a_choice(tmp_path):
    mixed = _two_series(tmp_path)
    series = tr.list_dicom_series(str(mixed))
    assert sorted((s["description"], s["n_slices"], s["modality"]) for s in series) == [("a", 5, "OT"), ("b", 3, "OT")]
    with pytest.raises(ValueError, match="series_uid") as err:
        tr.dicom_to_nifti(str(mixed), str(tmp_path / "o"))
    for item in series:
        assert f"{item['series_uid']} ({item['n_slices']} slices)" in str(err.value)
        out = tr.dicom_to_nifti(str(mixed), str(tmp_path / "o"), series_uid=item["series_uid"])
        assert nib.load(out).shape == (8, 7, item["n_slices"])
    with pytest.raises(ValueError, match="not found"):
        tr.dicom_to_nifti(str(mixed), str(tmp_path / "o"), series_uid="2.25.1")


def test_dicom_to_nifti_all_series(tmp_path):
    mixed = _two_series(tmp_path)
    root = tmp_path / "root"
    shutil.copytree(mixed, root / "p1" / "study")
    src = _save(tmp_path / "c.nii.gz", _rand(0, 100, np.int16))
    shutil.copytree(tr.nifti_to_dicom(src, str(tmp_path / "tmp")), root / "p2")
    (root / "notes.txt").write_text("not dicom")

    outs = tr.dicom_to_nifti(str(root), str(tmp_path / "o"), all_series=True)
    assert sorted(os.path.basename(p) for p in outs) == ["p1_study_1.nii.gz", "p1_study_2.nii.gz", "p2.nii.gz"]
    assert sorted(nib.load(p).shape[2] for p in outs) == [3, 5, 5]
    single = tr.dicom_to_nifti(str(root / "p2"), str(tmp_path / "s"), all_series=True)
    assert [os.path.basename(p) for p in single] == ["p2.nii.gz"]

    (tmp_path / "empty").mkdir()
    for bad in ("empty", "missing"):
        with pytest.raises(FileNotFoundError):
            tr.dicom_to_nifti(str(tmp_path / bad), str(tmp_path / "o"), all_series=True)
    with pytest.raises(ValueError, match="all_series"):
        tr.dicom_to_nifti(str(root), str(tmp_path / "o"), series_uid="2.25.1", all_series=True)
