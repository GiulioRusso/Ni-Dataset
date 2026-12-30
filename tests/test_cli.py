"""In-process tests for the ``nii`` command-line entry point."""

import json
import os

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk
from conftest import save_nifti
from PIL import Image

import nidataset as nid
from nidataset.cli import main as nii
from nidataset.templates import MNI152_BRAIN, MNI152_BRAIN_MASK


@pytest.fixture
def scan(tmp_path):
    data = np.zeros((8, 7, 6), np.float32)
    data[2:6, 2:5, 1:5] = np.linspace(0, 100, 48, dtype=np.float32).reshape(4, 3, 4)
    return save_nifti(tmp_path / "in" / "scan.nii.gz", data)


def _printed(capsys):
    return capsys.readouterr().out.strip().splitlines()


@pytest.mark.parametrize(
    ("args", "shape"),
    [
        (["rotate", "--k", "1"], (7, 8, 6)),
        (["flip", "--axis", "2"], (8, 7, 6)),
        (["crop", "--bbox", "0", "4", "0", "3", "0", "2"], (4, 3, 2)),
        (["crop-content", "--margin", "1"], (6, 5, 6)),
        (["rescale", "--out-min", "0", "--out-max", "255"], (8, 7, 6)),
    ],
)
def test_nii_volume_commands(scan, tmp_path, capsys, args, shape):
    assert nii([args[0], scan, str(tmp_path / "out"), *args[1:]]) == 0
    (out,) = _printed(capsys)
    assert nib.load(out).shape == shape


def test_nii_folder_input_processes_dataset(scan, tmp_path, capsys):
    save_nifti(tmp_path / "in" / "other.nii.gz", np.ones((3, 3, 3), np.float32))
    assert nii(["flip", os.path.dirname(scan), str(tmp_path / "out")]) == 0
    assert len(_printed(capsys)) == 2


def test_nii_dicom_roundtrip_and_preview(scan, tmp_path, capsys):
    assert nii(["to-dicom", scan, str(tmp_path / "dcm")]) == 0
    (series,) = _printed(capsys)
    assert nii(["from-dicom", series, str(tmp_path / "back")]) == 0
    (back,) = _printed(capsys)
    assert nib.load(back).shape == (8, 7, 6)

    assert nii(["to-dicom", os.path.dirname(scan), str(tmp_path / "dcm2")]) == 0
    assert len(_printed(capsys)) == 1

    assert nii(["preview", scan, str(tmp_path / "png"), "--num-slices", "4", "--cols", "2"]) == 0
    (png,) = _printed(capsys)
    assert png.endswith(".png") and os.path.isfile(png)


@pytest.mark.parametrize("command", ["crop", "preview"])
def test_nii_single_file_commands_reject_folders(scan, tmp_path, capsys, command):
    extra = ["--bbox", "0", "1", "0", "1", "0", "1"] if command == "crop" else []
    assert nii([command, os.path.dirname(scan), str(tmp_path / "o"), *extra]) == 2
    assert "not a folder" in capsys.readouterr().err


def test_nii_missing_file_exits_2(tmp_path, capsys):
    assert nii(["flip", str(tmp_path / "nope.nii.gz"), str(tmp_path / "o")]) == 2
    assert capsys.readouterr().err.startswith("error:")


# nii qc


def _pair(tmp_path, shift=0.0):
    img = np.zeros((10, 10, 10), np.float32)
    img[2:8, 2:8, 2:8] = 50
    mask = (img > 0).astype(np.uint8)
    ann = np.zeros_like(mask)
    ann[4:6, 4:6, 4:6] = 1
    affine = np.eye(4)
    shifted = affine.copy()
    shifted[0, 3] = shift
    return (
        save_nifti(tmp_path / "img.nii.gz", img, affine),
        save_nifti(tmp_path / "mask.nii.gz", mask, shifted),
        save_nifti(tmp_path / "ann.nii.gz", ann, affine),
    )


def test_nii_qc_volume_verbose_text(tmp_path, capsys):
    img, _, _ = _pair(tmp_path)
    assert nii(["qc", img, "--verbose", "--no-color"]) == 0
    out = capsys.readouterr().out
    assert "orientation" in out and "ok" in out


def test_nii_qc_pair_misaligned_is_error_under_strict(tmp_path, capsys):
    img, mask, _ = _pair(tmp_path, shift=3.0)
    assert nii(["qc", "--pair", img, mask, "--no-color"]) == 0
    assert "affine_match_mask" in capsys.readouterr().out
    assert nii(["qc", "--pair", img, mask, "--strict", "--no-color"]) == 1


def test_nii_qc_triple_json_and_thumbnails(tmp_path, capsys):
    img, mask, ann = _pair(tmp_path)
    report = tmp_path / "r.json"
    assert nii(["qc", "--triple", img, mask, ann, "--json", str(report), "--thumbnails", str(tmp_path / "th")]) == 0
    assert json.loads(report.read_text(encoding="utf-8"))["kind"] == "triple"
    assert os.path.isfile(tmp_path / "th" / "qc_thumbnails.png")


def test_nii_qc_dataset_json_stdout_with_config(tmp_path, capsys):
    _pair(tmp_path)
    cfg = tmp_path / "qc.json"
    cfg.write_text(json.dumps({"expected_orientation": "LPS"}))
    assert nii(["qc", str(tmp_path), "--json", "--config", str(cfg)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n_items"] == 3 and data["status"] == "error"  # all LPS-mismatched
    assert nii(["qc", str(tmp_path), "--no-color"]) == 0
    assert "Summary: ✓ 2 ok" in capsys.readouterr().out


def test_nii_qc_errors(tmp_path, capsys):
    assert nii(["qc", str(tmp_path / "missing.nii.gz")]) == 2
    bad = tmp_path / "qc.json"
    bad.write_text(json.dumps({"nope": 1}))
    img, mask, _ = _pair(tmp_path)
    assert nii(["qc", img, "--config", str(bad)]) == 2
    assert "config error" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        nii(["qc"])
    with pytest.raises(SystemExit):
        nii(["qc", img, "--pair", img, mask])


# nii: the remaining commands


def _run(capsys, *args, code=0):
    """Run ``nii`` with *args* and return the printed stdout lines."""
    assert nii([str(a) for a in args]) == code
    return _printed(capsys)


def _json(capsys, *args, code=0):
    return json.loads("\n".join(_run(capsys, *args, code=code)))


def _data(path):
    return np.asarray(nib.load(path).dataobj)


@pytest.fixture
def labels(tmp_path):
    data = np.zeros((8, 7, 6), np.uint8)
    data[1:4, 1:4, 1:4] = 1
    data[5:7, 4:6, 3:5] = 2
    return save_nifti(tmp_path / "labels" / "scan.nii.gz", data)


def test_nii_info_file_and_folder(scan, tmp_path, capsys):
    info = _json(capsys, "info", scan)
    assert info["shape"] == [8, 7, 6] and info["spacing"] == [2.0, 3.0, 4.0] and info["max"] == 100.0
    save_nifti(tmp_path / "in" / "nan.nii.gz", np.full((2, 2, 2), np.nan, np.float32))
    infos = _json(capsys, "info", os.path.dirname(scan))
    assert [i["file"] for i in infos] == ["nan.nii.gz", "scan.nii.gz"] and infos[0]["max"] is None


def test_nii_reorient(scan, tmp_path, capsys):
    (out,) = _run(capsys, "reorient", scan, tmp_path / "o", "--orientation", "RAS")
    assert nib.aff2axcodes(nib.load(out).affine) == ("R", "A", "S")


def test_nii_window_and_normalize_folder(scan, tmp_path, capsys):
    folder = os.path.dirname(scan)
    (out,) = _run(capsys, "window", folder, tmp_path / "w", "--center", "50", "--width", "20", "--no-normalize")
    assert (_data(out).min(), _data(out).max()) == (40, 60)
    (out,) = _run(capsys, "window", scan, tmp_path / "p", "--preset", "brain")
    assert _data(out).max() == 1
    (out,) = _run(capsys, "normalize", folder, tmp_path / "n", "--method", "minmax")
    assert (_data(out).min(), _data(out).max()) == (0, 1)


def test_nii_resample_spacing_and_size(scan, tmp_path, capsys):
    (out,) = _run(capsys, "resample", scan, tmp_path / "s", "--spacing", "2", "--interpolation", "linear")
    assert nib.load(out).header.get_zooms() == (2.0, 2.0, 2.0)
    (out,) = _run(capsys, "resample", os.path.dirname(scan), tmp_path / "v", "--size", "4", "5", "6")
    assert os.path.dirname(out) == str(tmp_path / "v") and nib.load(out).shape == (4, 5, 6)
    assert nii(["resample", scan, str(tmp_path / "bad"), "--spacing", "1", "2"]) == 2


def test_nii_resample_to_and_apply_transform(scan, tmp_path, capsys):
    ref = save_nifti(tmp_path / "ref.nii.gz", np.zeros((10, 7, 6), np.float32))
    (out,) = _run(capsys, "resample-to", scan, tmp_path / "r", "--reference", ref, "--fill", "-5")
    assert nib.load(out).shape == (10, 7, 6) and _data(out)[9, 0, 0] == -5
    tfm = str(tmp_path / "identity.tfm")
    sitk.WriteTransform(sitk.Euler3DTransform(), tfm)
    (out,) = _run(
        capsys, "apply-transform", scan, tmp_path / "t", "--transform", tfm, "--reference", ref, "--fill", "-5"
    )
    np.testing.assert_allclose(_data(out)[:8], _data(scan), atol=1e-4)
    assert _data(out)[9, 0, 0] == -5


def test_nii_crop_pad(scan, tmp_path, capsys):
    (out,) = _run(capsys, "crop-pad", scan, tmp_path / "o", "--size", "10", "4", "6")
    assert nib.load(out).shape == (10, 4, 6)


def test_nii_apply_mask(scan, labels, tmp_path, capsys):
    for path, mask in [(scan, labels), (os.path.dirname(scan), os.path.dirname(labels))]:
        (out,) = _run(capsys, "apply-mask", path, tmp_path / "o", "--mask", mask, "--outside", "-1")
        np.testing.assert_array_equal(_data(out), np.where(_data(labels) > 0, _data(scan), -1))


def test_nii_remap_labels(labels, tmp_path, capsys):
    (out,) = _run(capsys, "remap-labels", labels, tmp_path / "o", "--map", "1=3", "2=1")
    assert np.unique(_data(out)).tolist() == [0, 1, 3]
    (out,) = _run(capsys, "remap-labels", labels, tmp_path / "b", "--map", "2=0", "--binarize")
    np.testing.assert_array_equal(_data(out), _data(labels) == 1)
    with pytest.raises(SystemExit) as exc:
        nii(["remap-labels", labels, str(tmp_path / "x"), "--map", "1"])
    assert exc.value.code == 2


def test_nii_brain_mask(scan, tmp_path, capsys):
    (out,) = _run(capsys, "brain-mask", scan, tmp_path / "o", "--threshold", "1", "200", "--closing-radius", "0")
    assert out.endswith("scan_mask.nii.gz") and _data(out).sum() == 47  # the ramp starts at 0


def test_nii_bbox(labels, tmp_path, capsys):
    (out,) = _run(capsys, "bbox", labels, tmp_path / "o", "--label", "2", "--min-volume", "0")
    boxes = _data(out)
    assert boxes[5, 4, 3] > 0 and boxes[1, 1, 1] == 0 and np.count_nonzero(boxes) == 8


def test_nii_stats(scan, labels, tmp_path, capsys):
    assert _json(capsys, "stats", scan, "--mask", labels)["max"] == pytest.approx(_data(scan)[_data(labels) > 0].max())
    (csv,) = _run(capsys, "stats", os.path.dirname(scan), tmp_path / "o", "--mask", os.path.dirname(labels))
    with open(csv) as f:
        assert f.read().splitlines()[1].startswith("scan.nii.gz,")
    assert nii(["stats", os.path.dirname(scan)]) == 2
    assert "output directory" in capsys.readouterr().err


def test_nii_compare(labels, tmp_path, capsys):
    result = _json(capsys, "compare", labels, labels, "--metrics", "dice", "psnr", "hausdorff_mm", "--mask", labels)
    assert result == {"dice": 1.0, "psnr": None, "hausdorff_mm": 0.0}  # infinite PSNR -> null
    folder = os.path.dirname(labels)
    (csv,) = _run(capsys, "compare", folder, folder, tmp_path / "o", "--metrics", "dice")
    with open(csv) as f:
        assert f.read().splitlines() == ["FILENAME,DICE", "scan.nii.gz,1.0"]
    assert nii(["compare", folder, folder]) == 2


def test_nii_split(tmp_path, capsys):
    for name in ("p1_a", "p1_b", "p2_a", "p3_a"):
        save_nifti(tmp_path / "in" / f"{name}.nii.gz", np.ones((2, 2, 2), np.uint8))
        save_nifti(tmp_path / "masks" / f"{name}_mask.nii.gz", np.ones((2, 2, 2), np.uint8))
    (manifest,) = _run(
        capsys, "split", tmp_path / "in", tmp_path / "o", "--ratios", "0.4", "0.3", "0.3", "--seed", "1",
        "--copy", "--patient-regex", r"^(p\d)", "--masks", tmp_path / "masks",
    )  # fmt: skip
    with open(manifest) as f:
        splits = json.load(f)
    assert sum(len(v) for v in splits.values()) == 4
    (subset,) = [k for k, v in splits.items() if "p1_a.nii.gz" in v]
    assert "p1_b.nii.gz" in splits[subset]
    assert os.path.isfile(tmp_path / "o" / subset / "masks" / "p1_a_mask.nii.gz")


def test_nii_slices(scan, tmp_path, capsys):
    (out,) = _run(capsys, "slices", scan, tmp_path / "o", "--view", "coronal", "--size", "16", "12")
    files = sorted(os.listdir(out))
    assert len(files) == 7 and Image.open(os.path.join(out, files[0])).size in {(16, 12), (12, 16)}
    (out,) = _run(capsys, "slices", os.path.dirname(scan), tmp_path / "f")
    assert out == str(tmp_path / "f") and len(os.listdir(tmp_path / "f" / "scan" / "axial")) == 6


@pytest.mark.parametrize(("per", "n_files"), [("slice", 3), ("volume", 1)])
def test_nii_annotations(labels, tmp_path, capsys, per, n_files):
    for path in (labels, os.path.dirname(labels)):
        out_dir = tmp_path / ("file" if path == labels else "folder")
        (out,) = _run(capsys, "annotations", path, out_dir, "--format", "box", "--per", per)
        csvs = [os.path.join(d, f) for d, _, files in os.walk(out) for f in files if f.endswith(".csv")]
        # label 1 covers axial slices 1-3 and label 2 slices 3-4
        assert len(csvs) == {"slice": 4, "volume": n_files}[per]


def test_nii_mip(scan, tmp_path, capsys):
    (out,) = _run(capsys, "mip", scan, tmp_path / "o", "--window", "100")
    np.testing.assert_allclose(_data(out)[:, :, 0], _data(scan).max(axis=2))


def test_nii_overlay(scan, labels, tmp_path, capsys):
    (out,) = _run(capsys, "overlay", scan, tmp_path / "o", "--mask", labels, "--alpha", "1")
    pngs = sorted(f for f in os.listdir(out) if f.endswith(".png"))
    assert pngs
    rgb = np.asarray(Image.open(os.path.join(out, pngs[1])).convert("RGB"), int)
    assert (np.ptp(rgb, axis=2) > 0).any()  # coloured pixels: the mask is drawn
    (out,) = _run(capsys, "overlay", os.path.dirname(scan), tmp_path / "f", "--mask", os.path.dirname(labels))
    assert os.listdir(os.path.join(out, "scan"))


@pytest.mark.fsl
def test_nii_skull_strip(ct_dataset, tmp_path, capsys):
    case = os.path.join(ct_dataset["images"], "case01.nii.gz")
    (out,) = _run(capsys, "skull-strip", case, tmp_path / "o", "--f", "0.2", "--clip", "0", "100")
    assert 0 < np.count_nonzero(_data(out)) < _data(case).size


def test_nii_register_chain(ct_dataset, tmp_path, capsys):
    images, masks = ct_dataset["images"], ct_dataset["masks"]
    args = ["--template", ct_dataset["template"], "--template-mask", ct_dataset["template_mask"], "--iterations", "3"]
    outs = _run(capsys, "register", images, tmp_path / "reg", "--mask", masks, *args, "--fill", "-7")
    assert len(outs) == 2 and nib.load(outs[1]).shape == (40, 40, 32) and _data(outs[1]).min() == -7

    case = tmp_path / "reg" / "case02"
    (single,) = _run(
        capsys, "register", os.path.join(images, "case02.nii.gz"), tmp_path / "one",
        "--mask", os.path.join(masks, "case02_mask.nii.gz"), *args,
    )  # fmt: skip
    assert single.endswith("case02_registered.nii.gz")
    moved = ["--transform", case / "case02_transformation.tfm", "--reference", case / "case02_registered.nii.gz"]
    for command, source, name in [
        ("register-mask", os.path.join(masks, "case02_mask.nii.gz"), "case02_registered_mask.nii.gz"),
        (
            "register-annotation",
            os.path.join(ct_dataset["annotations"], "case02_bbox.nii.gz"),
            "case02_registered_bbox.nii.gz",
        ),
    ]:
        (out,) = _run(capsys, command, source, tmp_path / "moved", *moved)
        assert out == str(tmp_path / "moved" / name)
        assert np.unique(_data(out)).tolist() == [0, 1]


def test_nii_register_template_default(scan, tmp_path, capsys, monkeypatch):
    seen = {}

    def fake(nii_path, **kwargs):
        seen.update(kwargs)
        return "out.nii.gz"

    monkeypatch.setattr(nid, "register_CTA", fake)
    args = ["register", scan, tmp_path / "o", "--mask", scan]
    _run(capsys, *args)
    assert (seen["template_path"], seen["template_mask_path"]) == (MNI152_BRAIN, MNI152_BRAIN_MASK)
    for flag in ("--template", "--template-mask"):
        assert nii([str(a) for a in [*args, flag, scan]]) == 2
        assert "both --template and --template-mask" in capsys.readouterr().err


def test_nii_numpy_roundtrip(scan, tmp_path, capsys):
    (npz,) = _run(capsys, "to-numpy", os.path.dirname(scan), tmp_path / "np")
    (npy,) = _run(capsys, "to-numpy", scan, tmp_path / "np", "--uncompressed")
    assert npz.endswith(".npz") and np.load(npy).shape == (8, 7, 6)
    (back,) = _run(capsys, "from-numpy", npz, tmp_path / "o", "--reference", scan)
    np.testing.assert_allclose(_data(back), _data(scan))
    np.testing.assert_allclose(nib.load(back).affine, nib.load(scan).affine)


def test_nii_from_dicom_list_uid_all(scan, tmp_path, capsys):
    (series,) = _run(capsys, "to-dicom", scan, tmp_path / "dcm")
    (item,) = _json(capsys, "from-dicom", series, "--list")
    assert item["n_slices"] == 6 and item["description"] == "nidataset"
    (out,) = _run(capsys, "from-dicom", series, tmp_path / "one", "--series-uid", item["series_uid"])
    assert nib.load(out).shape == (8, 7, 6)
    (out,) = _run(capsys, "from-dicom", tmp_path / "dcm", tmp_path / "all", "--all")
    assert nib.load(out).shape == (8, 7, 6)
    assert nii(["from-dicom", series]) == 2
    assert nii(["from-dicom", series, str(tmp_path / "x"), "--series-uid", "1.2.3"]) == 2


@pytest.mark.parametrize("command", ["reorient", "to-numpy", "to-dicom", "info"])
def test_nii_folder_with_bad_file_exits_1(scan, tmp_path, capsys, command):
    (tmp_path / "in" / "broken.nii.gz").write_bytes(b"not a nifti")
    extra = [] if command == "info" else [str(tmp_path / "o")]
    assert nii([command, os.path.dirname(scan), *extra]) == 1
    captured = capsys.readouterr()
    assert "1 of 2 files failed or were skipped" in captured.err
    assert "scan" in captured.out  # the good file is still processed and reported


@pytest.mark.parametrize("content", [b"not a nifti", b"\x1f\x8b\x08\x00" + b"\xff" * 20, b""])
def test_nii_bad_single_file_exits_2(tmp_path, capsys, content):
    bad = tmp_path / "bad.nii.gz"
    bad.write_bytes(content)
    assert nii(["flip", str(bad), str(tmp_path / "o")]) == 2
    assert capsys.readouterr().err.startswith("error:")


@pytest.mark.parametrize("command", ["stats", "compare", "overlay"])
def test_folder_reports_skipped_files(tmp_path, capsys, command):
    data = np.zeros((6, 6, 4), dtype=np.uint8)
    data[2:4, 2:4, 1:3] = 1
    for name in ("a", "b"):
        save_nifti(tmp_path / "scans" / f"{name}.nii.gz", data)
    # compare pairs identical names; stats and overlay also accept <PREFIX>_mask.nii.gz
    save_nifti(tmp_path / "masks" / ("a.nii.gz" if command == "compare" else "a_mask.nii.gz"), data)
    scans, masks, out = (str(tmp_path / d) for d in ("scans", "masks", "out"))
    argv = [command, scans, masks, out] if command == "compare" else [command, scans, out, "--mask", masks]
    assert nii(argv) == 1
    assert "1 of 2 files" in capsys.readouterr().err
    os.remove(os.path.join(scans, "b.nii.gz"))
    assert nii(argv) == 0
