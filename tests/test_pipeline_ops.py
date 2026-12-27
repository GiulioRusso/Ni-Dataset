"""Pipeline ops added on top of the original registry (see ``nidataset.pipeline.registry``)."""

import inspect
import os

import nibabel as nib
import numpy as np
from conftest import save_nifti

import nidataset as nid
from nidataset.pipeline.registry import OPS


def test_every_op_accepts_output_path():
    for name, func in OPS.items():
        assert "output_path" in inspect.signature(func).parameters, name


def test_brain_mask_then_apply_mask_chain(ct_dataset):
    manifest = nid.run_pipeline(
        {
            "dataset": {"images": "data/images"},
            "output": "out",
            "steps": [
                {"op": "brain_mask", "nii_folder": "{images}", "threshold": [10, 200], "closing_radius": 1},
                {"op": "apply_mask", "nii_folder": "{images}", "mask_folder": "{output}/brain_mask"},
                {"op": "stats", "nii_folder": "{output}/apply_mask", "name": "statistics"},
            ],
        },
        base_dir=ct_dataset["root"],
    )
    assert manifest["status"] == "ok"
    out = os.path.join(ct_dataset["root"], "out")
    mask = np.asarray(nib.load(os.path.join(out, "brain_mask", "case01_mask.nii.gz")).dataobj)
    masked = np.asarray(nib.load(os.path.join(out, "apply_mask", "case01_masked.nii.gz")).dataobj)
    assert mask.any() and not masked[mask == 0].any() and masked[mask > 0].any()
    assert os.path.isfile(os.path.join(out, "statistics", "volume_statistics.csv"))


def test_geometry_label_and_dicom_ops(tmp_path):
    data = np.zeros((8, 7, 6), np.uint8)
    data[2:5, 2:5, 1:4] = 2
    scan = save_nifti(tmp_path / "in" / "scan.nii.gz", data)
    nid.nifti_to_dicom(scan, str(tmp_path / "dcm"))
    manifest = nid.run_pipeline(
        {
            "output": "out",
            "steps": [
                {"op": "from_dicom", "dicom_folder": "dcm"},
                {"op": "remap_labels", "nii_folder": "in", "mapping": {"2": 1}},
                {"op": "resample_spacing", "nii_folder": "in", "spacing": [2, 2, 2], "interpolation": "nearest"},
            ],
        },
        base_dir=str(tmp_path),
    )
    assert manifest["status"] == "ok"
    out = tmp_path / "out"
    assert nib.load(out / "from_dicom" / "scan.nii.gz").shape == (8, 7, 6)
    assert np.unique(np.asarray(nib.load(out / "remap_labels" / "scan_remapped.nii.gz").dataobj)).tolist() == [0, 1]
    (resampled,) = os.listdir(out / "resample_spacing")
    assert nib.load(out / "resample_spacing" / resampled).header.get_zooms() == (2.0, 2.0, 2.0)
