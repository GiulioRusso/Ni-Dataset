"""
Pipeline op registry: step ``op`` name -> existing nidataset function.

Step kwargs are passed straight to the function, so the function's own
signature and docs are the reference for each op. The runner injects
``output_path``.
"""

from __future__ import annotations

import os

from .._helpers import ensure_dir, strip_nifti_ext
from ..analysis import compute_volume_statistics_dataset
from ..draw import draw_2D_annotations
from ..preprocessing import (
    mip_dataset,
    register_annotation_dataset,
    register_CTA_dataset,
    register_mask_dataset,
    resample_to_spacing_dataset,
    resampling_dataset,
    skull_CTA_dataset,
)
from ..qc import QCConfig, check_dataset, check_volume, to_json
from ..slices import extract_annotations_dataset, extract_slices_dataset
from ..spatial import crop_to_content_dataset, reorient_dataset
from ..transforms import (
    dicom_to_nifti_dataset,
    intensity_normalization_dataset,
    resample_to_reference_dataset,
    rescale_intensity_dataset,
    windowing_dataset,
)
from ..volume import (
    apply_mask_dataset,
    crop_and_pad_dataset,
    extract_bounding_boxes_dataset,
    generate_brain_mask_dataset,
    remap_labels_dataset,
)


def qc_volume(nii_path: str, output_path: str, config_path: str | None = None) -> dict:
    """Run :func:`nidataset.qc.check_volume` and write ``<PREFIX>_qc.json`` to *output_path*."""
    report = check_volume(nii_path, QCConfig.load(config_path) if config_path else None)
    ensure_dir(output_path)
    out = os.path.join(output_path, f"{strip_nifti_ext(os.path.basename(nii_path))}_qc.json")
    to_json(report, out)
    return {"report": out, "status": report.status, "counts": report.counts()}


def qc_dataset(dataset_path: str, output_path: str, config_path: str | None = None) -> dict:
    """Run :func:`nidataset.qc.check_dataset` (folder or CSV manifest) and write ``qc_dataset.json``."""
    report = check_dataset(dataset_path, QCConfig.load(config_path) if config_path else None)
    ensure_dir(output_path)
    out = os.path.join(output_path, "qc_dataset.json")
    to_json(report, out)
    return {"report": out, "status": report.status, "counts": report.counts()}


def from_dicom(dicom_folder: str, output_path: str) -> list[str]:
    """Run :func:`nidataset.dicom_to_nifti_dataset`; the ``_folder`` name makes the runner resolve the path."""
    return dicom_to_nifti_dataset(dicom_folder, output_path)


OPS = {
    "extract_slices": extract_slices_dataset,
    "extract_annotations": extract_annotations_dataset,
    "draw_annotations": draw_2D_annotations,
    "skull_strip": skull_CTA_dataset,
    "register": register_CTA_dataset,
    "register_mask": register_mask_dataset,
    "register_annotation": register_annotation_dataset,
    "mip": mip_dataset,
    "resample": resampling_dataset,
    "qc_volume": qc_volume,
    "qc_dataset": qc_dataset,
    "from_dicom": from_dicom,
    "reorient": reorient_dataset,
    "window": windowing_dataset,
    "normalize": intensity_normalization_dataset,
    "rescale": rescale_intensity_dataset,
    "crop_pad": crop_and_pad_dataset,
    "crop_content": crop_to_content_dataset,
    "resample_spacing": resample_to_spacing_dataset,
    "resample_to_reference": resample_to_reference_dataset,
    "brain_mask": generate_brain_mask_dataset,
    "apply_mask": apply_mask_dataset,
    "remap_labels": remap_labels_dataset,
    "bounding_boxes": extract_bounding_boxes_dataset,
    "stats": compute_volume_statistics_dataset,
}

# External executables an op shells out to; checked before anything runs.
REQUIRES = {"skull_strip": ("fslmaths", "bet")}
