"""
Pipeline op registry: step ``op`` name -> existing nidataset function.

Step kwargs are passed straight to the function, so the function's own
signature and docs are the reference for each op. The runner injects
``output_path``.
"""

from __future__ import annotations

import os

from .._helpers import ensure_dir, strip_nifti_ext
from ..analysis import compute_volume_statistics
from ..draw import draw_2D_annotations
from ..preprocessing import (
    mip,
    register_annotation,
    register_CTA,
    register_mask,
    resample_to_spacing,
    resampling,
    skull_CTA,
)
from ..qc import QCConfig, check_dataset, check_volume, to_json
from ..slices import extract_annotations, extract_slices
from ..spatial import crop_to_content, reorient
from ..transforms import (
    dicom_to_nifti,
    intensity_normalization,
    resample_to_reference,
    rescale_intensity,
    windowing,
)
from ..volume import (
    apply_mask,
    crop_and_pad,
    extract_bounding_boxes,
    generate_brain_mask,
    remap_labels,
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
    """Run :func:`nidataset.dicom_to_nifti` with ``all_series=True``; the ``_folder`` name makes the runner
    resolve the path."""
    return dicom_to_nifti(dicom_folder, output_path, all_series=True)


OPS = {
    "extract_slices": extract_slices,
    "extract_annotations": extract_annotations,
    "draw_annotations": draw_2D_annotations,
    "skull_strip": skull_CTA,
    "register": register_CTA,
    "register_mask": register_mask,
    "register_annotation": register_annotation,
    "mip": mip,
    "resample": resampling,
    "qc_volume": qc_volume,
    "qc_dataset": qc_dataset,
    "from_dicom": from_dicom,
    "reorient": reorient,
    "window": windowing,
    "normalize": intensity_normalization,
    "rescale": rescale_intensity,
    "crop_pad": crop_and_pad,
    "crop_content": crop_to_content,
    "resample_spacing": resample_to_spacing,
    "resample_to_reference": resample_to_reference,
    "brain_mask": generate_brain_mask,
    "apply_mask": apply_mask,
    "remap_labels": remap_labels,
    "bounding_boxes": extract_bounding_boxes,
    "stats": compute_volume_statistics,
}

# External executables an op shells out to; checked before anything runs.
REQUIRES = {"skull_strip": ("fslmaths", "bet")}

# Ops writing many images per scan: the manifest records how many, not every path.
COUNTED = ("extract_slices", "extract_annotations")
