---
title: Quick Operations (nii)
nav_order: 5
has_children: true
---

# ⚡ Quick Operations (`nii`)

Fast, everyday NIfTI edits — the kind you would otherwise open a Python REPL for —
available both as a Python API and as the **`nii`** shell command (installed as a
`pyproject.toml` entry point, alongside `niqc`).

Where `niqc` answers *"is this dataset trustworthy?"*, `nii` **changes** volumes:
it is the shell front-end for the geometric and conversion helpers.

## Commands

| Task | Python | `nii` command |
|------|--------|---------------|
| Reorient to RAS | [`reorient`](reorient.md) / [`_dataset`](reorient_dataset.md) | `nii reorient` |
| Rotate by 90 degree steps | [`rotate_volume`](rotate_volume.md) / [`_dataset`](rotate_volume_dataset.md) | `nii rotate` |
| Mirror along an axis | [`flip_volume`](flip_volume.md) / [`_dataset`](flip_volume_dataset.md) | `nii flip` |
| Crop to a box | [`crop_volume`](crop_volume.md) | `nii crop` |
| Crop to the foreground | [`crop_to_content`](crop_to_content.md) / [`_dataset`](crop_to_content_dataset.md) | `nii crop-content` |
| Rescale intensities | [`rescale_intensity`](rescale_intensity.md) / [`_dataset`](rescale_intensity_dataset.md) | `nii rescale` |
| DICOM to NIfTI | [`dicom_to_nifti`](dicom_to_nifti.md) / [`_dataset`](dicom_to_nifti_dataset.md), [`list_dicom_series`](list_dicom_series.md) | `nii from-dicom` |
| NIfTI to DICOM | [`nifti_to_dicom`](nifti_to_dicom.md) | `nii to-dicom` |

All other commands (info, stats, compare, split, resample, window, normalize, masks,
slices, annotations, MIP, overlay, preview, skull strip, registration, NumPy, pipelines)
are in the [CLI reference](cli.md), each with an example and a figure.

![nii reorient before and after](../images/ops/reorient.png)
*`nii reorient scan.nii.gz out/`: the array axes change, the anatomy stays in place.*

## Geometry is preserved

Every geometric operation updates the **affine** in step with the data, so a flip
or rotation never silently corrupts left/right or orientation metadata — a marker
voxel keeps its world coordinate before and after. See the
[CLI reference](cli.md) for the shell interface.
