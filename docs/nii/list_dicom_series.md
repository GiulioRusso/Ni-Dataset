---
title: list_dicom_series
parent: Quick Operations (nii)
nav_order: 15
---

# `list_dicom_series`

List the DICOM series found directly in a folder.

```python
list_dicom_series(dicom_dir: str) -> list[dict]
```

## Overview

Returns one dictionary per series with `series_uid`, `n_slices`, `description` and
`modality`. Sub-folders are not searched. Shell: `nii from-dicom DIR --list`.

## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `dicom_dir` | `str` | *required* | Folder with `.dcm` files |

## Returns

`list[dict]`: empty when the folder has no DICOM.

## Exceptions

| Exception | Condition |
|-----------|-----------|
| `FileNotFoundError` | `dicom_dir` is not a folder |

## Examples

```python
from nidataset.transforms import list_dicom_series

for s in list_dicom_series("dicom/case_01/"):
    print(s["series_uid"], s["n_slices"], s["description"])
```

![A folder of DICOM files and the volume built from it](../images/ops/dicom_to_nifti.png)
*The series listed here are what `series_uid` selects.*
