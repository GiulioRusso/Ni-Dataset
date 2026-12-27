---
title: dicom_to_nifti_dataset
parent: Quick Operations (nii)
nav_order: 14
---

# `dicom_to_nifti_dataset`

Convert every DICOM series in every folder below a root folder (root included).

```python
dicom_to_nifti_dataset(
    dicom_root: str,
    output_path: str,
    debug: bool = False
) -> List[str]
```

## Overview

Each output is named after the folder path relative to `dicom_root`, with separators
replaced by `_` (the root itself uses its own name). A folder with several series gets
`_1`, `_2`, ... suffixes in [`list_dicom_series`](list_dicom_series.md) order.
Folders that fail are logged and skipped. Shell: `nii from-dicom ROOT out/ --all`.

## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `dicom_root` | `str` | *required* | Top folder to search |
| `output_path` | `str` | *required* | Output directory |
| `debug` | `bool` | `False` | Log each output |

## Returns

`List[str]`: saved NIfTI paths.

## Exceptions

| Exception | Condition |
|-----------|-----------|
| `FileNotFoundError` | `dicom_root` is not a folder, or holds no DICOM series |

## Examples

```python
from nidataset.transforms import dicom_to_nifti_dataset

dicom_to_nifti_dataset("dicom/", "out/")
```

![A folder of DICOM files becoming one volume](../images/ops/dicom_to_nifti.png)
*Each series found becomes one volume.*
