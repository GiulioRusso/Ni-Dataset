---
title: reorient
parent: Quick Operations (nii)
nav_order: 9
---

# `reorient`

Reorder and flip the voxel axes of a NIfTI volume to a given orientation, losslessly.

```python
reorient(
    nii_path: str,
    output_path: str,
    orientation: str = "RAS",
    debug: bool = False
) -> Union[str, list[str]]
```

## Overview

Values and dtype are unchanged and the affine is updated, so every voxel keeps its world
position. With `RAS` the array axes run left-right, back-front, down-up, which is what
the view names (`axial`, `coronal`, `sagittal`) assume.

The output is saved as `<PREFIX>_<ORIENTATION>.nii.gz`. Shell: `nii reorient`.

## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `nii_path` | `str` | *required* | Input NIfTI file Or a folder, see [Folder input](#folder-input). |
| `output_path` | `str` | *required* | Output directory |
| `orientation` | `str` | `"RAS"` | Direction of each axis: one of L/R, one of P/A, one of I/S, in any order |
| `debug` | `bool` | `False` | Log the output path |

## Returns

`str`: path to the saved file.

A folder input returns `list[str]`: the saved paths, one per processed file.

## Folder input

`nii_path` may be a folder: every NIfTI file in it is processed with the same options. A file that fails is logged and skipped; if every file fails, the first error is raised. A folder with no NIfTI files raises `FileNotFoundError`.

```python
from nidataset import reorient

reorient("scans/", "out/", orientation="RAS")
```

## Exceptions

| Exception | Condition |
|-----------|-----------|
| `FileNotFoundError` | Input file does not exist |
| `ValueError` | Invalid `orientation`, or the volume is not 3D |

## Examples

```python
from nidataset.spatial import reorient

reorient("scan.nii.gz", "out/", orientation="RAS")
# Output: out/scan_RAS.nii.gz
```

![A PIL-oriented volume before and after reorientation to RAS](../images/ops/reorient.png)
*The same array slice is a true axial view only after reorientation.*
