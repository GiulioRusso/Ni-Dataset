---
title: reorient_dataset
parent: Quick Operations (nii)
nav_order: 10
---

# `reorient_dataset`

Reorient every NIfTI file in a folder. Batch version of [`reorient`](reorient.md).

```python
reorient_dataset(
    nii_folder: str,
    output_path: str,
    orientation: str = "RAS",
    debug: bool = False
) -> List[str]
```

## Overview

Files that fail are skipped with a warning.

## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `nii_folder` | `str` | *required* | Folder with NIfTI files |
| `output_path` | `str` | *required* | Output directory |
| `orientation` | `str` | `"RAS"` | See [`reorient`](reorient.md) |
| `debug` | `bool` | `False` | Log details |

## Returns

`List[str]`: output paths, one per processed file.

## Exceptions

| Exception | Condition |
|-----------|-----------|
| `FileNotFoundError` | Folder does not exist or has no NIfTI files |

## Examples

```python
from nidataset.spatial import reorient_dataset

reorient_dataset("scans/", "out/", orientation="RAS")
```

![A PIL-oriented volume before and after reorientation to RAS](../images/ops/reorient.png)
*Every file ends up in the same axis order.*
