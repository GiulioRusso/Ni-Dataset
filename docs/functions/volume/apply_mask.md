---
title: apply_mask
parent: Volume
grand_parent: Package Functions
nav_order: 9
---

# `apply_mask`

Keep the voxels where a mask is positive and set all the others to `outside_value`. Saves `<PREFIX>_masked.nii.gz`. The input data type is kept when `outside_value` fits in it.

```python
apply_mask(
    nii_path: str,
    mask_path: str,
    output_path: str,
    outside_value: float = 0.0,
    debug: bool = False
) -> Union[str, list[str]]
```

## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `nii_path` | `str` | *required* | Input 3D NIfTI file. Or a folder, see [Folder input](#folder-input). |
| `mask_path` | `str` | *required* | 3D mask with the same shape. Voxels `> 0` are kept. |
| `output_path` | `str` | *required* | Output directory, created if missing. |
| `outside_value` | `float` | `0.0` | Value written outside the mask (e.g. `-1000` for CT air). |
| `debug` | `bool` | `False` | Log details. |

## Returns

`str` – Path to the saved file.

A folder input returns `list[str]`: the saved paths, one per processed file.

## Folder input

`nii_path` may be a folder; `mask_path` is then a folder too. Each scan's mask is the file in `mask_path` with the same name or `<PREFIX>_mask.nii.gz` (also in a `<PREFIX>/` subfolder); scans without one are skipped with a warning. A file that fails is logged and skipped; if every file fails, the first error is raised. A folder with no NIfTI files raises `FileNotFoundError`.

```python
from nidataset import apply_mask

apply_mask("scans/", "masks/", "out/", outside_value=-1000)
```

## Examples

```python
from nidataset.volume import apply_mask

apply_mask("scan.nii.gz", "mask.nii.gz", "out/", outside_value=-1000)
# Output: out/scan_masked.nii.gz
```

![Scan, brain mask and masked scan](../../images/ops/apply_mask.png)

*Everything outside the mask takes the outside value.*

Command line:

```bash
nii apply-mask scan.nii.gz out/ --mask mask.nii.gz --outside -1000
```
