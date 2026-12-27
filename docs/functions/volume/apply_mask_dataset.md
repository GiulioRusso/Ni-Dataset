---
title: apply_mask_dataset
parent: Volume
grand_parent: Package Functions
nav_order: 10
---

# `apply_mask_dataset`

Run [`apply_mask`](apply_mask.html) on every file of a folder. The mask of each scan is the file in `mask_folder` with the same name or `<PREFIX>_mask.nii.gz`; scans without a mask are skipped with a warning.

```python
apply_mask_dataset(
    nii_folder: str,
    mask_folder: str,
    output_path: str,
    outside_value: float = 0.0,
    debug: bool = False
) -> list[str]
```

## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `nii_folder` | `str` | *required* | Folder with the input volumes. |
| `mask_folder` | `str` | *required* | Folder with the masks. |
| `output_path` | `str` | *required* | Output directory, created if missing. |
| `outside_value` | `float` | `0.0` | Value written outside the mask (e.g. `-1000` for CT air). |
| `debug` | `bool` | `False` | Log details. |

## Returns

`list[str]` – Paths of the saved files.

## Examples

```python
from nidataset.volume import apply_mask_dataset

apply_mask_dataset("scans/", "masks/", "out/")
```

![Scan, brain mask and masked scan](../../images/ops/apply_mask.png)

*The same operation is applied to every file in the folder. Everything outside each mask is blanked.*

Command line:

```bash
nii apply-mask scans/ out/ --mask masks/
```
