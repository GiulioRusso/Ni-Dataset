---
title: resample_to_spacing_dataset
parent: Preprocessing
grand_parent: Package Functions
nav_order: 14
---

# `resample_to_spacing_dataset`

Run [`resample_to_spacing`](resample_to_spacing.html) on every file of a folder. Files that fail are logged and skipped.

```python
resample_to_spacing_dataset(
    nii_folder: str,
    output_path: str,
    spacing: Union[float, tuple] = (1.0, 1.0, 1.0),
    interpolation: str = 'bspline',
    debug: bool = False
) -> list
```

## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `nii_folder` | `str` | *required* | Folder with the input volumes. |
| `output_path` | `str` | *required* | Output directory, created if missing. |
| `spacing` | `float or tuple` | `(1.0, 1.0, 1.0)` | Target spacing in mm, in array-axis order; one number means isotropic. |
| `interpolation` | `str` | `"bspline"` | `"bspline"`, `"linear"` or `"nearest"` (masks and label maps). |
| `debug` | `bool` | `False` | Log details. |

## Returns

`list` – Paths of the saved files.

## Examples

```python
from nidataset.preprocessing import resample_to_spacing_dataset

resample_to_spacing_dataset("scans/", "out/", spacing=(0.5, 0.5, 1.0))
```

![Zoom on a lesion before and after resampling to 3 mm voxels](../../images/ops/resample_to_spacing.png)

*The same operation is applied to every file in the folder.*

Command line:

```bash
nii resample scans/ out/ --spacing 0.5 0.5 1
```
