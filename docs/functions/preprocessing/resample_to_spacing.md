---
title: resample_to_spacing
parent: Preprocessing
grand_parent: Package Functions
nav_order: 13
---

# `resample_to_spacing`

Resample a volume to a target voxel spacing in mm. Saves `<PREFIX>_resampled_spacing.nii.gz`. Each axis gets `max(1, round(size * old / new))` voxels, centred on the input field of view.

```python
resample_to_spacing(
    nii_path: str,
    output_path: str,
    spacing: Union[float, tuple] = (1.0, 1.0, 1.0),
    interpolation: str = 'bspline',
    debug: bool = False
) -> str
```

## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `nii_path` | `str` | *required* | Input 3D NIfTI file. |
| `output_path` | `str` | *required* | Output directory, created if missing. |
| `spacing` | `float or tuple` | `(1.0, 1.0, 1.0)` | Target spacing in mm, in array-axis order; one number means isotropic. |
| `interpolation` | `str` | `"bspline"` | `"bspline"`, `"linear"` or `"nearest"` (masks and label maps). |
| `debug` | `bool` | `False` | Log details. |

## Returns

`str` – Path to the saved file.

## Examples

```python
from nidataset.preprocessing import resample_to_spacing

resample_to_spacing("scan.nii.gz", "out/", spacing=1.0)

# masks and label maps
resample_to_spacing("mask.nii.gz", "out/", spacing=1.0, interpolation="nearest")
```

![Zoom on a lesion before and after resampling to 3 mm voxels](../../images/ops/resample_to_spacing.png)

*Each orange cell is one voxel: the cells get bigger.*

Command line:

```bash
nii resample scan.nii.gz out/ --spacing 1
```
