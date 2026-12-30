---
title: rescale_intensity
parent: Quick Operations (nii)
nav_order: 11
---

# `rescale_intensity`

Linearly rescale a NIfTI volume's intensities to a target range.

```python
rescale_intensity(
    nii_path: str,
    output_path: str,
    out_min: float = 0.0,
    out_max: float = 1.0,
    in_min: Optional[float] = None,
    in_max: Optional[float] = None,
    debug: bool = False
) -> Union[str, list[str]]
```

## Overview

Maps intensities linearly to `[out_min, out_max]`. Values are first clipped to the
input range `[in_min, in_max]` (defaulting to the volume's own min/max), then
mapped. This is the plain linear counterpart to
[`intensity_normalization`](../functions/transforms/intensity_normalization.md), which offers
z-score / percentile / histogram modes — use `rescale_intensity` when you just
want a fixed output range (e.g. `0–255` for 8-bit export).

The output is saved as `<PREFIX>_rescaled.nii.gz` in `float32`.

## Parameters

| Name          | Type    | Default    | Description                                                |
|---------------|---------|------------|------------------------------------------------------------|
| `nii_path`    | `str`   | *required* | Path to the input `.nii.gz` file. Or a folder, see [Folder input](#folder-input). |
| `output_path` | `str`   | *required* | Directory where the rescaled volume is saved.             |
| `out_min`     | `float` | `0.0`      | Lower bound of the output range.                          |
| `out_max`     | `float` | `1.0`      | Upper bound of the output range.                          |
| `in_min`      | `float` | `None`     | Lower bound of the input range (default: data min).       |
| `in_max`      | `float` | `None`     | Upper bound of the input range (default: data max).       |
| `debug`       | `bool`  | `False`    | If `True`, logs the output path and ranges.               |

## Returns

`str` – Path to the saved rescaled file.

A folder input returns `list[str]`: the saved paths, one per processed file.

## Output File

```
<PREFIX>_rescaled.nii.gz
```

## Folder input

`nii_path` may be a folder: every NIfTI file in it is processed with the same options. A file that fails is logged and skipped; if every file fails, the first error is raised. A folder with no NIfTI files raises `FileNotFoundError`.

```python
from nidataset import rescale_intensity

rescale_intensity("scans/", "out/", out_min=0, out_max=1, in_min=-1000, in_max=1000)
```

With `in_min`/`in_max` left as `None`, each file is scaled by its own range; set them to treat all files alike.

## Exceptions

| Exception           | Condition                                    |
|---------------------|----------------------------------------------|
| `FileNotFoundError` | Input file does not exist                    |
| `ValueError`        | Input file is not a valid `.nii.gz` / `.nii` |
| `ValueError`        | `out_max <= out_min`, or the input range is empty |

## Usage Notes

- **Clipping**: values outside `[in_min, in_max]` are clamped before mapping.
- **Fixed windows**: set `in_min`/`in_max` explicitly to rescale a known intensity
  window consistently across volumes (values outside clamp to the range ends).
- Output is always `float32`.

## Examples

### Rescale to 0–255

```python
from nidataset.transforms import rescale_intensity

rescale_intensity("scan.nii.gz", "out/", out_min=0, out_max=255)
# Output: out/scan_rescaled.nii.gz
```

![CT slice before and after mapping 0-80 HU to 0-255](../images/ops/rescale_intensity.png)
*Same grey scale in both panels: the output has more contrast.*

### Rescale a fixed input window to [0, 1]

```python
rescale_intensity(
    "scan.nii.gz", "out/",
    out_min=0, out_max=1,
    in_min=25, in_max=75,
)
```

## Typical Workflow

```python
from nidataset.transforms import rescale_intensity

# Normalize to a fixed 8-bit range for export / visualization
out = rescale_intensity(
    nii_path="data/scan.nii.gz",
    output_path="data/rescaled/",
    out_min=0,
    out_max=255,
    debug=True,
)
print(f"Rescaled volume: {out}")
```
