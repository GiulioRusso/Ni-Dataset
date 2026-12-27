---
title: from_2D_to_3D_coords
parent: Draw
grand_parent: Package Functions
nav_order: 3
---

# `from_2D_to_3D_coords`

Convert 2D slice-based coordinates to 3D volumetric coordinates based on anatomical view.

```python
from_2D_to_3D_coords(
    df: pd.DataFrame,
    view: str
) -> pd.DataFrame
```

## Overview

Maps annotations made on 2D slices (the convention of [`extract_annotations`](../slices/extract_annotations.html)) back to the volume's array axes `(X, Y, Z)`.

| `view`       | 3D `(X, Y, Z)` = 2D  |
|--------------|----------------------|
| `"axial"`    | `(Y, X, slice)`      |
| `"coronal"`  | `(Y, slice, X)`      |
| `"sagittal"` | `(slice, Y, X)`      |

## Parameters

| Name   | Type           | Default    | Description |
|--------|----------------|------------|-------------|
| `df`   | `pd.DataFrame` | *required* | Exactly 3 columns (`X`, `Y`, `SLICE_NUMBER`) or exactly 6 (`X_MIN`, `Y_MIN`, `SLICE_NUMBER_MIN`, `X_MAX`, `Y_MAX`, `SLICE_NUMBER_MAX`). |
| `view` | `str`          | *required* | `"axial"`, `"coronal"` or `"sagittal"`. |

## Returns

`pd.DataFrame` – A new dataframe with columns `X, Y, Z` or `X_MIN, Y_MIN, Z_MIN, X_MAX, Y_MAX, Z_MAX`. The input is not modified.

## Exceptions

| Exception    | Condition |
|--------------|-----------|
| `ValueError` | Unknown view, column count other than 3 or 6, or missing column names |

## Examples

### Points

```python
import pandas as pd
from nidataset.draw import from_2D_to_3D_coords

points = pd.DataFrame({"X": [45], "Y": [32], "SLICE_NUMBER": [10]})

print(from_2D_to_3D_coords(points, view="axial"))
#     X   Y   Z
# 0  32  45  10
```

![How 2D image axes map to 3D axes in each view](../../images/ops/from_2D_to_3D_coords.png)

*Follow the two arrows: they name the 3D axis behind 2D x and y.*

### Boxes in the three views

```python
boxes = pd.DataFrame({
    "X_MIN": [10], "Y_MIN": [20], "SLICE_NUMBER_MIN": [30],
    "X_MAX": [15], "Y_MAX": [25], "SLICE_NUMBER_MAX": [35]
})

for view in ["axial", "coronal", "sagittal"]:
    print(view, from_2D_to_3D_coords(boxes, view).values.tolist())
# axial [[20, 10, 30, 25, 15, 35]]
# coronal [[20, 30, 10, 25, 35, 15]]
# sagittal [[30, 20, 10, 35, 25, 15]]
```

### Keep a score column

Extra columns are not accepted: pass the coordinates only and join the rest afterwards. [`draw_3D_boxes`](draw_3D_boxes.html) can then use `SCORE`.

```python
from nidataset.draw import draw_3D_boxes

detections = boxes.assign(SCORE=[0.9])
boxes_3d = from_2D_to_3D_coords(detections.drop(columns="SCORE"), view="axial")
boxes_3d["SCORE"] = detections["SCORE"]

draw_3D_boxes(boxes_3d, "scan.nii.gz", "out/", intensity_based_on_score=True)
```
