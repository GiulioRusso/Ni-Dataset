---
title: dicom_to_nifti
parent: Quick Operations (nii)
nav_order: 13
---

# `dicom_to_nifti`

Convert one DICOM series from a directory into a single NIfTI volume.

```python
dicom_to_nifti(
    dicom_dir: str,
    output_path: str,
    debug: bool = False,
    series_uid: Optional[str] = None,
    all_series: bool = False
) -> Union[str, list[str]]
```

## Overview

Reads a DICOM series with SimpleITK's GDCM reader and writes it as a single
`.nii.gz` volume, preserving spacing, origin, and orientation. The output is named
after the DICOM directory.

## Parameters

| Name          | Type   | Default    | Description                                            |
|---------------|--------|------------|--------------------------------------------------------|
| `dicom_dir`   | `str`  | *required* | Directory holding the `.dcm` slices.                  |
| `output_path` | `str`  | *required* | Directory where the NIfTI volume is saved.            |
| `debug`       | `bool` | `False`    | If `True`, logs the output path and slice count.      |
| `series_uid`  | `str`  | `None`     | SeriesInstanceUID to convert. Required when the folder holds several series (see [`list_dicom_series`](list_dicom_series.md)). |
| `all_series` | `bool` | `False` | Convert every series below `dicom_dir` and return a list. |

## Returns

`str` – Path to the saved NIfTI file.

With `all_series=True`, `list[str]`: the saved paths.

## Output File

```
<DIRNAME>.nii.gz
```

**Example**: Input directory `dicom/case_01/` → Output `case_01.nii.gz`

## Folder input

With `all_series=True`, every series in every folder below `dicom_dir` (root included) is converted. Each output is named after the folder path relative to `dicom_dir`, with separators replaced by `_` (the root uses its own name); a folder with several series gets `_1`, `_2`, ... suffixes in [`list_dicom_series`](list_dicom_series.md) order. Shell: `nii from-dicom ROOT out/ --all`.

```python
from nidataset import dicom_to_nifti

dicom_to_nifti("dicom/", "out/", all_series=True)
```

## Exceptions

| Exception           | Condition                                              |
|---------------------|--------------------------------------------------------|
| `FileNotFoundError` | `dicom_dir` is not a directory                         |
| `FileNotFoundError` | No DICOM series is found in `dicom_dir`                |
| `ValueError`        | Several series and no `series_uid`, or `series_uid` not in the folder |

## Usage Notes

- **Several series**: nothing is picked for you. The error lists the series UIDs and
  their slice counts. To convert everything, pass
  `all_series=True`, see [Folder input](#folder-input).
- **Geometry preserved**: spacing, origin, and orientation are carried over from
  the DICOM headers.

## Examples

```python
from nidataset.transforms import dicom_to_nifti

dicom_to_nifti("dicom/case_01/", "out/")
# Output: out/case_01.nii.gz
```

![A folder of DICOM files becoming one volume](../images/ops/dicom_to_nifti.png)
*Many slice files become one 3D volume with real spacing.*

## Choose a series

```python
from nidataset.transforms import dicom_to_nifti, list_dicom_series

series = list_dicom_series("dicom/case_01/")
dicom_to_nifti("dicom/case_01/", "out/", series_uid=series[0]["series_uid"])
```
