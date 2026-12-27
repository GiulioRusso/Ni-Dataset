---
title: volume_info
parent: Utility
grand_parent: Package Functions
nav_order: 3
---

# `volume_info`

Read the metadata of one NIfTI file. Nothing is written.

```python
volume_info(
    nii_path: str
) -> dict
```

## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `nii_path` | `str` | *required* | NIfTI file. |

## Returns

`dict` – `file`, `shape`, `spacing` (mm), `orientation` (e.g. `"RAS"`), `dtype` (on disk), `min`, `max`, `size_mm`, `sform_code`, `qform_code`.

## Examples

```python
from nidataset.utility import volume_info

info = volume_info("scan.nii.gz")
print(info["shape"], info["spacing"], info["orientation"])
```

![Metadata returned for one scan](../../images/ops/volume_info.png)

*Nothing is written, you only get the dictionary.*

Command line:

```bash
nii info scan.nii.gz
```
