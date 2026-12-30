---
title: remap_labels
parent: Volume
grand_parent: Package Functions
nav_order: 11
---

# `remap_labels`

Change the label values of a segmentation, or binarize it. Saves `<PREFIX>_remapped.nii.gz` with the smallest integer type that holds the result. At least one of `mapping` and `binarize` is required.

```python
remap_labels(
    nii_path: str,
    output_path: str,
    mapping: Optional[dict] = None,
    binarize: bool = False,
    debug: bool = False
) -> Union[str, list[str]]
```

## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `nii_path` | `str` | *required* | Input 3D NIfTI file. Or a folder, see [Folder input](#folder-input). |
| `output_path` | `str` | *required* | Output directory, created if missing. |
| `mapping` | `dict` | `None` | `{old: new}` label values, replaced all at once (`{1: 2, 2: 1}` swaps). Unlisted labels stay. |
| `binarize` | `bool` | `False` | After `mapping`, set every value `> 0` to `1` and the rest to `0`. |
| `debug` | `bool` | `False` | Log details. |

## Returns

`str` – Path to the saved file.

A folder input returns `list[str]`: the saved paths, one per processed file.

## Folder input

`nii_path` may be a folder: every NIfTI file in it is processed with the same options. A file that fails is logged and skipped; if every file fails, the first error is raised. A folder with no NIfTI files raises `FileNotFoundError`.

```python
from nidataset import remap_labels

remap_labels("labels/", "out/", mapping={2: 1, 3: 1})
```

## Examples

```python
from nidataset.volume import remap_labels

# label 2 becomes 1
remap_labels("seg.nii.gz", "out/", mapping={2: 1})

# or: any label becomes 1
remap_labels("seg.nii.gz", "out_binary/", binarize=True)
```

![Label remapping and binarization](../../images/ops/remap_labels.png)

*Check the colours: they are the label values.*

Command line:

```bash
nii remap-labels seg.nii.gz out/ --map 2=1
nii remap-labels seg.nii.gz out/ --binarize
```
