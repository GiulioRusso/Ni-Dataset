---
title: remap_labels_dataset
parent: Volume
grand_parent: Package Functions
nav_order: 12
---

# `remap_labels_dataset`

Run [`remap_labels`](remap_labels.html) on every file of a folder.

```python
remap_labels_dataset(
    nii_folder: str,
    output_path: str,
    mapping: Optional[dict] = None,
    binarize: bool = False,
    debug: bool = False
) -> list[str]
```

## Parameters

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `nii_folder` | `str` | *required* | Folder with the input volumes. |
| `output_path` | `str` | *required* | Output directory, created if missing. |
| `mapping` | `dict` | `None` | `{old: new}` label values, replaced all at once (`{1: 2, 2: 1}` swaps). Unlisted labels stay. |
| `binarize` | `bool` | `False` | After `mapping`, set every value `> 0` to `1` and the rest to `0`. |
| `debug` | `bool` | `False` | Log details. |

## Returns

`list[str]` – Paths of the saved files.

## Examples

```python
from nidataset.volume import remap_labels_dataset

remap_labels_dataset("segs/", "out/", mapping={2: 1})
```

![Label remapping and binarization](../../images/ops/remap_labels.png)

*The same operation is applied to every file in the folder.*

Command line:

```bash
nii remap-labels segs/ out/ --map 2=1
```
