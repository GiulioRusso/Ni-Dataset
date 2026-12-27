---
title: Home
nav_order: 1
---

<div align="center">

  <!-- headline -->
  <center><h1><img align="center" src="./images/logo.png" width=100px> NIfTI Dataset Management</h1></center>

  <!-- PyPI badges -->
  <a href="https://pypi.org/project/nidataset/">
    <img src="https://badge.fury.io/py/nidataset.svg" alt="PyPI version">
  </a>
  <a href="https://pepy.tech/project/nidataset">
    <img src="https://pepy.tech/badge/nidataset" alt="Downloads">
  </a>
  <a href="https://pypi.org/project/nidataset/">
    <img src="https://img.shields.io/pypi/pyversions/nidataset.svg" alt="Python versions">
  </a>
  <a href="https://pypi.org/project/nidataset/">
    <img src="https://img.shields.io/pypi/l/nidataset.svg" alt="License">
  </a>

</div>

<br>

**NIfTI dataset toolkit for CT/MRI deep-learning pipelines: slice extraction, registration, QC, preprocessing — no ML dependencies.**

Official GitHub repository available [here](https://github.com/GiulioRusso/Ni-Dataset). <br>

## 🚀 Quick start

```bash
pip install nidataset            # add [yaml] for YAML pipeline / QC configs
```

```python
import nidataset as nid

print(nid.qc.check_dataset("scans/").status)  # orientation, spacing, NaN, ... before anything else
nid.resampling_dataset("scans/", "resampled/", desired_volume=(224, 224, 128), saving_mode="folder")
nid.extract_slices_dataset("resampled/", "slices/", view="axial", saving_mode="view")
nid.extract_annotations_dataset("labels/", "annotations/", view="axial", saving_mode="view")
```

Or describe the whole chain in one config and run it from the shell — see [Pipelines](pipeline/index.md):

```bash
nii run pipeline.yaml            # QC -> slices -> registration -> ... + run_manifest.json
```

## 🆕 One command per task

| Task | Commands |
|------|----------|
| Inspect and analyse | `nii info`, `nii stats`, `nii compare`, `nii split` |
| Geometry | `nii reorient`, `rotate`, `flip`, `crop`, `crop-content`, `crop-pad`, `resample`, `resample-to`, `apply-transform` |
| Intensities and masks | `nii window`, `normalize`, `rescale`, `brain-mask`, `apply-mask`, `remap-labels`, `bbox` |
| 2D exports | `nii slices`, `annotations`, `mip`, `overlay`, `preview` |
| Brain CTA | `nii skull-strip`, `register`, `register-mask`, `register-annotation` |
| Conversion | `nii from-dicom`, `to-dicom`, `to-numpy`, `from-numpy` |
| Pipelines and QC | `nii run`, `niqc` |

```bash
nii reorient scans/ out/ --orientation RAS
```

![reorient a volume to RAS](./images/ops/reorient.png)

```bash
nii window scans/ out/ --preset brain
```

![CT brain window](./images/ops/windowing.png)

```bash
nii brain-mask scans/ masks/
```

![threshold-based brain mask](./images/ops/generate_brain_mask.png)

```bash
nii bbox seg.nii.gz out/ --label 1
```

![bounding boxes around lesions](./images/ops/extract_bounding_boxes.png)

Every command, with its figure, is in the [`nii` CLI reference](nii/cli.md). The figures show a synthetic head.

Folder runs return exit code `1` when some files failed or were skipped, `2` on errors.
Some behaviour changed since 0.9.1: read the [changelog](https://github.com/GiulioRusso/Ni-Dataset/blob/main/CHANGELOG.md) before rerunning old workflows.

## 🧭 Where to go next

| I want to… | Go to |
|------------|-------|
| Install, extras, FSL, templates | [Installation](installation.md) |
| Run a reproducible multi-step pipeline | [Pipelines (`nii run`)](pipeline/index.md) |
| Check a dataset before training | [Quality Control](qc/index.md) |
| Do one operation from the shell | [Quick Operations (`nii`)](nii/index.md) |
| Look up a function | [Package Functions](functions/index.md) |
| See what changed | [Changelog](https://github.com/GiulioRusso/Ni-Dataset/blob/main/CHANGELOG.md) |
| Cite nidataset | [`CITATION.cff`](https://github.com/GiulioRusso/Ni-Dataset/blob/main/CITATION.cff) |

<img align="center" src="./images/nidataset.png" width=1000px>

Check [here](https://github.com/GiulioRusso/Python-tutorials/blob/main/NIfTI-Guide.md) for a complete NIfTI guide <br>

## 👨‍💻 Authors
- [Giulio Russo](https://www.linkedin.com/in/russogiulio/)
- [Ciro Russo, PhD](https://www.linkedin.com/in/ciro-russo-b14056100/)

## ⚖️ License

MIT License

