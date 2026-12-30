<div align="center">

  <!-- headline -->
  <center><h1><img align="center" src="https://raw.githubusercontent.com/GiulioRusso/Ni-Dataset/main/docs/images/logo.png" width=100px> NIfTI Dataset Management</h1></center>

  <a href="https://pypi.org/project/nidataset/"><img src="https://badgen.net/pypi/v/nidataset" alt="PyPI version"></a>
  <a href="https://pypi.org/project/nidataset/"><img src="https://raw.githubusercontent.com/GiulioRusso/Ni-Dataset/main/docs/images/badges/python.svg" alt="Python 3.9 or later"></a>
  <a href="https://github.com/GiulioRusso/Ni-Dataset/actions/workflows/ci.yml"><img src="https://github.com/GiulioRusso/Ni-Dataset/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/GiulioRusso/Ni-Dataset/actions/workflows/ci.yml"><img src="https://raw.githubusercontent.com/GiulioRusso/Ni-Dataset/main/docs/images/badges/coverage.svg" alt="Coverage at least 70% (CI gate)"></a>
  <a href="https://github.com/GiulioRusso/Ni-Dataset/blob/main/LICENSE"><img src="https://raw.githubusercontent.com/GiulioRusso/Ni-Dataset/main/docs/images/badges/license.svg" alt="MIT license"></a>
  <a href="https://pepy.tech/project/nidataset"><img src="https://static.pepy.tech/badge/nidataset" alt="Downloads"></a>

</div>

<br>

**NIfTI dataset toolkit for CT/MRI deep-learning pipelines: slice extraction, registration, QC, preprocessing — no ML dependencies.**

```bash
pip install nidataset            # add [yaml] for YAML pipeline / QC configs
```

```python
import nidataset as nid

print(nid.qc.check_dataset("scans/").status)  # orientation, spacing, NaN, ... before anything else
nid.resampling("scans/", "resampled/", desired_volume=(224, 224, 128), saving_mode="folder")
nid.extract_slices("resampled/", "slices/", view="axial", saving_mode="view")
nid.extract_annotations("labels/", "annotations/", view="axial", saving_mode="view")
```

Or chain the same steps in one config and run it from the shell ([example](https://github.com/GiulioRusso/Ni-Dataset/tree/main/examples/ct_pipeline)):

```bash
cd examples/ct_pipeline
python make_synthetic.py         # tiny synthetic dataset, no patient data
nii run pipeline.yaml            # QC -> slices -> registration -> ... + run_manifest.json
```

<img align="center" src="https://raw.githubusercontent.com/GiulioRusso/Ni-Dataset/main/docs/images/nidataset.png" width=1000px>

## ✨ What's inside

- **Slices for ML**: extract 2D slices and matching annotations (center / box / radius) from 3D volumes, in any view, with optional padding.
- **Preprocessing**: skull stripping (FSL), registration to a template and propagation of the transform to masks and annotations, resampling, MIP.
- **Transforms**: intensity normalization, CT windowing presets, rescaling, resampling to a spacing or a reference, DICOM ↔ NIfTI (with series selection).
- **Masks and labels**: brain mask, apply mask, remap labels, lesion bounding boxes.
- **Geometry**: reorient, rotate, flip, crop, crop-to-content, crop-and-pad — all keep the affine in step with the data (tested on world coordinates).
- **QC**: geometry, orientations, NaN/Inf, empty slices, image ↔ mask ↔ annotation coherence, via Python or `nii qc`.
- **Analysis and visualization**: volume comparison (Dice, Hausdorff, …), statistics, dataset splits, overlays, montages.
- **Template**: a bundled brain-only MNI152 pair (`from nidataset.templates import MNI152_BRAIN, MNI152_BRAIN_MASK`).
- **File or folder**: path arguments take one NIfTI file or a folder of them.
- **CLI**: `nii` for single operations on a file or folder (`nii flip scans/ out/ --axis 0`) quality control (`nii qc`) and config-driven pipelines (`nii run`).

## 🆕 One command per task

| Task | Commands |
|------|----------|
| Inspect and analyse | `nii info`, `nii stats`, `nii compare`, `nii split` |
| Geometry | `nii reorient`, `rotate`, `flip`, `crop`, `crop-content`, `crop-pad`, `resample`, `resample-to`, `apply-transform` |
| Intensities and masks | `nii window`, `normalize`, `rescale`, `brain-mask`, `apply-mask`, `remap-labels`, `bbox` |
| 2D exports | `nii slices`, `annotations`, `mip`, `overlay`, `preview` |
| Brain CTA | `nii skull-strip`, `register`, `register-mask`, `register-annotation` |
| Conversion | `nii from-dicom`, `to-dicom`, `to-numpy`, `from-numpy` |
| Pipelines and QC | `nii run`, `nii qc` |

```bash
nii reorient scans/ out/ --orientation RAS
```

![reorient a volume to RAS](https://raw.githubusercontent.com/GiulioRusso/Ni-Dataset/main/docs/images/ops/reorient.png)

```bash
nii window scans/ out/ --preset brain
```

![CT brain window](https://raw.githubusercontent.com/GiulioRusso/Ni-Dataset/main/docs/images/ops/windowing.png)

```bash
nii brain-mask scans/ masks/
```

![threshold-based brain mask](https://raw.githubusercontent.com/GiulioRusso/Ni-Dataset/main/docs/images/ops/generate_brain_mask.png)

```bash
nii bbox seg.nii.gz out/ --label 1
```

![bounding boxes around lesions](https://raw.githubusercontent.com/GiulioRusso/Ni-Dataset/main/docs/images/ops/extract_bounding_boxes.png)

Every command, with its figure, is in the [`nii` CLI reference](https://giuliorusso.github.io/Ni-Dataset/nii/cli.html).

## 📖 Documentation and examples

- Full documentation: [giuliorusso.github.io/Ni-Dataset](https://giuliorusso.github.io/Ni-Dataset/)
- End-to-end CT pipeline: [`examples/ct_pipeline/`](https://github.com/GiulioRusso/Ni-Dataset/tree/main/examples/ct_pipeline)

Dependencies are declared in [`pyproject.toml`](https://github.com/GiulioRusso/Ni-Dataset/blob/main/pyproject.toml). Skull stripping additionally needs a local [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/#/install/index) installation.

## 📚 Used in

<!-- TODO(Giulio): list the publications that used nidataset, with DOIs. -->

If you use nidataset in your research, please cite it ([`CITATION.cff`](https://github.com/GiulioRusso/Ni-Dataset/blob/main/CITATION.cff)).

## 🤝 Contributing

See [`CONTRIBUTING.md`](https://github.com/GiulioRusso/Ni-Dataset/blob/main/CONTRIBUTING.md) and the [`CHANGELOG.md`](https://github.com/GiulioRusso/Ni-Dataset/blob/main/CHANGELOG.md).

Authors: [Giulio Russo](https://www.linkedin.com/in/russogiulio/), [Ciro Russo, PhD](https://www.linkedin.com/in/ciro-russo-b14056100/)

## ⚖️ License

MIT License.

The bundled MNI152 template files in `nidataset/data/` are not MIT: they are distributed under the McGill University
notice in [`LICENSE-MNI152.txt`](https://github.com/GiulioRusso/Ni-Dataset/blob/main/nidataset/data/LICENSE-MNI152.txt).
Cite Fonov et al. if you use them.
