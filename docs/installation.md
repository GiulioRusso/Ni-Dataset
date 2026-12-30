---
title: Installation and Import
nav_order: 2
---

# ⬇️ Installation and Import

nidataset is available on [PyPI](https://pypi.org/project/nidataset/) and needs **Python 3.9 or newer**:

```bash
pip install nidataset
```

and is imported as:

```python
import nidataset as nid
```

## Optional extras

| Extra | Install | Enables |
|-------|---------|---------|
| `yaml` | `pip install "nidataset[yaml]"` | YAML configs for [`nii run`](pipeline/index.md) and `nii qc --config`. JSON configs work without it. |
| `dev` | `pip install -e ".[dev]"` (from a clone) | `pytest`, `pytest-cov`, `ruff` for development. |

The full dependency list lives in [`pyproject.toml`](https://github.com/GiulioRusso/Ni-Dataset/blob/main/pyproject.toml).

## External tools

- **FSL** — only for skull stripping ([`skull_CTA`](functions/preprocessing/skull_CTA.md),
  `nii skull-strip`, pipeline op `skull_strip`). Install it from the
  [FSL website](https://fsl.fmrib.ox.ac.uk/fsl/docs/#/install/index) and make sure
  `bet` and `fslmaths` are on `PATH`; run from a terminal that sources FSL's profile.
- **Registration templates** — [`register_CTA`](functions/preprocessing/register_CTA.md)
  needs a template brain and brain mask. One MNI152 pair is [bundled](#bundled-mni152-template).
  FSL also ships MNI152 templates in `$FSLDIR/data/standard/`, but those copies are covered
  by FSL's licence, which is for non-commercial use.

## Bundled MNI152 template

The package ships the ICBM 152 Nonlinear Asymmetric 2009c template (T1w, 1 mm, brain only,
193 x 229 x 193) and its brain mask. Nothing is downloaded. The two constants are file paths:

```python
from nidataset import register_CTA
from nidataset.templates import MNI152_BRAIN, MNI152_BRAIN_MASK

register_CTA("scan.nii.gz", "scan_mask.nii.gz", MNI152_BRAIN, MNI152_BRAIN_MASK, "out/")
```

`nii register` uses this pair when `--template` and `--template-mask` are omitted, and
[pipelines](pipeline/index.md) have the `{mni152_brain}` and `{mni152_brain_mask}` placeholders.
The template is an MRI: to register CT to it keep the default multi-modal metric (mutual
information) and check the result.

**Licence.** These two files are not under the nidataset MIT licence. They are copyright
(C) 1993-2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute,
McGill University, and may be used, modified and redistributed for any purpose as long as the
copyright notice is kept. The notice and the changes made to the files are in
[`LICENSE-MNI152.txt`](https://github.com/GiulioRusso/Ni-Dataset/blob/main/nidataset/data/LICENSE-MNI152.txt).

**Citation.**

- Fonov et al., *Unbiased average age-appropriate atlases for pediatric studies*,
  NeuroImage 54(1), 2011. [doi:10.1016/j.neuroimage.2010.07.033](https://doi.org/10.1016/j.neuroimage.2010.07.033)
- Fonov et al., *Unbiased nonlinear average age-appropriate brain templates from birth to
  adulthood*, NeuroImage 47(S1), 2009, S102. [doi:10.1016/S1053-8119(09)70884-5](https://doi.org/10.1016/S1053-8119%2809%2970884-5)

## Command-line tools

Installing the package also installs the `nii` command: single operations on files or
folders ([docs](nii/cli.md)), quality control with `nii qc` ([docs](qc/cli.md)) and
pipelines with `nii run` ([docs](pipeline/index.md)).
