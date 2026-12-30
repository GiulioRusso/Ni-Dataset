---
name: nidataset
description: Inspect, convert, reorient, resample, mask, register, QC and analyze NIfTI/DICOM brain-imaging volumes and datasets with the nidataset Python package and its `nii` CLI. Use whenever the user asks to convert DICOM<->NIfTI, rotate/flip/crop/reorient/resample scans, window or normalize intensities, apply masks or remap labels, skull-strip or register CTA volumes to a template, extract 2D slices or annotations for ML, split a dataset by patient, run QC on scans or image/mask pairs, compute statistics or Dice, or run a multi-step YAML/JSON pipeline (`nii run`).
---

# nidataset

Prefer this over hand-rolled nibabel/SimpleITK code: it keeps the affine, dtype and
label values correct. Written for nidataset 0.10.1.

## Rules

1. Start with `nii info` and `nii qc`. Broken geometry ruins everything after it.
2. View names mean array axes (axial = axis 2). If the orientation is not RAS or LAS,
   run `nii reorient` before exporting slices, annotations, MIPs or overlays.
3. Masks and label maps: always resample with `--interpolation nearest`. The default
   B-spline blends labels.
4. `crop-pad` keeps values > 0 and pads with 0. Do not use it on raw HU: apply a brain
   mask or a window first.
5. Registration writes a `.tfm`. Reuse it for the masks and boxes of the same scan
   instead of registering them again.
6. Pass a folder instead of writing a loop, in the CLI and in Python.

## CLI

`nii <command> PATH OUTPUT_DIR [options]`. PATH is a file or a folder, except `crop`,
`apply-transform`, `preview`, `register-mask`, `register-annotation` and `from-numpy`
(file only) and `split` (folder only). `nii <command> --help` lists every option.

Exit codes: `0` ok, `1` some files of a folder failed or were skipped, `2` error.
`nii qc` returns `1` only with `--strict`.

```bash
# inspect and analyse
nii info scans/
nii qc scans/ --strict
nii qc --pair scan.nii.gz mask.nii.gz
nii stats scans/ report/ --mask masks/
nii compare pred.nii.gz truth.nii.gz --metrics dice hausdorff_mm
nii split scans/ splits/ --patient-regex "^(sub-\d+)" --masks masks/ --copy

# geometry
nii reorient scans/ out/ --orientation RAS
nii resample scans/ out/ --spacing 1
nii resample masks/ out/ --spacing 1 --interpolation nearest
nii resample-to scan.nii.gz out/ --reference fixed.nii.gz
nii rotate scan.nii.gz out/ --k 1 --axes 0 1
nii flip scans/ out/ --axis 0
nii crop-content scan.nii.gz out/ --threshold -500 --margin 2
nii crop-pad masked/ out/ --size 128 128 128

# intensities and masks
nii window scans/ out/ --preset brain
nii normalize scans/ out/ --method zscore
nii brain-mask scans/ masks/ --threshold 15 100
nii apply-mask scans/ out/ --mask masks/ --outside -1000
nii remap-labels seg.nii.gz out/ --map 2=1 3=1
nii bbox seg.nii.gz out/ --label 1

# 2D exports
nii slices scans/ out/ --view axial
nii annotations boxes/ out/ --view axial --format box
nii mip scan.nii.gz out/ --window 10
nii overlay scan.nii.gz out/ --mask mask.nii.gz

# conversion
nii from-dicom dicom/case_01/ --list
nii from-dicom dicom/ out/ --all
nii to-dicom scan.nii.gz out/
```

Folder commands with `--mask` look for the scan's file name or `<PREFIX>_mask.nii.gz`.

## Register CTA to a template

`skull-strip` needs FSL; `register` does not. Mask names must end with `_mask.nii.gz`,
annotation names with `_bbox.nii.gz`.

```bash
nii brain-mask scan.nii.gz masks/
nii register scan.nii.gz reg/ --mask masks/scan_mask.nii.gz   # bundled MNI152; or --template T --template-mask M
nii register-mask lesion_mask.nii.gz reg/ --transform reg/scan_transformation.tfm --reference reg/scan_registered.nii.gz
nii register-annotation lesion_bbox.nii.gz reg/ --transform reg/scan_transformation.tfm --reference reg/scan_registered.nii.gz
```

## Pipelines

For a repeatable chain write a config, not a script; see `examples/ct_pipeline/pipeline.yaml`.
Each step is an `op:` plus the keyword arguments of the function it wraps. Strings may use
`{<dataset key>}`, `{output}`, `{view}`,
`{mni152_brain}` and `{mni152_brain_mask}`. The config is validated before anything runs, and
the run writes `run_manifest.json`. List the ops with `sorted(nid.pipeline.OPS)`.

```bash
nii run pipeline.yaml
nii run pipeline.yaml --only register,register_mask
```

## Python

Same operations, one function each. Path arguments take a file or a folder. A folder returns a list
(`compute_volume_statistics` / `compare_volumes` need `output_path` and return the CSV path); a bad file is
logged and skipped, and if every file fails the first error is raised. `dicom_to_nifti(root, out,
all_series=True)` converts a whole tree. The bundled template paths are
`from nidataset.templates import MNI152_BRAIN, MNI152_BRAIN_MASK`.

```python
import nidataset as nid

nid.volume_info("scan.nii.gz")["orientation"]
nid.reorient("scan.nii.gz", "out/", orientation="RAS")
nid.resample_to_spacing("mask.nii.gz", "out/", spacing=1.0, interpolation="nearest")
nid.remap_labels("seg.nii.gz", "out/", mapping={2: 1})
nid.compute_volume_statistics("scan.nii.gz", mask_path="mask.nii.gz")
nid.qc.check_dataset("scans/").status   # "ok", "warning" or "error"
nid.run_pipeline("pipeline.yaml")
```

Undo a crop or pad (e.g. to return a prediction to the original grid):
`nid.resample_to_reference("pred.nii.gz", "scan.nii.gz", "out/", interpolation="nearest")`.

Full reference: https://giuliorusso.github.io/Ni-Dataset/
