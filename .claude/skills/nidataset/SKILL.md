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
6. Pass a folder instead of writing a loop, in the CLI and in Python (exceptions below).

## CLI

`nii <command> PATH OUTPUT_DIR [options]`. PATH is a file or a folder, except `crop`,
`apply-transform`, `preview`, `register-mask`, `register-annotation` and `from-numpy`
(file only) and `split` (folder only). `nii <command> --help` lists every option.

Exit codes: `0` ok, `1` some files of a folder failed or were skipped, `2` error
(`slices` and `annotations` do not report `1`: check their output).
`nii qc` returns `1` only with `--strict`.

```bash
nii info scans/
nii qc scans/ --strict
nii qc --pair scan.nii.gz mask.nii.gz
nii stats scans/ report/ --mask masks/
nii compare pred.nii.gz truth.nii.gz --metrics dice hausdorff_mm
nii split scans/ splits/ --patient-regex "^(sub-\d+)" --masks masks/ --copy
nii reorient scans/ out/ --orientation RAS
nii resample scans/ out/ --spacing 1
nii resample masks/ out/ --spacing 1 --interpolation nearest
nii resample-to scan.nii.gz out/ --reference fixed.nii.gz
nii rotate scan.nii.gz out/ --k 1 --axes 0 1
nii flip scans/ out/ --axis 0
nii crop-content scan.nii.gz out/ --threshold -500 --margin 2
nii crop-pad masked/ out/ --size 128 128 128
nii window scans/ out/ --preset brain
nii normalize scans/ out/ --method zscore
nii brain-mask scans/ masks/ --threshold 15 100
nii apply-mask scans/ out/ --mask masks/ --outside -1000
nii remap-labels seg.nii.gz out/ --map 2=1 3=1
nii bbox seg.nii.gz out/ --label 1
nii slices scans/ out/ --view axial
nii annotations boxes/ out/ --view axial --format box
nii mip scan.nii.gz out/ --window 10
nii overlay scan.nii.gz out/ --mask mask.nii.gz
nii from-dicom dicom/case_01/ --list
nii from-dicom dicom/ out/ --all
nii to-dicom scan.nii.gz out/
```

## File names and folder layouts

`<case>` is the file name without `.nii.gz`.

- `apply-mask`, `stats`, `overlay` and `split --masks` pair a scan with the mask of the same file
  name, else `<case>_mask.nii.gz`, else `<case>/<case>_mask.nii.gz`. `register` on a folder skips the
  same-name match.
- `brain-mask` and `skull-strip` write `<case>_mask.nii.gz`. Other ops add their own suffix (`_masked`,
  `_resampled_spacing`, `_RAS`, ...), so rename before pairing again: a resampled
  `x_mask.nii.gz` no longer ends in `_mask`. `skull-strip` also writes `<case>_skulled_clipped.nii.gz`.
- Most folder ops write flat into the output folder. Only these take `saving_mode` (default
  `"case"`); the CLI does not expose it and uses `"case"`, except `resample --size` (`"folder"`):

| function, on a folder | `"case"` | the other value |
|---|---|---|
| `extract_slices`, `extract_annotations`, `mip` | `<out>/<case>/<view>/` | `"view"`: `<out>/<view>/` |
| `resampling` | `<out>/<case>/` | `"folder"`: `<out>/` |
| `skull_CTA` | `<out>/<case>/` | `"folder"`: `<out>/skulled/`, `<out>/masks/` |
| `register_CTA` | `<out>/<case>/` | `"folder"`: `<out>/registered/`, `<out>/transforms/` |
| `register_mask`, `register_annotation` | `<out>/<case>/` | `"folder"`: `<out>/` |

In `extract_annotations`, `saving_mode` is only the folder layout. `extraction_mode` (CLI
`--per`) sets the CSV content: `"slice"` writes `<case>_<view>_<NNN>.csv` per annotated slice,
`"volume"` one `<case>.csv`; `data_mode` (`--format`) is `"center"`, `"box"` or `"radius"`.
A trailing `_bbox` is dropped from CSV names, not from the `<case>/` folder name.

## Register CTA to a template

`register` does not need FSL; `skull-strip` does. The preprocessing assumes CT intensities.
Skull-strip masks go straight into `register` (with `saving_mode="folder"` pass `skull/masks/`):

```bash
nii skull-strip scans/ skull/
nii register scans/ reg/ --mask skull/
```

Inputs for the other two must be `<case>_mask.nii.gz` and `<case>_bbox.nii.gz` (not `.nii`).
One scan:

```bash
nii brain-mask scan.nii.gz masks/
nii register scan.nii.gz reg/ --mask masks/scan_mask.nii.gz   # bundled MNI152; or --template T --template-mask M
nii register-mask lesion_mask.nii.gz reg/ --transform reg/scan_transformation.tfm --reference reg/scan_registered.nii.gz
nii register-annotation lesion_bbox.nii.gz reg/ --transform reg/scan_transformation.tfm --reference reg/scan_registered.nii.gz
```

`register-mask` and `register-annotation` take one file in the CLI. For folders use Python (or a
pipeline). Python has no default template: pass the bundled one or your own.

```python
import nidataset as nid
from nidataset.templates import MNI152_BRAIN, MNI152_BRAIN_MASK

# brain_masks/<case>_mask.nii.gz, lesions/<case>_mask.nii.gz, boxes/<case>_bbox.nii.gz
nid.register_CTA("scans/", "brain_masks/", MNI152_BRAIN, MNI152_BRAIN_MASK, "reg/",
                 saving_mode="folder", cleanup=True)
nid.register_mask("lesions/", "reg/transforms", "reg/registered", "reg_masks/", saving_mode="folder")
nid.register_annotation("boxes/", "reg/transforms", "reg/registered", "reg_boxes/", saving_mode="folder")
```

With the default `"case"` layout pass `"reg/"` as both transform and reference folder, and keep
the same `saving_mode` in all three calls. Scans without a mask, and masks without a transform,
are skipped with a warning.

The bundled template is not MIT: keep McGill's notice (`data/LICENSE-MNI152.txt` in the package)
with copies and cite Fonov et al. (NeuroImage 2009, 2011).

## Pipelines

For a repeatable chain write a config, not a script; see `examples/ct_pipeline/pipeline.yaml`.
Each step is an `op:` plus the keyword arguments of the function it wraps. Strings may use
`{<dataset key>}`, `{output}`, `{view}`, `{mni152_brain}` and `{mni152_brain_mask}`. Each step
writes to `{output}/<name>` (`name` defaults to `op`). The config is validated before anything
runs, and the run writes `run_manifest.json`. List the ops with `sorted(nid.pipeline.OPS)`.

```yaml
dataset: {images: scans, brain_masks: brain_masks, lesions: lesions}
output: out
steps:
  - op: register
    nii_path: "{images}"
    mask_path: "{brain_masks}"
    template_path: "{mni152_brain}"
    template_mask_path: "{mni152_brain_mask}"
    saving_mode: folder
    cleanup: true
  - op: register_mask
    mask_path: "{lesions}"
    transform_path: "{output}/register/transforms"
    registered_path: "{output}/register/registered"
    saving_mode: folder
```

Run with `nii run pipeline.yaml`, or part of it with `--only register,register_mask`.

## Python

Same operations, one function each; there are no `*_dataset` twins (`split_dataset` and
`qc.check_dataset` are their own operations). Pass a folder as the input path to process it.

- File only: `apply_transform`, `crop_volume`, `create_slice_montage`, `swap_nifti_views`,
  `volume_info`, `nifti_to_numpy`, `numpy_to_nifti`, `nifti_to_dicom` and the `draw_*` functions.
- Folder only: `split_dataset`, `dataset_images_info`, `dataset_annotations_info`,
  `generate_heatmap_volume`. `dicom_to_nifti(root, out, all_series=True)` converts a whole tree.
- A folder returns a list of written paths (`compute_volume_statistics` / `compare_volumes`
  need `output_path` and return the CSV path). A failed or skipped file is logged and left out,
  so the list can be shorter than the input: match results by name, not by position. An error is
  raised only if files failed and none succeeded.

```python
import nidataset as nid

nid.volume_info("scan.nii.gz")["orientation"]
nid.resample_to_spacing("mask.nii.gz", "out/", spacing=1.0, interpolation="nearest")
nid.compute_volume_statistics("scan.nii.gz", mask_path="mask.nii.gz")
nid.extract_annotations("boxes/", "out/", extraction_mode="volume", data_mode="box", saving_mode="view")
nid.qc.check_dataset("scans/").status   # "ok", "warning" or "error"
nid.run_pipeline("pipeline.yaml")
```

Undo a crop or pad (e.g. to return a prediction to the original grid):
`nid.resample_to_reference("pred.nii.gz", "scan.nii.gz", "out/", interpolation="nearest")`.

Full reference: https://giuliorusso.github.io/Ni-Dataset/
