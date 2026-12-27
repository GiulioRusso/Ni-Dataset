---
title: Pipelines (nii run)
nav_order: 6
---

# 🔁 Pipelines (`nii run`)

<img src="../images/pipeline.png" width="100%">

Chain nidataset operations — DICOM conversion, QC, reorientation, resampling, masks,
intensities, slices, registration — in **one config file** and run them with a single command.
Every run is validated up front and leaves a `run_manifest.json` behind, so you
know exactly which version, settings and outputs produced a dataset.

```bash
pip install "nidataset[yaml]"    # YAML configs (JSON works without the extra)
nii run pipeline.yaml
```

```python
import nidataset as nid

manifest = nid.run_pipeline("pipeline.yaml")
```

![nii run: four chained steps with their outputs and the run manifest](../images/ops/pipeline_steps.png)
*`nii run`: each step reads the output of an earlier one, and the manifest records them all.*

## Worked example: from DICOM to model-ready volumes

`dicom/` holds one sub-folder of `.dcm` files per case. Save as `pipeline.yaml` next to it.

```yaml
dataset:
  dicom: dicom
output: output

steps:
  - op: from_dicom
    dicom_folder: "{dicom}"

  - op: reorient
    nii_folder: "{output}/from_dicom"
    orientation: RAS

  - op: resample_spacing
    nii_folder: "{output}/reorient"
    spacing: 1.0

  - op: brain_mask
    nii_folder: "{output}/resample_spacing"
    threshold: [0, 100]

  - op: apply_mask
    nii_folder: "{output}/resample_spacing"
    mask_folder: "{output}/brain_mask"
    outside_value: -1000

  - op: window
    nii_folder: "{output}/apply_mask"
    preset: brain
```

```bash
nii run pipeline.yaml
```

For one case folder `dicom/scan/` this writes:

```text
output/from_dicom/scan.nii.gz
output/reorient/scan_RAS.nii.gz
output/resample_spacing/scan_RAS_resampled_spacing.nii.gz
output/brain_mask/scan_RAS_resampled_spacing_mask.nii.gz
output/apply_mask/scan_RAS_resampled_spacing_masked.nii.gz
output/window/scan_RAS_resampled_spacing_masked_windowed_brain.nii.gz
output/run_manifest.json
```

Starting from raw NIfTI scans? Drop `from_dicom`, add `scans: scans` under `dataset`,
and set `nii_folder: "{scans}"` in `reorient`. The threshold brain mask is simple:
check the masks, or use `skull_strip` (FSL) for CTA.

| Reorient | Resample |
|---|---|
| ![reorient to RAS](../images/ops/reorient.png) | ![resample to a voxel spacing](../images/ops/resample_to_spacing.png) |

| Brain mask | Apply mask | Window |
|---|---|---|
| ![brain mask](../images/ops/generate_brain_mask.png) | ![apply mask](../images/ops/apply_mask.png) | ![CT window](../images/ops/windowing.png) |

## Try the repository example

The repository ships a complete example on synthetic data (two tiny "heads" with
a lesion, plus a template), so nothing real is needed:

```bash
git clone https://github.com/GiulioRusso/Ni-Dataset
cd Ni-Dataset/examples/ct_pipeline
pip install "nidataset[yaml]"
python make_synthetic.py        # writes ./data
nii run pipeline.yaml           # writes ./output and ./output/run_manifest.json
```

Source: [`examples/ct_pipeline/pipeline.yaml`](https://github.com/GiulioRusso/Ni-Dataset/blob/main/examples/ct_pipeline/pipeline.yaml).

## Config file

```yaml
dataset:                       # named inputs; relative paths resolve against this file
  images: data/images
  masks: data/masks
  annotations: data/annotations
  template: /path/to/MNI152_T1_1mm_brain.nii.gz
  template_mask: /path/to/MNI152_T1_1mm_brain_mask.nii.gz

output: output                 # run folder

steps:                         # executed top to bottom
  - op: qc_dataset
    dataset_path: "{images}"

  - op: extract_slices
    views: [axial, coronal, sagittal]   # one run per view
    nii_folder: "{images}"
    saving_mode: view
    save_stats: true

  - op: register
    nii_folder: "{images}"
    mask_folder: "{masks}"
    template_path: "{template}"
    template_mask_path: "{template_mask}"
    saving_mode: folder

  - op: register_mask           # reuses the transforms written by `register`
    mask_folder: "{masks}"
    transform_folder: "{output}/register/transforms"
    registered_folder: "{output}/register/registered"
    saving_mode: folder
```

| Key | Meaning |
|-----|---------|
| `dataset` | Named paths. Referenced in steps as `{name}`. |
| `output` | Run folder. Each step writes to `{output}/<step name>` unless it sets `output_path`. |
| `steps[].op` | Operation to run (table below). |
| `steps[].name` | Step name (default: the `op`). Required to be unique: name repeated ops, e.g. `name: extract_masks`. |
| `steps[].views` | Optional list of `axial` / `coronal` / `sagittal`: the step runs once per view, and `{view}` is available. |
| any other key | Passed as a keyword argument to the underlying nidataset function. Lists become tuples. |

**Placeholders** in string values: `{<dataset key>}`, `{output}`, `{view}`. Quote
them in YAML (`"{images}"`), otherwise YAML reads braces as a mapping. Later steps
read the outputs of earlier ones through `{output}/<step name>/...`.

## Operations

Each op is a thin name for an existing function, so that function's page is the
reference for its options.

| `op` | Function | Notes |
|------|----------|-------|
| `from_dicom` | [`dicom_to_nifti_dataset`](../nii/dicom_to_nifti_dataset.md) | `dicom_folder`; converts every series below it |
| `qc_dataset` | [`qc.check_dataset`](../qc/check_dataset.md) | `dataset_path` (folder or CSV), optional `config_path`. Writes `qc_dataset.json` |
| `qc_volume` | [`qc.check_volume`](../qc/check_volume.md) | `nii_path`, optional `config_path`. Writes `<case>_qc.json` |
| `stats` | [`compute_volume_statistics_dataset`](../functions/analysis/compute_volume_statistics_dataset.md) | Writes a CSV; optional `mask_folder` |
| `reorient` | [`reorient_dataset`](../nii/reorient_dataset.md) |  |
| `resample` | [`resampling_dataset`](../functions/preprocessing/resampling_dataset.md) | Target voxel count, `desired_volume` |
| `resample_spacing` | [`resample_to_spacing_dataset`](../functions/preprocessing/resample_to_spacing_dataset.md) | Target voxel size, `spacing` |
| `resample_to_reference` | [`resample_to_reference_dataset`](../functions/transforms/resample_to_reference_dataset.md) | `reference_path` |
| `crop_pad` | [`crop_and_pad_dataset`](../functions/volume/crop_and_pad_dataset.md) | `target_shape` |
| `crop_content` | [`crop_to_content_dataset`](../nii/crop_to_content_dataset.md) |  |
| `window` | [`windowing_dataset`](../functions/transforms/windowing_dataset.md) | `preset`, or `window_center` and `window_width` |
| `normalize` | [`intensity_normalization_dataset`](../functions/transforms/intensity_normalization_dataset.md) |  |
| `rescale` | [`rescale_intensity_dataset`](../nii/rescale_intensity_dataset.md) |  |
| `brain_mask` | [`generate_brain_mask_dataset`](../functions/volume/generate_brain_mask_dataset.md) |  |
| `apply_mask` | [`apply_mask_dataset`](../functions/volume/apply_mask_dataset.md) | `mask_folder` |
| `remap_labels` | [`remap_labels_dataset`](../functions/volume/remap_labels_dataset.md) | `mapping`, `binarize` |
| `bounding_boxes` | [`extract_bounding_boxes_dataset`](../functions/volume/extract_bounding_boxes_dataset.md) | `mask_folder` |
| `extract_slices` | [`extract_slices_dataset`](../functions/slices/extract_slices_dataset.md) |  |
| `extract_annotations` | [`extract_annotations_dataset`](../functions/slices/extract_annotations_dataset.md) |  |
| `draw_annotations` | [`draw_2D_annotations`](../functions/draw/draw_2D_annotations.md) | Single image and CSV; use `{view}` to draw one per view |
| `mip` | [`mip_dataset`](../functions/preprocessing/mip_dataset.md) |  |
| `skull_strip` | [`skull_CTA_dataset`](../functions/preprocessing/skull_CTA_dataset.md) | Needs FSL (`bet`, `fslmaths`) on `PATH` |
| `register` | [`register_CTA_dataset`](../functions/preprocessing/register_CTA_dataset.md) | Masks named `<case>_mask.nii.gz` |
| `register_mask` | [`register_mask_dataset`](../functions/preprocessing/register_mask_dataset.md) |  |
| `register_annotation` | [`register_annotation_dataset`](../functions/preprocessing/register_annotation_dataset.md) | Annotations named `<case>_bbox.nii.gz` |

The list is also available in Python as `nid.pipeline.OPS`.

## Validation before anything runs

`nii run` checks the whole file first and reports **every** problem at once:
unknown ops, misspelled or missing arguments (checked against the function
signature), unknown placeholders, input paths that don't exist, `views` on an op
that can't use them, and FSL missing for `skull_strip`. Nothing is written until
the config is valid.

```text
error: invalid pipeline config:
  - step 'register' (register): got an unexpected keyword argument 'iterations'; accepted kwargs: [...]
  - step 'skull_strip': op 'skull_strip' needs ['fslmaths', 'bet'] on PATH (not found). Install FSL ...
```

Inputs that live under `output` are not required to exist yet: they are produced
by earlier steps.

## Rerunning part of a pipeline

```bash
nii run pipeline.yaml --only register,register_mask
```

```python
nid.run_pipeline("pipeline.yaml", only=["register", "register_mask"])
```

Selected steps run in config order. Outputs of skipped steps must already be on
disk.

## Run manifest

Each run writes `<output>/run_manifest.json`. It is written before the first step and
after every step (`status: running`), so an interrupted run leaves a trace.

```json
{
  "nidataset_version": "0.9.0",
  "python": "3.12.4",
  "config": "/abs/path/pipeline.yaml",
  "config_sha256": "f165ad3e…",
  "output": "/abs/path/output",
  "only": null,
  "started": "2026-10-15T12:00:00+00:00",
  "finished": "2026-10-15T12:00:02+00:00",
  "status": "ok",
  "steps": [
    {
      "step": "extract_slices", "op": "extract_slices",
      "function": "nidataset.slices.extract_slices_dataset", "view": "axial",
      "kwargs": {"nii_folder": "/abs/path/data/images", "saving_mode": "view", "...": "..."},
      "status": "ok", "seconds": 0.05, "result": 64,
      "output_path": "/abs/path/output/extract_slices", "n_files": 65
    }
  ]
}
```

A step fails when it raises an error, or when it produces no outputs (every input
failed or was skipped). The step is recorded with `"status": "failed"`, the run stops
and `nii run` exits with code `2`:

```text
error: step 'apply_mask' (apply_mask) produced no outputs; see warnings above
```
`n_files` counts the files in the step's output folder after the call (steps with
`views` share a folder, so the count accumulates).

## Using real data

- **Layout**: images `<case>.nii.gz`, brain masks `<case>_mask.nii.gz`,
  annotations `<case>_bbox.nii.gz` (labelled boxes). Use one folder each.
- **Template**: FSL ships MNI152 templates in `$FSLDIR/data/standard/`
  (`MNI152_T1_1mm_brain.nii.gz`, `MNI152_T1_1mm_brain_mask.nii.gz`); point
  `template` / `template_mask` at them.
- **Registration settings**: the example overrides `number_iterations` and
  `metric_sampling_percentage` for its tiny volumes; drop them for real scans.
- **Skull stripping**: install [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/#/install/index)
  and run from a terminal that sources FSL's profile (IDEs often don't). Paths
  with spaces are fine.
- **QC first**: keep `qc_dataset` as the first step; check `qc_dataset.json` for
  orientation or spacing outliers before trusting the rest of the run.

## Common recipes

| Goal | Step |
|------|------|
| 2D slices in every view | `op: extract_slices`, `nii_folder: "{images}"`, `views: [axial, coronal, sagittal]`, `saving_mode: view` |
| Mask slices next to the images | `op: extract_slices`, `name: extract_masks`, `nii_folder: "{masks}"` |
| Per-slice annotation CSVs | `op: extract_annotations`, `nii_folder: "{annotations}"`, `data_mode: radius` |
| Check annotations visually | `op: draw_annotations` with `{view}` in `image_path` / `annotation_path` |
| Skull stripping | `op: skull_strip` (needs FSL) |
| Template registration + labels | `op: register`, then `register_mask` and `register_annotation` |
| Maximum intensity projection | `op: mip` |
| Fixed volume size | `op: resample`, `desired_volume: [224, 224, 128]` |
| QC of one scan / whole dataset | `op: qc_volume` / `op: qc_dataset` |

Rerun a single stage with `nii run pipeline.yaml --only register`. To process
several datasets, keep one config file per dataset.
