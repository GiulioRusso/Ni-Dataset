# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) (pre-1.0: minor bumps may add features).

## [0.10.1] - 2026-12-30

### Changed (breaking)
Every `*_dataset` function is gone (`split_dataset` and `check_dataset` stay): the function without
the suffix takes a NIfTI file or a folder. Update your imports and these arguments:

| 0.10.0 | 0.10.1 |
|--------|--------|
| `X_dataset(nii_folder, ...)` | `X(nii_path, ...)` with a folder |
| `nii_folder`, `mask_folder` | `nii_path`, `mask_path` |
| `nii_folder_a`, `nii_folder_b` | `nii_path_a`, `nii_path_b` |
| `annotation_folder`, `transform_folder`, `registered_folder` | `annotation_path`, `transform_path`, `registered_path` |
| `extract_annotations(saving_mode="slice"/"volume")` | `extraction_mode="slice"/"volume"`; `saving_mode="case"/"view"` is for folders only |
| `extract_slices_dataset`, `extract_annotations_dataset`, `overlay_mask_on_volume_dataset` returning a count | a flat list of saved paths |
| `dicom_to_nifti_dataset(root, out)` | `dicom_to_nifti(root, out, all_series=True)` |
| `skull_CTA` mask `<case>_skulled_mask.nii.gz` | `<case>_mask.nii.gz` |

- A scan's mask is also looked up as `<case>/<case>_mask.nii.gz` in the mask folder, so
  `skull-strip` output can be passed to `register`.
- Pipeline files use the same argument names (`nii_path`, `mask_path`, ...).
- `compute_volume_statistics` and `compare_volumes` on folders need `output_path` and return the CSV path.
- A folder input logs and skips a bad file; if every file fails, the first error is raised
  (`nii` exits `2`, was `1`).

### Added
- Bundled MNI152 template (ICBM 2009c Nonlinear Asymmetric, brain only) and its mask:
  `nidataset.templates.MNI152_BRAIN` / `MNI152_BRAIN_MASK`. McGill licence, see
  `nidataset/data/LICENSE-MNI152.txt`.
- `nii register`: `--template` and `--template-mask` default to the bundled pair.
- Pipeline placeholders `{mni152_brain}` and `{mni152_brain_mask}`.

### Removed
- Screenshots made from real scans in the documentation.

## [0.10.0] - 2026-12-27

### Changed
These change the results of existing workflows. Check them before rerunning.

- `crop_and_pad` and `swap_nifti_views` keep voxel values and on-disk dtype exactly.
  Before, integer labels could come back rescaled (1 as 0.996).
- `intensity_normalization`, `windowing` and `rescale_intensity` really store
  float32, even when the input is an integer volume.
- `from_2D_to_3D_coords`: the `coronal` mapping was wrong and now matches the
  convention of `extract_annotations`.
- `extract_annotations` gives one annotation per connected lesion, not one per label
  value (`split_components=False` restores the old behaviour). Annotation counts change.
- `register_annotation` with `recalculate_bbox=True` writes one box per lesion and
  keeps its label value, instead of one box of value 1.
- `extract_bounding_boxes`: `voxel_size` defaults to the file header spacing, not
  3 x 3 x 3 mm, so the volume threshold keeps different regions.
- `extract_annotations` in `volume` mode with `center` output: `CENTER_Z` is the middle
  slice of the box, not the first one.
- `resample_to_reference`, `apply_transform` and `register_CTA` fill voxels outside the
  field of view with the input minimum, not 0 (`fill_value` / `--fill` to choose).
- `resampling`: the output origin is shifted so the field of view is preserved; values
  and alignment differ slightly.
- `intensity_normalization(method="histogram")` maps equal inputs to equal outputs.
- `dicom_to_nifti` raises `ValueError` when a folder holds several series (pass `series_uid`).
- `compute_volume_statistics_dataset` with masks skips scans without a usable mask
  instead of using the whole volume. An empty or wrong-shaped mask raises `ValueError`.
- `numpy_to_nifti` names the output after the input without `.npy` / `.npz` only, so
  `case.v2.npy` gives `case.v2.nii.gz`.
- `nii` folder commands exit `1` when some files failed or were skipped.
- A pipeline step that produces no outputs now fails.

### Added
- `nii` commands: `info`, `reorient`, `window`, `normalize`, `resample`, `resample-to`,
  `apply-transform`, `crop-pad`, `apply-mask`, `remap-labels`, `brain-mask`, `bbox`,
  `stats`, `compare`, `split`, `slices`, `annotations`, `mip`, `overlay`, `skull-strip`,
  `register`, `register-mask`, `register-annotation`, `to-numpy`, `from-numpy`;
  `from-dicom` gains `--series-uid`, `--all` and `--list`.
- `nii qc`: quality control from the main command.
- Functions: `volume_info`, `reorient`, `reorient_dataset`, `resample_to_spacing`,
  `resample_to_spacing_dataset`, `list_dicom_series`, `dicom_to_nifti_dataset`,
  `apply_mask`, `apply_mask_dataset`, `remap_labels`, `remap_labels_dataset`.
- `overlay_mask_on_volume_dataset` also accepts masks named `<PREFIX>_mask.nii.gz`.
- `interpolation` for `resampling`; `hausdorff_mm` in `compare_volumes`;
  `patient_regex` and `mask_folder` in `split_dataset`.
- Pipeline ops: `from_dicom`, `reorient`, `window`, `normalize`, `rescale`, `crop_pad`,
  `crop_content`, `resample_spacing`, `resample_to_reference`, `brain_mask`,
  `apply_mask`, `remap_labels`, `bounding_boxes`, `stats`.
- Before/after figures for the operations in the documentation (`docs/make_images.py`).

### Fixed
- QC: corrupt or truncated files are reported as errors (`readable_data`,
  `readable_image` / `mask` / `annotation`) instead of crashing; one bad item no longer
  stops a dataset run; relative CSV paths are also resolved from the CSV folder; JSON
  reports are valid (NaN / inf as `null`).
- `nifti_to_dicom`: valid Study, Series and FrameOfReference UIDs shared by all slices;
  float data is stored with `RescaleSlope` / `RescaleIntercept` instead of being
  truncated; slice thickness is written.
- `resampling` no longer truncates integer types and keeps values within the input range.
- `mip` keeps the input dtype and header.
- `register_mask_dataset` and `register_annotation_dataset` strip only the trailing
  `_mask` / `_bbox` from names.
- `generate_brain_mask` gives a clear `ValueError` when no foreground is left.
- macOS `._*` files are ignored in dataset folders.
- Pipelines: malformed braces are reported at validation; the manifest is written
  before and after every step.
- Views warn when the array axes are not (left-right, back-front, down-up).

## 0.9.1 - 2026-10-17

### Changed
- PyPI metadata lists only `Programming Language :: Python :: 3` instead of
  each minor version; `requires-python = ">=3.9"` is unchanged.

## 0.9.0 - 2026-10-15

### Added
- `nidataset.pipeline`: config-driven pipelines. Describe a dataset and ordered
  steps in YAML (`pip install "nidataset[yaml]"`) or JSON, run with `nii run
  pipeline.yaml` or `nid.run_pipeline(path)`. The whole config is validated
  before anything runs; each run writes `run_manifest.json` (nidataset version,
  config hash, per-step timing and outputs). `nii run --only STEP[,STEP]` reruns
  selected steps.
- `examples/ct_pipeline/`: end-to-end CT example (QC, slices, annotations,
  registration, MIP, resampling) with a synthetic data generator, so it runs
  in seconds without patient data.
- Tests for slices, preprocessing, analysis, transforms, volume, both CLIs and
  the pipeline; world-coordinate invariant tests for rotate/flip/crop/crop-and-pad
  and resampling. Tests needing FSL are marked `fsl` and skip without it.
- GitHub Actions CI (Python 3.9–3.13, Ubuntu and macOS, ruff, coverage gate 70%)
  and a tag-triggered release workflow using PyPI Trusted Publishing.
- `CITATION.cff`, `CONTRIBUTING.md`, this changelog.

### Fixed
- `draw_3D_boxes`: `MAX` coordinates are now inclusive, matching `extract_annotations`,
  `extract_bounding_boxes` and `dataset_annotations_info` (boxes were drawn one voxel
  short on every axis), and a negative `MIN` no longer wraps around to the opposite
  side of the volume.
- `register_CTA` / `register_CTA_dataset`: `learning_rate` was silently ignored (the
  rate was always re-estimated). It now defaults to `None` (estimate, as before) and
  an explicit value is honoured. New `random_seed` (default `42`) seeds the metric
  sampling, which was previously seeded from the wall clock, so registrations are
  now reproducible run to run.
- `dicom_to_nifti`: slices are now ordered along the slice normal before the
  volume is assembled. SimpleITK skips that sort on its first call in a process,
  which produced a volume shifted in world space for series whose files are not
  stored in normal order (e.g. after `nifti_to_dicom` of a left-handed affine).
- `dicom_to_nifti` / `nifti_to_dicom` no longer leave the process in the `C`
  locale (set by GDCM), which made Python's default text encoding ASCII for the
  rest of the run.

### Changed
- Minimum Python is now 3.9 (3.8 is end-of-life).
- `QCConfig.load` shares its JSON/YAML loader with the pipeline; the missing-PyYAML
  error now suggests `pip install "nidataset[yaml]"`.
- Codebase linted and formatted with ruff (`E, F, I, B, UP, RUF`).

## [0.8.0] - 2026-07-08

### Added
- `nii` CLI: rotate, flip, crop, crop-to-content, rescale, DICOM conversion, preview.
- `nidataset.qc` quality-control module and its CLI.

[0.10.1]: https://github.com/GiulioRusso/Ni-Dataset/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/GiulioRusso/Ni-Dataset/releases/tag/v0.10.0
[0.8.0]: https://github.com/GiulioRusso/Ni-Dataset/compare/v0.7.0...v0.8.0
