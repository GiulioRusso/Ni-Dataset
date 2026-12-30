---
title: nii CLI
parent: Quick Operations (nii)
nav_order: 1
---

# `nii` command-line interface
{: .no_toc }

```bash
nii <command> PATH OUTPUT_DIR [options]
nii <command> --help
```

1. TOC
{:toc}

## Files, folders and exit codes

`PATH` is usually a single NIfTI file or a folder of them (auto-detected).
`crop`, `apply-transform`, `preview`, `register-mask`, `register-annotation`
and `from-numpy` take a single file. `split` takes a folder. Commands print the
paths they wrote, or JSON.

| Exit code | Meaning |
|-----------|---------|
| `0` | Success. |
| `1` | A folder run finished, but some files failed or were skipped. A warning names them. |
| `2` | Usage or runtime error, or every file of a folder failed. |

The figures show a synthetic head, not patient data.

## Inspect and analyse

### `nii info`

Print shape, spacing, orientation, dtype and value range as JSON. Writes nothing.

```bash
nii info scan.nii.gz
nii info scans/          # a JSON list
```

![nii info: a CT slice next to the JSON it prints](../images/ops/volume_info.png)
*Look at `orientation` and `spacing` before any other step.*

### `nii stats`

Intensity statistics. A file prints JSON. A folder writes `volume_statistics.csv`.

| Option | Meaning |
|--------|---------|
| `OUTPUT_DIR` | Folder `PATH` only |
| `--mask PATH` | Mask file, or folder of masks (same name or `<PREFIX>_mask.nii.gz`, also in `<PREFIX>/`) |

```bash
nii stats scan.nii.gz --mask brain_mask.nii.gz
nii stats scans/ report/ --mask masks/
```

![nii stats: mask on a CT slice, histogram of the masked voxels and the returned numbers](../images/ops/compute_volume_statistics.png)
*Only voxels inside the mask are counted.*

In a folder run, a scan without a usable mask is skipped (exit `1`).

### `nii compare`

Compare two volumes (JSON) or two folders matched by file name (`volume_comparison.csv`).

| Option | Meaning |
|--------|---------|
| `OUT` | Folders only |
| `--metrics NAME ...` | `correlation`, `dice`, `hausdorff` (voxels), `hausdorff_mm`, `jaccard`, `mae`, `mse`, `psnr`, `volume_diff` (default all) |
| `--mask FILE` | Restrict to a mask (two files only) |

```bash
nii compare mask.nii.gz seg.nii.gz --metrics dice jaccard hausdorff_mm
nii compare pred/ truth/ report/ --metrics dice hausdorff_mm
```

![nii compare: two overlapping lesion masks and the dice, jaccard and Hausdorff values](../images/ops/compare_volumes.png)
*Partial overlap gives a low Dice; `hausdorff_mm` is the worst surface distance.*

`psnr` is `null` for identical volumes.

### `nii split`

Split a folder into train, val and test. Writes `split.json`.

| Option | Meaning |
|--------|---------|
| `--ratios A B C` | Default `0.7 0.15 0.15` |
| `--seed INT` | Shuffle seed (default 42) |
| `--copy` | Also copy files into `train/`, `val/`, `test/` |
| `--patient-regex REGEX` | All files of one patient stay in the same subset (first capture group is the patient) |
| `--masks DIR` | With `--copy`, copy masks into `<subset>/masks/` |

```bash
nii split scans/ splits/ --patient-regex "^(sub-\d+)" --masks masks/ --copy --ratios 0.4 0.4 0.2
```

![nii split: file names colored by patient, distributed over train, val and test](../images/ops/split_dataset.png)
*One color per patient: a patient never appears in two subsets.*

With very few patients a subset can end up empty; a warning says so.

## Geometry

Every geometry command updates the affine, so voxels keep their world position (resampling keeps the field of view).

### `nii reorient`

Reorder and flip the voxel axes. Lossless. Output `<PREFIX>_<ORIENTATION>.nii.gz`.

| Option | Meaning |
|--------|---------|
| `--orientation CODES` | Three letters, one of L/R, P/A, I/S (default `RAS`) |

```bash
nii reorient scans/ out/ --orientation RAS
```

![nii reorient: a PIL-oriented volume before and after reorientation to RAS](../images/ops/reorient.png)
*Same array slice before and after: only the RAS output is a true axial view.*

View names such as `axial` refer to array axes, so reorient to RAS before exporting slices.

### `nii rotate`

Rotate by `k` x 90 degrees in a voxel plane. Lossless. Output `_rot<k>`.

| Option | Meaning |
|--------|---------|
| `--k INT` | Number of quarter turns (default 1) |
| `--axes A B` | Rotation plane (default `0 1`) |

```bash
nii rotate scan.nii.gz out/ --k 1 --axes 0 1
```

![nii rotate: an axial slice before and after a 90 degree rotation](../images/ops/rotate_volume.png)
*The array turns, and the L, R, A, P letters turn with the anatomy.*

### `nii flip`

Mirror along a voxel axis. Lossless. Output `_flip<axis>`.

| Option | Meaning |
|--------|---------|
| `--axis {0,1,2}` | Default 0 |

```bash
nii flip scans/ out/ --axis 0
```

![nii flip: an axial slice before and after mirroring along axis 0](../images/ops/flip_volume.png)
*The stored array is mirrored and the orientation code changes from RAS to LAS.*

### `nii crop`

Crop one file to an explicit voxel box. Output `_cropped`.

| Option | Meaning |
|--------|---------|
| `--bbox X0 X1 Y0 Y1 Z0 Z1` | Required, half-open voxel bounds |

```bash
nii crop scan.nii.gz out/ --bbox 10 50 10 60 5 40
```

![nii crop: the selected box on the input and the cropped output](../images/ops/crop_volume.png)
*The orange box is exactly what remains.*

### `nii crop-content`

Crop to the smallest box around the foreground. Output `_content`.

| Option | Meaning |
|--------|---------|
| `--threshold FLOAT` | Foreground is above this value (default: non-zero) |
| `--margin INT` | Voxels kept around the box (default 0) |

```bash
nii crop-content scan.nii.gz out/ --threshold -500 --margin 2
```

![nii crop-content: empty borders trimmed from a CT slice](../images/ops/crop_to_content.png)
*For CT set a threshold such as -500, because air is not zero.*

### `nii crop-pad`

Center crop or pad to a fixed shape. Output `_cropped_padded`.

| Option | Meaning |
|--------|---------|
| `--size X Y Z` | Required target shape in voxels |

```bash
nii crop-pad scans/ out/ --size 96 96 64
```

![nii crop-pad: a skull-stripped brain cropped and padded to a fixed shape](../images/ops/crop_and_pad.png)
*Voxel size is unchanged; only the grid size changes.*

It crops to the voxels above 0 first and pads with 0, so it suits masked or skull-stripped volumes.

### `nii resample`

Change the voxel size (`--spacing`) or the voxel count (`--size`). The field of view is preserved.

| Option | Meaning |
|--------|---------|
| `--spacing F [F F]` | Target voxel size in mm, one or three values. Output `_resampled_spacing` |
| `--size X Y Z` | Target voxel count. Output `_resampled` |
| `--interpolation {bspline,linear,nearest}` | Default `bspline`. Use `nearest` for masks |

```bash
nii resample scans/ out/ --spacing 1
```

![nii resample --spacing: a zoomed lesion with the voxel grid before and after](../images/ops/resample_to_spacing.png)
*Each orange cell is one voxel: the new cells have the requested size.*

```bash
nii resample scan.nii.gz out/ --size 32 40 24
```

![nii resample --size: a CT slice before and after reducing the voxel count](../images/ops/resampling.png)
*Same field of view, fewer and larger voxels.*

### `nii resample-to`

Resample onto the grid of a reference volume. Output `_resampled_to_ref`.

| Option | Meaning |
|--------|---------|
| `--reference FILE` | Required; only its grid is used |
| `--interpolation {bspline,linear,nearest}` | Default `linear`. Use `nearest` for masks |
| `--fill FLOAT` | Value outside the input (default: the input minimum) |

```bash
nii resample-to scans/ out/ --reference fixed.nii.gz
```

![nii resample-to: moving image, reference grid and the result on that grid](../images/ops/resample_to_reference.png)
*The output has the shape and spacing of the reference and covers only its field of view.*

### `nii apply-transform`

Apply a saved `.tfm` transform to one file. Output `_transformed`.

| Option | Meaning |
|--------|---------|
| `--transform FILE` | Required |
| `--reference FILE` | Required output grid |
| `--interpolation {bspline,linear,nearest}` | Default `linear`. Use `nearest` for masks |
| `--fill FLOAT` | Value outside the input (default: the input minimum) |

```bash
nii apply-transform cta.nii.gz out/ --transform reg/cta_transformation.tfm --reference t.nii.gz
```

![nii apply-transform: input, transformed output and the displacement between them](../images/ops/apply_transform.png)
*The green outline is the input position.*

## Intensities and masks

### `nii window`

Apply a CT window. Output is float32, `_windowed_<preset>` or `_windowed`.

| Option | Meaning |
|--------|---------|
| `--preset NAME` | `brain`, `subdural`, `stroke`, `bone`, `soft_tissue`, `lung`, `liver`, `mediastinum` |
| `--center FLOAT --width FLOAT` | Custom window instead of a preset |
| `--no-normalize` | Keep clipped HU instead of scaling to 0-1 |

```bash
nii window scans/ out/ --preset brain
nii window scan.nii.gz out/ --center 40 --width 80 --no-normalize
```

![nii window: the full HU range next to the brain and bone windows](../images/ops/windowing.png)
*The brain window makes soft-tissue contrast visible.*

### `nii normalize`

Normalize intensities. Output is float32, `_normalized`.

| Option | Meaning |
|--------|---------|
| `--method {zscore,minmax,percentile,histogram}` | Default `zscore` |
| `--percentiles LO HI` | For `percentile` (default `1 99`) |
| `--reference FILE` | For `histogram` |

```bash
nii normalize scans/ out/ --method zscore
```

![nii normalize: voxel histograms before and after z-score and percentile scaling](../images/ops/intensity_normalization.png)
*The histogram shape stays; the values on the x axis change.*

### `nii rescale`

Linear rescale to a range. Output is float32, `_rescaled`.

| Option | Meaning |
|--------|---------|
| `--out-min, --out-max` | Output range (default 0 to 1) |
| `--in-min, --in-max` | Input range (default: data min and max) |

```bash
nii rescale scan.nii.gz out/ --out-min 0 --out-max 255
```

![nii rescale: the same CT slice before and after mapping a window to 0-255](../images/ops/rescale_intensity.png)
*Both panels use the same grey scale, so the output looks brighter and has more contrast.*

### `nii brain-mask`

Threshold-based brain mask. Output `<PREFIX>_mask.nii.gz`.

| Option | Meaning |
|--------|---------|
| `--threshold LO HI` | Intensity range (default: from Otsu) |
| `--closing-radius INT` | Morphological closing (default 3) |

```bash
nii brain-mask scans/ masks/ --threshold 0 100
```

![nii brain-mask: input, thresholded voxels and the final filled mask](../images/ops/generate_brain_mask.png)
*Holes are filled and only the largest component is kept.*

### `nii apply-mask`

Keep voxels where the mask is above 0. Output `_masked`.

| Option | Meaning |
|--------|---------|
| `--mask PATH` | Required. File, or folder of masks (same name or `<PREFIX>_mask.nii.gz`, also in `<PREFIX>/`) |
| `--outside FLOAT` | Value outside the mask (default 0; -1000 is air in CT) |

```bash
nii apply-mask scans/ out/ --mask masks/ --outside -1000
```

![nii apply-mask: input, mask and the masked result](../images/ops/apply_mask.png)
*Skull and outside objects take the `--outside` value.*

### `nii remap-labels`

Change label values in a segmentation. Output `_remapped`.

| Option | Meaning |
|--------|---------|
| `--map OLD=NEW ...` | Replacements, applied at once |
| `--binarize` | Then set every non-zero label to 1 |

```bash
nii remap-labels seg.nii.gz out/ --map 2=1
nii remap-labels seg.nii.gz out/ --binarize
```

![nii remap-labels: two labels merged into one, and binarization](../images/ops/remap_labels.png)
*Colors are label values: blue (2) becomes orange (1).*

### `nii bbox`

Draw the bounding box of each connected lesion. Output `_bounding_boxes`, box voxels = 255.

| Option | Meaning |
|--------|---------|
| `--label INT` | Mask value to box (default 1) |
| `--min-volume FLOAT` | Smallest region in mm3 (default 1000) |

```bash
nii bbox seg.nii.gz out/ --label 1
```

![nii bbox: separate lesions in a mask and the boxes drawn around them](../images/ops/extract_bounding_boxes.png)
*The small component under the volume limit gets no box.*

## 2D exports

### `nii slices`

Write every slice as a TIFF file.

| Option | Meaning |
|--------|---------|
| `--view {axial,coronal,sagittal}` | Slicing direction (default `axial`) |
| `--size H W` | Pad every slice to this size |

```bash
nii slices scans/ out/ --view axial
```

![nii slices: one volume exported as axial, coronal and sagittal slices](../images/ops/extract_slices.png)
*The same volume gives a different stack for each `--view`.*

Slices are saved as stored in the array, so they can look rotated compared with a medical viewer.

### `nii annotations`

Turn box masks into 2D annotation CSV files.

| Option | Meaning |
|--------|---------|
| `--view {axial,coronal,sagittal}` | Slicing direction (default `axial`) |
| `--format {center,box,radius}` | Default `center` |
| `--per {slice,volume}` | One CSV per slice or per volume (default `slice`) |
| `--size H W` | Pad every slice to this size |
| `--no-split-components` | One annotation per label value instead of one per separate object |

```bash
nii annotations boxes/ out/ --format box
```

![nii annotations: a mask slice, the annotations drawn on the image and the CSV rows](../images/ops/extract_annotations.png)
*Each CSV row is one object; `x` is the image column and `y` the row.*

### `nii mip`

Sliding-window maximum intensity projection. Output `_mip_<view>`.

| Option | Meaning |
|--------|---------|
| `--window INT` | Slices per projection (default 10) |
| `--view {axial,coronal,sagittal}` | Slicing direction (default `axial`) |

```bash
nii mip scan.nii.gz out/ --window 10
```

![nii mip: one slice compared with projections of 3 and 21 slices](../images/ops/mip.png)
*A larger window joins vessel fragments into a tree.*

### `nii overlay`

PNG slices with the mask colored on top.

| Option | Meaning |
|--------|---------|
| `--mask PATH` | Required. File, or folder of masks (same name or `<PREFIX>_mask.nii.gz`, also in `<PREFIX>/`) |
| `--view {axial,coronal,sagittal}` | Slicing direction (default `axial`) |
| `--alpha FLOAT` | Mask opacity (default 0.4) |

```bash
nii overlay scan.nii.gz out/ --mask mask.nii.gz
nii overlay pred/ out_overlays/ --mask truth/
```

![nii overlay: a slice, its mask and the overlaid PNG](../images/ops/overlay_mask_on_volume.png)
*One PNG per slice; check that the color sits on the structure.*

In a folder run each case gets its own sub-folder.

### `nii preview`

One PNG with a grid of slices, for a quick look. Single file.

| Option | Meaning |
|--------|---------|
| `--view {axial,coronal,sagittal}` | Slicing direction (default `axial`) |
| `--num-slices INT` | Default 16 |
| `--cols INT` | Default 4 |

```bash
nii preview scan.nii.gz out/
```

![nii preview: a volume and the 4 by 4 montage PNG](../images/ops/create_slice_montage.png)
*Slices run from the first to the last index, left to right, top to bottom.*

## Brain CTA

### `nii skull-strip`

Remove the skull with FSL BET. Needs `bet` and `fslmaths` on `PATH`. Writes `<PREFIX>_skulled_clipped.nii.gz` and the brain mask `<PREFIX>_mask.nii.gz` (on a folder, in one `<PREFIX>/` subfolder per scan).

| Option | Meaning |
|--------|---------|
| `--f FLOAT` | BET fractional intensity (default 0.1) |
| `--clip LO HI` | Intensity range (default `0 200`) |

```bash
nii skull-strip scan.nii.gz out/

# a folder, then register it with those masks
nii skull-strip scans/ skull/
nii register scans/ reg/ --mask skull/
```

![nii skull-strip: input, BET brain mask and the stripped result](../images/ops/skull_CTA.png)
*Check that the mask edge stays inside the skull.*

### `nii register`

Rigidly register CTA to a template. Writes `<PREFIX>_registered.nii.gz` and `<PREFIX>_transformation.tfm`.

| Option | Meaning |
|--------|---------|
| `--mask PATH` | Required. Brain mask file, or folder of `<PREFIX>_mask.nii.gz` (also in `<PREFIX>/`, as `skull-strip` writes them) |
| `--template FILE` | Default: the [bundled MNI152 brain](../installation.md#bundled-mni152-template) |
| `--template-mask FILE` | Default: its mask. Give both template options or neither (one alone exits `2`) |
| `--iterations INT` | Optimizer iterations (default 2000) |
| `--fill FLOAT` | Value outside the input (default: the input minimum) |

```bash
nii register cta.nii.gz reg/ --mask case_mask.nii.gz          # bundled MNI152
nii register cta.nii.gz reg/ --mask case_mask.nii.gz --template t.nii.gz --template-mask tm.nii.gz
```

![nii register: template, moving image, registered image and a checkerboard of the two](../images/ops/register_CTA.png)
*In the checkerboard, edges should continue across tiles.*

### `nii register-mask`

Move a `*_mask.nii.gz` with a saved transform. Output `<PREFIX>_registered_mask.nii.gz`.

| Option | Meaning |
|--------|---------|
| `--transform FILE` | Required |
| `--reference FILE` | Required, the registered image |

```bash
nii register-mask case_mask.nii.gz reg/ --transform reg/cta_transformation.tfm --reference reg/cta_registered.nii.gz
```

![nii register-mask: a mask before and after applying the registration transform](../images/ops/register_mask.png)
*Without the transform the mask does not fit the registered image.*

### `nii register-annotation`

Move a `*_bbox.nii.gz` with a saved transform and rebuild one box per lesion. Output `<PREFIX>_registered_bbox.nii.gz`.

| Option | Meaning |
|--------|---------|
| `--transform FILE` | Required |
| `--reference FILE` | Required, the registered image |

```bash
nii register-annotation case_bbox.nii.gz reg/ --transform reg/cta_transformation.tfm --reference reg/cta_registered.nii.gz
```

![nii register-annotation: lesion boxes before and after registration](../images/ops/register_annotation.png)
*Three lesions in, three boxes out, still axis-aligned.*

## Conversion

### `nii from-dicom`

Convert DICOM to NIfTI. The output is named after the folder.

| Option | Meaning |
|--------|---------|
| `--series-uid UID` | Choose a series when the folder holds several |
| `--list` | Print the series of this folder as JSON |
| `--all` | Convert every series below `PATH` |

```bash
nii from-dicom dicom/scan/ out/
nii from-dicom dicom/scan/ --list
nii from-dicom dicom/ out_all/ --all
```

![nii from-dicom: a folder of DICOM files becoming one volume](../images/ops/dicom_to_nifti.png)
*Many slice files become one 3D volume with real spacing.*

A folder with several series is an error until you pass `--series-uid` or `--all`. `--list` does not look into sub-folders.

### `nii to-dicom`

Write a DICOM series, one `.dcm` per slice, in `OUTPUT_DIR/<PREFIX>/`.

| Option | Meaning |
|--------|---------|
| `--series-description STR` | Default `nidataset` |

```bash
nii to-dicom scan.nii.gz out/
```

![nii to-dicom: a volume written as numbered DICOM files](../images/ops/nifti_to_dicom.png)
*DICOM viewers use their own display convention, so the slice can look mirrored compared with the array view.*

### `nii to-numpy` and `nii from-numpy`

Convert to `.npz` (or `.npy` with `--uncompressed`) and back. `from-numpy` needs `--reference` for the affine and header.

```bash
nii to-numpy scan.nii.gz out/
nii from-numpy out/scan.npz back/ --reference scan.nii.gz
```

![nii to-numpy and from-numpy: volume to array and back](../images/ops/nifti_to_numpy.png)
*The array has no geometry; the reference file gives it back.*

## Pipelines

### `nii run`

Run a YAML or JSON pipeline. Prints the manifest path. See [Pipelines](../pipeline/index.md).

| Option | Meaning |
|--------|---------|
| `--only STEP[,STEP]` | Run only these step names |

```bash
nii run pipeline.yaml
nii run pipeline.yaml --only register,register_mask
```

![nii run: four chained steps and the manifest](../images/ops/pipeline_steps.png)
*Each step reads the output of an earlier one.*

## Quality control

### `nii qc`

Check geometry, voxel data and image/mask/annotation coherence. All options: [nii qc](../qc/cli.md).

```bash
nii qc scans/ --strict
nii qc --pair ct.nii.gz mask.nii.gz
```

![nii qc results for a good, a flipped, a NaN and a truncated file](../images/ops/qc_check_volume.png)
*Errors are reported per file. With `--strict` the exit code is `1` if any check is an error.*
