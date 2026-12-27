"""
``nii`` — command-line entry point for quick NIfTI operations.

Thin wrapper over the Python API: inspect, reorient, resample, mask, convert,
analyse, preprocess and register volumes, and run config-driven pipelines
(``nii run pipeline.yaml``), straight from the shell. Where a dataset version
exists, PATH may be a single file or a folder. Commands print the output
path(s) they wrote, or JSON.

Exit codes: ``0`` success, ``1`` a folder run processed fewer files than it
found, ``2`` usage / runtime error. ``nii qc`` returns ``1`` only with ``--strict``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import functools
import os
import sys


def _run_on_path(path: str, output_path: str, single, dataset, **kwargs) -> list[str]:
    """Dispatch to the single-file or dataset function based on PATH."""
    if os.path.isdir(path):
        return dataset(path, output_path, **kwargs)
    return [single(path, output_path, **kwargs)]


def _each(folder: str, func) -> list:
    """Apply *func* to every NIfTI in *folder*; a bad file is reported and skipped."""
    from ._helpers import list_nifti_files

    results = []
    for name in list_nifti_files(folder):
        try:
            results.append(func(os.path.join(folder, name)))
        except Exception as exc:
            print(f"warning: {name}: {exc}", file=sys.stderr)
    return results


def _csv_rows(path: str) -> int:
    with open(path, newline="") as f:
        return sum(1 for _ in csv.reader(f)) - 1  # minus the header


def _count_series(root: str) -> int:
    """DICOM series below *root* (an unreadable folder counts as one)."""
    from .transforms import list_dicom_series

    count = 0
    for folder, _, _ in os.walk(root):
        try:
            count += len(list_dicom_series(folder))
        except Exception:
            count += 1
    return count


def _label_pair(text: str) -> tuple[str, str]:
    old, sep, new = text.partition("=")
    if not (sep and old and new):
        raise argparse.ArgumentTypeError(f"expected OLD=NEW, got '{text}'")
    return old, new


_EXAMPLES = """\
examples:
  quality control
    nii qc scans/ --strict
    nii qc --pair scan.nii.gz mask.nii.gz
  inspect and analyse
    nii info scans/
    nii stats scan.nii.gz --mask mask.nii.gz
    nii compare pred/ truth/ report/ --metrics dice hausdorff_mm
    nii split scans/ splits/ --patient-regex "^(sub-\\d+)" --masks masks/ --copy
  geometry
    nii reorient scans/ out/ --orientation RAS
    nii rotate scan.nii.gz out/ --k 1 --axes 0 1
    nii flip scans/ out/ --axis 0
    nii crop scan.nii.gz out/ --bbox 10 100 10 100 5 60
    nii crop-content scan.nii.gz out/ --margin 2
    nii crop-pad scans/ out/ --size 256 256 128
    nii resample scans/ out/ --spacing 1
    nii resample-to scans/ out/ --reference fixed.nii.gz
  intensities and masks
    nii window scans/ out/ --preset brain
    nii normalize scans/ out/ --method zscore
    nii rescale scan.nii.gz out/ --out-min 0 --out-max 255
    nii brain-mask scans/ masks/
    nii apply-mask scans/ out/ --mask masks/
    nii remap-labels seg.nii.gz out/ --map 2=1 3=1
    nii bbox seg.nii.gz out/ --label 1
  2D exports
    nii slices scans/ out/ --view axial
    nii annotations boxes/ out/ --format box
    nii mip scan.nii.gz out/ --window 10
    nii overlay scan.nii.gz out/ --mask mask.nii.gz
    nii preview scan.nii.gz out/
  brain CTA
    nii skull-strip scans/ out/
    nii register scans/ out/ --mask masks/ --template t.nii.gz --template-mask tm.nii.gz
    nii register-mask case_mask.nii.gz out/ --transform t.tfm --reference case_registered.nii.gz
  conversion
    nii from-dicom dicom/case_01/ out/ [--list | --series-uid UID | --all]
    nii to-dicom scan.nii.gz out/
    nii to-numpy scans/ out/
    nii from-numpy scan.npz out/ --reference scan.nii.gz
  pipelines
    nii run pipeline.yaml [--only register]
"""


def _build_parser() -> argparse.ArgumentParser:
    from .analysis import _METRICS
    from .qc.cli import add_arguments as add_qc_arguments

    p = argparse.ArgumentParser(
        prog="nii",
        description="Quick NIfTI operations on a file or a folder: geometry, intensities, masks, analysis, pipelines.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EXAMPLES,
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_io(sp, path_help="NIfTI file or folder."):
        sp.add_argument("path", help=path_help)
        sp.add_argument("output_path", help="Output directory.")

    def add_view(sp):
        sp.add_argument(
            "--view", default="axial", choices=("axial", "coronal", "sagittal"), help="Anatomical view (default axial)."
        )

    def add_interpolation(sp, default):
        sp.add_argument(
            "--interpolation",
            default=default,
            choices=("bspline", "linear", "nearest"),
            help=f"Interpolation (default {default}); use nearest for masks.",
        )

    def add_size(sp, names, help_text, required=False):
        sp.add_argument("--size", type=int, nargs=len(names), required=required, metavar=names, help=help_text)

    def add_fill(sp):
        sp.add_argument("--fill", type=float, default=None, help="Value outside the image (default: its minimum).")

    sp = sub.add_parser("rotate", help="Rotate by k*90 degrees in a voxel plane.")
    add_io(sp)
    sp.add_argument("--k", type=int, default=1, help="Number of 90-degree rotations (default 1).")
    sp.add_argument(
        "--axes", type=int, nargs=2, default=[0, 1], metavar=("A", "B"), help="Rotation-plane axes (default 0 1)."
    )

    sp = sub.add_parser("flip", help="Mirror along a voxel axis.")
    add_io(sp)
    sp.add_argument("--axis", type=int, default=0, help="Voxel axis to flip (default 0).")

    sp = sub.add_parser("crop", help="Crop to an explicit voxel box (single file).")
    add_io(sp, path_help="NIfTI file.")
    sp.add_argument(
        "--bbox",
        type=int,
        nargs=6,
        required=True,
        metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"),
        help="Half-open voxel bounds x0 x1 y0 y1 z0 z1.",
    )

    sp = sub.add_parser("crop-content", help="Crop to the minimal foreground box.")
    add_io(sp)
    sp.add_argument("--threshold", type=float, default=None, help="Foreground cutoff (default: keep non-zero).")
    sp.add_argument("--margin", type=int, default=0, help="Voxels of padding to keep (default 0).")

    sp = sub.add_parser("rescale", help="Linearly rescale intensities to a range.")
    add_io(sp)
    sp.add_argument("--out-min", type=float, default=0.0, help="Output min (default 0).")
    sp.add_argument("--out-max", type=float, default=1.0, help="Output max (default 1).")
    sp.add_argument("--in-min", type=float, default=None, help="Input min (default: data min).")
    sp.add_argument("--in-max", type=float, default=None, help="Input max (default: data max).")

    sp = sub.add_parser("to-dicom", help="Convert NIfTI to a DICOM series.")
    add_io(sp)
    sp.add_argument("--series-description", default="nidataset", help="DICOM SeriesDescription.")

    sp = sub.add_parser("from-dicom", help="Convert a DICOM series folder to NIfTI.")
    sp.add_argument("path", help="Directory of DICOM slices (with --all, a tree of them).")
    sp.add_argument("output_path", nargs="?", help="Output directory (not needed with --list).")
    group = sp.add_mutually_exclusive_group()
    group.add_argument("--series-uid", help="Series to convert when the folder holds several.")
    group.add_argument("--all", action="store_true", help="Convert every series found below PATH.")
    group.add_argument("--list", action="store_true", help="Print the series in PATH as JSON.")

    sp = sub.add_parser("preview", help="Render a slice-montage PNG of a volume.")
    add_io(sp, path_help="NIfTI file.")
    add_view(sp)
    sp.add_argument("--num-slices", type=int, default=16, help="Slices in the montage (default 16).")
    sp.add_argument("--cols", type=int, default=4, help="Grid columns (default 4).")

    sp = sub.add_parser("info", help="Print shape, spacing, orientation and range as JSON.")
    sp.add_argument("path", help="NIfTI file or folder.")

    sp = sub.add_parser("reorient", help="Reorder voxel axes to an orientation such as RAS.")
    add_io(sp)
    sp.add_argument("--orientation", default="RAS", help="Three-letter axis codes (default RAS).")

    sp = sub.add_parser("window", help="Apply a CT window.")
    add_io(sp)
    sp.add_argument("--preset", help="Named window, e.g. brain, stroke, bone.")
    sp.add_argument("--center", type=float, help="Window center (with --width).")
    sp.add_argument("--width", type=float, help="Window width (with --center).")
    sp.add_argument("--no-normalize", action="store_true", help="Keep HU values instead of scaling to 0-1.")

    sp = sub.add_parser("normalize", help="Normalize intensities.")
    add_io(sp)
    sp.add_argument(
        "--method",
        default="zscore",
        choices=("zscore", "minmax", "percentile", "histogram"),
        help="Method (default zscore).",
    )
    sp.add_argument(
        "--percentiles",
        type=float,
        nargs=2,
        default=[1.0, 99.0],
        metavar=("LO", "HI"),
        help="Clip range for percentile (default 1 99).",
    )
    sp.add_argument("--reference", help="Reference volume for histogram matching.")

    sp = sub.add_parser("resample", help="Resample to a voxel spacing or a voxel count.")
    add_io(sp)
    group = sp.add_mutually_exclusive_group(required=True)
    group.add_argument("--spacing", type=float, nargs="+", metavar="F", help="mm: one value or three.")
    group.add_argument("--size", type=int, nargs=3, metavar=("X", "Y", "Z"), help="Output shape in voxels.")
    add_interpolation(sp, "bspline")

    sp = sub.add_parser("resample-to", help="Resample onto the grid of a reference volume.")
    add_io(sp)
    sp.add_argument("--reference", required=True, help="Reference NIfTI file.")
    add_interpolation(sp, "linear")
    add_fill(sp)

    sp = sub.add_parser("apply-transform", help="Apply a saved .tfm transform.")
    add_io(sp, path_help="NIfTI file.")
    sp.add_argument("--transform", required=True, help="Transform file (.tfm).")
    sp.add_argument("--reference", required=True, help="Reference NIfTI file (output grid).")
    add_interpolation(sp, "linear")
    add_fill(sp)

    sp = sub.add_parser("crop-pad", help="Center crop/pad to a fixed shape.")
    add_io(sp)
    add_size(sp, ("X", "Y", "Z"), "Target shape in voxels.", required=True)

    sp = sub.add_parser("apply-mask", help="Blank voxels outside a mask.")
    add_io(sp)
    sp.add_argument("--mask", required=True, help="Mask file (file PATH) or folder (folder PATH).")
    sp.add_argument("--outside", type=float, default=0.0, help="Value outside the mask (default 0).")

    sp = sub.add_parser("remap-labels", help="Relabel or binarize a label volume.")
    add_io(sp)
    sp.add_argument("--map", type=_label_pair, nargs="+", metavar="OLD=NEW", help="Labels to replace.")
    sp.add_argument("--binarize", action="store_true", help="Then set every non-zero label to 1.")

    sp = sub.add_parser("brain-mask", help="Threshold-based brain mask.")
    add_io(sp)
    sp.add_argument("--threshold", type=float, nargs=2, metavar=("LO", "HI"), help="Intensity range.")
    sp.add_argument("--closing-radius", type=int, default=3, help="Morphological closing radius (default 3).")

    sp = sub.add_parser("bbox", help="Bounding boxes of the lesions in a mask.")
    add_io(sp, path_help="Mask file or folder.")
    sp.add_argument("--label", type=int, default=1, help="Mask value (default 1).")
    sp.add_argument("--min-volume", type=float, default=1000.0, help="Smallest region in mm3 (default 1000).")

    sp = sub.add_parser("stats", help="Intensity statistics (JSON for a file, CSV for a folder).")
    sp.add_argument("path", help="NIfTI file or folder.")
    sp.add_argument("output_path", nargs="?", help="Output directory (folder PATH only).")
    sp.add_argument("--mask", help="Mask file (file PATH) or folder (folder PATH).")

    sp = sub.add_parser("compare", help="Compare two volumes or two folders.")
    sp.add_argument("path_a", metavar="A", help="NIfTI file or folder.")
    sp.add_argument("path_b", metavar="B", help="NIfTI file or folder.")
    sp.add_argument("output_path", nargs="?", metavar="OUT", help="Output directory (folders only).")
    sp.add_argument("--metrics", nargs="+", choices=_METRICS, help="Metrics (default all).")
    sp.add_argument("--mask", help="Restrict to a mask (two files only).")

    sp = sub.add_parser("split", help="Split a folder into train/val/test.")
    sp.add_argument("path", help="NIfTI folder.")
    sp.add_argument("output_path", help="Output directory.")
    sp.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15], metavar=("A", "B", "C"))
    sp.add_argument("--seed", type=int, default=42, help="Shuffle seed (default 42).")
    sp.add_argument("--copy", action="store_true", help="Also copy files into train/val/test.")
    sp.add_argument("--patient-regex", help="Regex on filenames; files of one patient stay together.")
    sp.add_argument("--masks", help="Mask folder, copied alongside with --copy.")

    sp = sub.add_parser("slices", help="Export 2D slices.")
    add_io(sp)
    add_view(sp)
    add_size(sp, ("H", "W"), "Pad to this slice size.")

    sp = sub.add_parser("annotations", help="Export 2D annotations from box masks.")
    add_io(sp, path_help="Annotation file or folder.")
    add_view(sp)
    sp.add_argument("--format", default="center", choices=("center", "box", "radius"), help="Default center.")
    sp.add_argument("--per", default="slice", choices=("slice", "volume"), help="One CSV per slice or per volume.")
    add_size(sp, ("H", "W"), "Adjust coordinates to this padded slice size.")
    sp.add_argument("--no-split-components", action="store_true", help="One annotation per label, not per blob.")

    sp = sub.add_parser("mip", help="Sliding maximum intensity projection.")
    add_io(sp)
    add_view(sp)
    sp.add_argument("--window", type=int, default=10, help="Slices on each side of the current one (default 10).")

    sp = sub.add_parser("overlay", help="PNG slices with a mask overlaid.")
    add_io(sp)
    sp.add_argument("--mask", required=True, help="Mask file (file PATH) or folder (folder PATH).")
    add_view(sp)
    sp.add_argument("--alpha", type=float, default=0.4, help="Mask opacity (default 0.4).")

    sp = sub.add_parser("skull-strip", help="Skull-strip CTA with FSL BET.")
    add_io(sp)
    sp.add_argument("--f", type=float, default=0.1, help="BET fractional intensity (default 0.1).")
    sp.add_argument("--clip", type=float, nargs=2, default=[0.0, 200.0], metavar=("LO", "HI"), help="Default 0 200.")

    sp = sub.add_parser("register", help="Rigidly register CTA to a template.")
    add_io(sp)
    sp.add_argument("--mask", required=True, help="Brain mask file, or folder of <PREFIX>_mask.nii.gz.")
    sp.add_argument("--template", required=True, help="Template NIfTI.")
    sp.add_argument("--template-mask", required=True, help="Template mask NIfTI.")
    sp.add_argument("--iterations", type=int, default=2000, help="Optimizer iterations (default 2000).")
    add_fill(sp)

    for name, suffix in (("register-mask", "_mask"), ("register-annotation", "_bbox")):
        sp = sub.add_parser(name, help=f"Apply a registration transform to a *{suffix}.nii.gz file.")
        add_io(sp, path_help=f"<PREFIX>{suffix}.nii.gz file.")
        sp.add_argument("--transform", required=True, help="Transform file (.tfm).")
        sp.add_argument("--reference", required=True, help="Registered image (output grid).")

    sp = sub.add_parser("to-numpy", help="Convert NIfTI to .npz/.npy.")
    add_io(sp)
    sp.add_argument("--uncompressed", action="store_true", help="Write .npy instead of .npz.")

    sp = sub.add_parser("from-numpy", help="Convert .npz/.npy back to NIfTI.")
    add_io(sp, path_help=".npy or .npz file.")
    sp.add_argument("--reference", required=True, help="NIfTI providing affine and header.")

    sp = sub.add_parser("qc", help="Quality control of a file, folder, pair or CSV manifest.")
    add_qc_arguments(sp)
    sp.set_defaults(qc_parser=sp)

    sp = sub.add_parser("run", help="Run a YAML/JSON pipeline config (see nidataset.pipeline).")
    sp.add_argument("config", help="Pipeline file (.yaml/.yml needs PyYAML; .json works as is).")
    sp.add_argument(
        "--only",
        metavar="STEP[,STEP]",
        help="Run only these step names (comma-separated), e.g. --only register,register_mask.",
    )

    return p


def main(argv: list[str] | None = None) -> int:
    """Run the ``nii`` CLI. Returns the process exit code."""
    # Imported here so `nii --help` stays fast and import errors surface per-command.
    import subprocess
    import zipfile
    import zlib

    import nibabel as nib

    import nidataset as nid

    from ._helpers import list_nifti_files, strip_nifti_ext
    from .qc.report import to_json

    args = _build_parser().parse_args(argv)
    if args.command == "qc":
        from .qc.cli import run as run_qc

        return run_qc(args, args.qc_parser)
    found = None  # files a folder run had to process; fewer outputs means exit 1
    done = None  # files processed, when it is not simply len(outs)

    def run(single, dataset, **kwargs):
        nonlocal found
        if os.path.isdir(args.path):
            found = len(list_nifti_files(args.path))
        with contextlib.redirect_stdout(sys.stderr):  # keep library progress lines out of the printed outputs
            return _run_on_path(args.path, args.output_path, single, dataset, **kwargs)

    def loop(func):
        nonlocal found
        if not os.path.isdir(args.path):
            return [func(args.path)]
        found = len(list_nifti_files(args.path))
        return _each(args.path, func)

    try:
        if args.command == "info":
            infos = loop(nid.volume_info)
            if found is not None and len(infos) < found:
                done = len(infos)
            else:
                found = None
            outs = [to_json(infos if os.path.isdir(args.path) else infos[0])]
        elif args.command == "rotate":
            outs = run(nid.rotate_volume, nid.rotate_volume_dataset, k=args.k, axes=tuple(args.axes))
        elif args.command == "flip":
            outs = run(nid.flip_volume, nid.flip_volume_dataset, axis=args.axis)
        elif args.command == "crop":
            if os.path.isdir(args.path):
                raise ValueError("crop takes a single NIfTI file, not a folder.")
            outs = [nid.crop_volume(args.path, args.output_path, bbox=tuple(args.bbox))]
        elif args.command == "crop-content":
            outs = run(nid.crop_to_content, nid.crop_to_content_dataset, threshold=args.threshold, margin=args.margin)
        elif args.command == "rescale":
            outs = run(
                nid.rescale_intensity,
                nid.rescale_intensity_dataset,
                out_min=args.out_min,
                out_max=args.out_max,
                in_min=args.in_min,
                in_max=args.in_max,
            )
        elif args.command == "reorient":
            outs = run(nid.reorient, nid.reorient_dataset, orientation=args.orientation)
        elif args.command == "window":
            outs = run(
                nid.windowing,
                nid.windowing_dataset,
                window_center=args.center,
                window_width=args.width,
                preset=args.preset,
                normalize=not args.no_normalize,
            )
        elif args.command == "normalize":
            outs = run(
                nid.intensity_normalization,
                nid.intensity_normalization_dataset,
                method=args.method,
                percentile_range=tuple(args.percentiles),
                reference_path=args.reference,
            )
        elif args.command == "resample" and args.size:
            kwargs = {"desired_volume": tuple(args.size), "interpolation": args.interpolation}
            outs = run(nid.resampling, functools.partial(nid.resampling_dataset, saving_mode="folder"), **kwargs)
        elif args.command == "resample":
            if len(args.spacing) not in (1, 3):
                raise ValueError("--spacing takes one value or three.")
            spacing = args.spacing[0] if len(args.spacing) == 1 else tuple(args.spacing)
            outs = run(
                nid.resample_to_spacing,
                nid.resample_to_spacing_dataset,
                spacing=spacing,
                interpolation=args.interpolation,
            )
        elif args.command == "resample-to":
            kwargs = {"interpolation": args.interpolation, "fill_value": args.fill}
            outs = run(
                lambda path, out: nid.resample_to_reference(path, args.reference, out, **kwargs),
                lambda path, out: nid.resample_to_reference_dataset(path, args.reference, out, **kwargs),
            )
        elif args.command == "apply-transform":
            outs = [
                nid.apply_transform(
                    args.path,
                    args.transform,
                    args.reference,
                    args.output_path,
                    interpolation=args.interpolation,
                    fill_value=args.fill,
                )
            ]
        elif args.command == "crop-pad":
            outs = run(nid.crop_and_pad, nid.crop_and_pad_dataset, target_shape=tuple(args.size))
        elif args.command == "apply-mask":
            outs = run(
                lambda path, out: nid.apply_mask(path, args.mask, out, outside_value=args.outside),
                lambda path, out: nid.apply_mask_dataset(path, args.mask, out, outside_value=args.outside),
            )
        elif args.command == "remap-labels":
            mapping = dict(args.map) if args.map else None
            outs = run(nid.remap_labels, nid.remap_labels_dataset, mapping=mapping, binarize=args.binarize)
        elif args.command == "brain-mask":
            outs = run(
                nid.generate_brain_mask,
                nid.generate_brain_mask_dataset,
                threshold=tuple(args.threshold) if args.threshold else None,
                closing_radius=args.closing_radius,
            )
        elif args.command == "bbox":
            outs = run(
                nid.extract_bounding_boxes,
                nid.extract_bounding_boxes_dataset,
                mask_value=args.label,
                volume_threshold=args.min_volume,
            )
        elif args.command == "stats":
            if os.path.isdir(args.path):
                if not args.output_path:
                    raise ValueError("stats on a folder needs an output directory.")
                outs = [nid.compute_volume_statistics_dataset(args.path, args.output_path, mask_folder=args.mask)]
                found, done = len(list_nifti_files(args.path)), _csv_rows(outs[0])
            else:
                if args.output_path:
                    raise ValueError("stats on a file prints JSON; drop the output directory.")
                outs = [to_json(nid.compute_volume_statistics(args.path, mask_path=args.mask))]
        elif args.command == "compare":
            if os.path.isdir(args.path_a) and os.path.isdir(args.path_b):
                if not args.output_path or args.mask:
                    raise ValueError("compare on folders needs an output directory and takes no --mask.")
                outs = [nid.compare_volumes_dataset(args.path_a, args.path_b, args.output_path, metrics=args.metrics)]
                found, done = len(list_nifti_files(args.path_a)), _csv_rows(outs[0])
            else:
                if args.output_path:
                    raise ValueError("compare on two files prints JSON; drop the output directory.")
                result = nid.compare_volumes(args.path_a, args.path_b, metrics=args.metrics, mask_path=args.mask)
                outs = [to_json(result)]
        elif args.command == "split":
            nid.split_dataset(
                args.path,
                args.output_path,
                ratios=tuple(args.ratios),
                seed=args.seed,
                copy_files=args.copy,
                patient_regex=args.patient_regex,
                mask_folder=args.masks,
            )
            outs = [os.path.join(args.output_path, "split.json")]
        elif args.command == "slices":
            size = tuple(args.size) if args.size else None
            run(nid.extract_slices, nid.extract_slices_dataset, view=args.view, target_size=size)
            found, outs = None, [args.output_path]
        elif args.command == "annotations":
            kwargs = {
                "view": args.view,
                "data_mode": args.format,
                "target_size": tuple(args.size) if args.size else None,
                "split_components": not args.no_split_components,
            }
            run(
                functools.partial(nid.extract_annotations, saving_mode=args.per),
                functools.partial(nid.extract_annotations_dataset, extraction_mode=args.per),
                **kwargs,
            )
            found, outs = None, [args.output_path]
        elif args.command == "mip":
            outs = run(nid.mip, nid.mip_dataset, window_size=args.window, view=args.view)
        elif args.command == "overlay":
            kwargs = {"view": args.view, "alpha": args.alpha}
            run(
                lambda path, out: nid.overlay_mask_on_volume(path, args.mask, out, **kwargs),
                lambda path, out: nid.overlay_mask_on_volume_dataset(path, args.mask, out, **kwargs),
            )
            outs = [args.output_path]
            if found is not None:
                cases = (os.path.join(args.output_path, strip_nifti_ext(f)) for f in list_nifti_files(args.path))
                done = sum(os.path.isdir(case) and bool(os.listdir(case)) for case in cases)
        elif args.command == "skull-strip":
            outs = run(nid.skull_CTA, nid.skull_CTA_dataset, f_value=args.f, clip_value=tuple(args.clip))
        elif args.command == "register":
            templates = (args.template, args.template_mask)
            kwargs = {"number_iterations": args.iterations, "fill_value": args.fill}
            outs = run(
                lambda path, out: nid.register_CTA(path, args.mask, *templates, out, **kwargs),
                lambda path, out: nid.register_CTA_dataset(path, args.mask, *templates, out, **kwargs),
            )
        elif args.command in ("register-mask", "register-annotation"):
            is_mask = args.command == "register-mask"
            func, suffix = (nid.register_mask, "_mask") if is_mask else (nid.register_annotation, "_bbox")
            prefix = strip_nifti_ext(os.path.basename(args.path))
            if prefix.endswith(suffix):
                prefix = prefix[: -len(suffix)]
            out_file = os.path.join(args.output_path, f"{prefix}_registered{suffix}.nii.gz")
            outs = [func(args.path, args.transform, args.reference, out_file)]
        elif args.command == "to-numpy":
            outs = loop(lambda path: nid.nifti_to_numpy(path, args.output_path, compressed=not args.uncompressed))
        elif args.command == "from-numpy":
            outs = [nid.numpy_to_nifti(args.path, args.output_path, reference_nifti=args.reference)]
        elif args.command == "to-dicom":
            outs = loop(
                lambda path: nid.nifti_to_dicom(path, args.output_path, series_description=args.series_description)
            )
        elif args.command == "from-dicom":
            if args.list:
                outs = [to_json(nid.list_dicom_series(args.path))]
            elif not args.output_path:
                raise ValueError("from-dicom needs an output directory (or --list).")
            elif args.all:
                outs = nid.dicom_to_nifti_dataset(args.path, args.output_path)
                found = _count_series(args.path)
            else:
                outs = [nid.dicom_to_nifti(args.path, args.output_path, series_uid=args.series_uid)]
        elif args.command == "preview":
            if os.path.isdir(args.path):
                raise ValueError("preview takes a single NIfTI file, not a folder.")
            outs = [
                nid.create_slice_montage(
                    args.path, args.output_path, view=args.view, num_slices=args.num_slices, cols=args.cols
                )
            ]
        elif args.command == "run":
            from .pipeline import run_pipeline
            from .pipeline.runner import MANIFEST_NAME

            manifest = run_pipeline(args.config, only=args.only.split(",") if args.only else None)
            outs = [os.path.join(manifest["output"], MANIFEST_NAME)]
        else:  # pragma: no cover - argparse enforces a valid command
            raise ValueError(f"unknown command '{args.command}'")
    except (
        OSError,
        EOFError,
        KeyError,
        ValueError,
        RuntimeError,
        ImportError,
        zlib.error,
        zipfile.BadZipFile,
        subprocess.CalledProcessError,
        nib.filebasedimages.ImageFileError,
        nib.spatialimages.HeaderDataError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for out in outs:
        print(out)
    done = len(outs) if done is None else done
    if found is not None and done < found:
        print(f"{found - done} of {found} files failed or were skipped", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
