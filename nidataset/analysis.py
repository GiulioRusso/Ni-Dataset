"""
Analysis routines for NIfTI datasets.

Provides volume comparison metrics, intensity statistics, and dataset splitting.
"""

import csv
import json
import logging
import os
import random
import re
from typing import Optional

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

from ._helpers import (
    ensure_dir,
    find_mask,
    list_nifti_files,
    validate_nifti_path,
    warn_if_affine_differs,
)

logger = logging.getLogger("nidataset")

_METRICS = ("correlation", "dice", "hausdorff", "hausdorff_mm", "jaccard", "mae", "mse", "psnr", "volume_diff")


# Volume comparison


def compare_volumes(
    nii_path_a: str,
    nii_path_b: str,
    metrics: Optional[list[str]] = None,
    mask_path: Optional[str] = None,
    debug: bool = False,
) -> dict[str, float]:
    """
    Compute voxel-wise similarity metrics between two NIfTI volumes.

    Useful for evaluating segmentation quality, registration accuracy, or
    comparing annotations. Both volumes must have the same shape.

    Supported metrics:
        - ``"dice"``      - Dice similarity coefficient (for binary volumes)
        - ``"jaccard"``   - Jaccard index / IoU (for binary volumes)
        - ``"hausdorff"`` - Hausdorff distance in voxels (for binary volumes)
        - ``"hausdorff_mm"`` - Hausdorff distance in mm, using the voxel spacing
          of the first volume's header
        - ``"mse"``       - Mean Squared Error
        - ``"mae"``       - Mean Absolute Error
        - ``"psnr"``      - Peak Signal-to-Noise Ratio
        - ``"volume_diff"`` - Absolute difference in non-zero voxel count
        - ``"correlation"`` - Pearson correlation coefficient

    :param nii_path_a:
        Path to the first NIfTI file.

    :param nii_path_b:
        Path to the second NIfTI file.

    :param metrics:
        List of metric names to compute. If ``None``, computes all available
        metrics.

    :param mask_path:
        Optional path to a mask NIfTI file. If provided, metrics are computed
        only within the masked region (non-zero voxels of the mask).

    :param debug:
        If ``True``, logs detailed information.

    :returns:
        Dictionary mapping metric names to their computed values.

    :raises FileNotFoundError:
        If any input file does not exist.

    :raises ValueError:
        If the volumes or the mask have different shapes, or unknown metrics are
        requested. Different affines only log a warning.

    Example
    -------
    >>> from nidataset.analysis import compare_volumes
    >>>
    >>> results = compare_volumes(
    ...     "segmentation_pred.nii.gz",
    ...     "segmentation_gt.nii.gz",
    ...     metrics=["dice", "hausdorff"],
    ... )
    >>> print(results)
    {'dice': 0.87, 'hausdorff': 4.2}
    """

    if metrics is None:
        metrics = list(_METRICS)
    else:
        unknown = set(metrics) - set(_METRICS)
        if unknown:
            raise ValueError(f"Unknown metrics: {unknown}. Available: {list(_METRICS)}")

    validate_nifti_path(nii_path_a)
    validate_nifti_path(nii_path_b)

    img_a, img_b = nib.load(nii_path_a), nib.load(nii_path_b)
    data_a = img_a.get_fdata()
    data_b = img_b.get_fdata()

    if data_a.shape != data_b.shape:
        raise ValueError(
            f"Shape mismatch: '{nii_path_a}' has shape {data_a.shape}, '{nii_path_b}' has shape {data_b.shape}."
        )

    warn_if_affine_differs(img_a.affine, img_b.affine, nii_path_a, nii_path_b)
    full_a, full_b = data_a > 0, data_b > 0

    if mask_path is not None:
        validate_nifti_path(mask_path)
        mask_img = nib.load(mask_path)
        mask = mask_img.get_fdata() > 0
        if mask.shape != data_a.shape:
            raise ValueError(
                f"Shape mismatch: mask '{mask_path}' has shape {mask.shape}, the volumes have shape {data_a.shape}."
            )
        warn_if_affine_differs(img_a.affine, mask_img.affine, nii_path_a, mask_path)
        data_a = data_a[mask]
        data_b = data_b[mask]

    results: dict[str, float] = {}

    # Binary metrics
    bin_a = (data_a > 0).astype(np.float64)
    bin_b = (data_b > 0).astype(np.float64)
    intersection = np.sum(bin_a * bin_b)
    sum_ab = np.sum(bin_a) + np.sum(bin_b)

    if "dice" in metrics:
        results["dice"] = (2.0 * intersection / sum_ab) if sum_ab > 0 else 1.0

    if "jaccard" in metrics:
        union = sum_ab - intersection
        results["jaccard"] = (intersection / union) if union > 0 else 1.0

    spacings = {"hausdorff": None, "hausdorff_mm": img_a.header.get_zooms()[: full_a.ndim]}
    for name, spacing in spacings.items():
        if name not in metrics:
            continue
        if mask_path is not None:
            logger.warning("Hausdorff distance is computed on the full volume, ignoring mask.")
        if not np.any(full_a) or not np.any(full_b):
            results[name] = float("inf")
        else:
            dist_a = distance_transform_edt(~full_a, sampling=spacing)
            dist_b = distance_transform_edt(~full_b, sampling=spacing)
            results[name] = float(max(np.max(dist_a[full_b]), np.max(dist_b[full_a])))

    # Intensity metrics
    flat_a = data_a.ravel().astype(np.float64)
    flat_b = data_b.ravel().astype(np.float64)

    if "mse" in metrics:
        results["mse"] = float(np.mean((flat_a - flat_b) ** 2))

    if "mae" in metrics:
        results["mae"] = float(np.mean(np.abs(flat_a - flat_b)))

    if "psnr" in metrics:
        mse = np.mean((flat_a - flat_b) ** 2)
        max_val = max(np.max(np.abs(flat_a)), np.max(np.abs(flat_b)))
        if mse == 0:
            results["psnr"] = float("inf")
        elif max_val == 0:
            results["psnr"] = 0.0
        else:
            results["psnr"] = float(10.0 * np.log10(max_val**2 / mse))

    if "volume_diff" in metrics:
        results["volume_diff"] = abs(int(np.count_nonzero(data_a)) - int(np.count_nonzero(data_b)))

    if "correlation" in metrics:
        if np.std(flat_a) == 0 or np.std(flat_b) == 0:
            results["correlation"] = 0.0
        else:
            results["correlation"] = float(np.corrcoef(flat_a, flat_b)[0, 1])

    if debug:
        for k, v in results.items():
            logger.info("  %s: %.6f", k, v)

    return results


def compare_volumes_dataset(
    nii_folder_a: str, nii_folder_b: str, output_path: str, metrics: Optional[list[str]] = None, debug: bool = False
) -> str:
    """
    Compute comparison metrics between matching NIfTI files in two folders.

    Files are matched by filename. Results are saved as
    ``volume_comparison.csv``.

    :param nii_folder_a: First folder of NIfTI files.
    :param nii_folder_b: Second folder of NIfTI files.
    :param output_path:  Directory for the output CSV.
    :param metrics:      List of metric names (see ``compare_volumes``).
    :param debug:        If ``True``, logs details.

    :returns: Path to the saved CSV file.

    Example
    -------
    >>> compare_volumes_dataset("pred/", "gt/", "output/", metrics=["dice", "mse"])
    """

    files_a = set(list_nifti_files(nii_folder_a))
    files_b = set(list_nifti_files(nii_folder_b))
    common = sorted(files_a & files_b)

    if not common:
        raise FileNotFoundError("No matching NIfTI filenames found between the two folders.")

    ensure_dir(output_path)

    if metrics is None:
        metrics = list(_METRICS)

    rows = []
    for fname in tqdm(common, desc="Comparing volumes", unit="file"):
        path_a = os.path.join(nii_folder_a, fname)
        path_b = os.path.join(nii_folder_b, fname)
        try:
            result = compare_volumes(path_a, path_b, metrics=metrics, debug=debug)
            rows.append([fname] + [result.get(m, "") for m in metrics])
        except Exception as e:
            logger.warning("Error comparing %s: %s", fname, e)

    csv_path = os.path.join(output_path, "volume_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["FILENAME"] + [m.upper() for m in metrics])
        writer.writerows(rows)

    logger.info("Comparison results saved in: '%s'", csv_path)
    return csv_path


# Intensity statistics


def compute_volume_statistics(nii_path: str, mask_path: Optional[str] = None, debug: bool = False) -> dict[str, float]:
    """
    Compute detailed intensity statistics for a single NIfTI volume.

    Statistics include: mean, std, min, max, median, percentiles (1, 5, 25,
    75, 95, 99), skewness, kurtosis, nonzero voxel count, and SNR within
    the optionally masked region.

    :param nii_path:  Path to the NIfTI file.
    :param mask_path: Optional mask; stats are computed within mask only.
    :param debug:     If ``True``, logs details.

    :returns: Dictionary of statistic names to values.

    :raises ValueError: If the mask is empty or its shape differs from the volume.

    Example
    -------
    >>> stats = compute_volume_statistics("scan.nii.gz")
    >>> print(stats["mean"], stats["std"])
    """

    validate_nifti_path(nii_path)
    data = nib.load(nii_path).get_fdata()

    if mask_path is not None:
        validate_nifti_path(mask_path)
        mask = nib.load(mask_path).get_fdata() > 0
        if mask.shape != data.shape:
            raise ValueError(f"Error: mask '{mask_path}' has shape {mask.shape}, the volume has shape {data.shape}.")
        if not mask.any():
            raise ValueError(f"Error: mask '{mask_path}' is empty.")
        values = data[mask].astype(np.float64)
    else:
        values = data.ravel().astype(np.float64)

    nonzero_values = values[values != 0]

    stats: dict[str, float] = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "median": float(np.median(values)),
        "percentile_1": float(np.percentile(values, 1)),
        "percentile_5": float(np.percentile(values, 5)),
        "percentile_25": float(np.percentile(values, 25)),
        "percentile_75": float(np.percentile(values, 75)),
        "percentile_95": float(np.percentile(values, 95)),
        "percentile_99": float(np.percentile(values, 99)),
        "nonzero_count": int(np.count_nonzero(values)),
        "total_voxels": int(values.size),
    }

    # Skewness
    if stats["std"] > 0:
        stats["skewness"] = float(np.mean(((values - stats["mean"]) / stats["std"]) ** 3))
        stats["kurtosis"] = float(np.mean(((values - stats["mean"]) / stats["std"]) ** 4) - 3.0)
    else:
        stats["skewness"] = 0.0
        stats["kurtosis"] = 0.0

    # SNR (mean / std of nonzero region)
    if len(nonzero_values) > 0 and np.std(nonzero_values) > 0:
        stats["snr"] = float(np.mean(nonzero_values) / np.std(nonzero_values))
    else:
        stats["snr"] = 0.0

    if debug:
        for k, v in stats.items():
            logger.info("  %s: %s", k, v)

    return stats


def compute_volume_statistics_dataset(
    nii_folder: str, output_path: str, mask_folder: Optional[str] = None, debug: bool = False
) -> str:
    """
    Compute intensity statistics for all NIfTI files in a folder and save
    as ``volume_statistics.csv``.

    :param nii_folder:  Folder containing NIfTI files.
    :param output_path: Directory for the output CSV.
    :param mask_folder: Optional folder with matching mask files, named like the
                        scan or ``<PREFIX>_mask.nii.gz``. Scans without a mask,
                        or with an empty or wrong-shaped one, are skipped with
                        a warning.
    :param debug:       If ``True``, logs details.

    :returns: Path to the saved CSV file.

    Example
    -------
    >>> compute_volume_statistics_dataset("scans/", "output/")
    """

    nii_files = list_nifti_files(nii_folder)
    ensure_dir(output_path)

    all_rows = []
    header = None

    for nii_file in tqdm(nii_files, desc="Computing statistics", unit="file"):
        nii_path = os.path.join(nii_folder, nii_file)
        mask_path = None
        if mask_folder is not None:
            mask_path = find_mask(mask_folder, nii_file)
            if mask_path is None:
                logger.warning("No mask found for %s in '%s', skipping.", nii_file, mask_folder)
                continue

        try:
            stats = compute_volume_statistics(nii_path, mask_path=mask_path, debug=debug)
            if header is None:
                header = sorted(stats.keys())
            all_rows.append([nii_file] + [stats[k] for k in header])
        except Exception as e:
            logger.warning("Error computing stats for %s: %s", nii_file, e)

    csv_path = os.path.join(output_path, "volume_statistics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["FILENAME"] + [h.upper() for h in (header or [])])
        writer.writerows(all_rows)

    logger.info("Volume statistics saved in: '%s'", csv_path)
    return csv_path


# Dataset splitting


def split_dataset(
    nii_folder: str,
    output_path: str,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    copy_files: bool = False,
    debug: bool = False,
    patient_regex: Optional[str] = None,
    mask_folder: Optional[str] = None,
) -> dict[str, list[str]]:
    """
    Split a NIfTI dataset folder into train / val / test subsets.

    Creates a JSON manifest (``split.json``) listing which files belong to
    each subset, and optionally copies (or symlinks) files into
    ``train/``, ``val/``, ``test/`` subdirectories.

    :param nii_folder:  Folder containing NIfTI files.
    :param output_path: Directory where split artifacts are saved.
    :param ratios:      ``(train, val, test)`` fractions summing to 1.0.
    :param seed:        Random seed for reproducibility.
    :param copy_files:  If ``True``, copies files into subset folders.
                        If ``False`` (default), only writes the manifest.
    :param debug:       If ``True``, logs split counts.
    :param patient_regex:
        Regular expression searched in each filename; its first capture group (or
        the whole match) is the patient id. All scans of a patient go to the same
        subset and ``ratios`` apply to patients.
    :param mask_folder:
        Used with ``copy_files=True``: the matching mask (same filename or
        ``<PREFIX>_mask.nii.gz``) is copied into ``<subset>/masks/``. A missing
        mask logs a warning.

    :returns:
        Dictionary with keys ``"train"``, ``"val"``, ``"test"`` mapping to
        lists of filenames.

    :raises ValueError: If there are not three ratios summing to approximately 1.0,
        or a filename does not match ``patient_regex``.

    Example
    -------
    >>> splits = split_dataset("dataset/scans/", "output/", ratios=(0.8, 0.1, 0.1))
    >>> print(len(splits["train"]), len(splits["val"]), len(splits["test"]))
    """

    if len(ratios) != 3:
        raise ValueError("Ratios must be a tuple of 3 values (train, val, test).")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0. Got {sum(ratios):.6f}.")

    nii_files = list_nifti_files(nii_folder)

    # patient id -> files; without a regex every file is its own patient
    groups: dict[str, list[str]] = {}
    unmatched = []
    for fname in nii_files:
        key = fname
        if patient_regex is not None:
            match = re.search(patient_regex, fname)
            key = match and match.group(1 if match.re.groups else 0)
        if key:
            groups.setdefault(key, []).append(fname)
        else:
            unmatched.append(fname)
    if unmatched:
        raise ValueError(f"Error: patient_regex '{patient_regex}' does not match: {', '.join(unmatched)}")

    ensure_dir(output_path)

    rng = random.Random(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])

    keys = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }
    splits: dict[str, list[str]] = {subset: [f for k in ids for f in groups[k]] for subset, ids in keys.items()}

    for subset, ratio in zip(splits, ratios):
        if ratio > 0 and not splits[subset]:
            logger.warning("Subset '%s' is empty despite ratio %s: the dataset is too small.", subset, ratio)

    # Save manifest
    manifest_path = os.path.join(output_path, "split.json")
    with open(manifest_path, "w") as f:
        json.dump(splits, f, indent=2)
    logger.info("Split manifest saved: '%s'", manifest_path)

    # Optionally copy files
    if copy_files:
        import shutil

        for subset, files in splits.items():
            subset_dir = os.path.join(output_path, subset)
            ensure_dir(subset_dir)
            for fname in files:
                src = os.path.join(nii_folder, fname)
                dst = os.path.join(subset_dir, fname)
                shutil.copy2(src, dst)
                if mask_folder is None:
                    continue
                mask = find_mask(mask_folder, fname)
                if mask is None:
                    logger.warning("No mask found for %s in '%s'.", fname, mask_folder)
                    continue
                ensure_dir(os.path.join(subset_dir, "masks"))
                shutil.copy2(mask, os.path.join(subset_dir, "masks", os.path.basename(mask)))
        logger.info("Files copied into train/val/test subdirectories.")

    if debug:
        for subset, files in splits.items():
            logger.info("  %s: %d files", subset, len(files))

    return splits
