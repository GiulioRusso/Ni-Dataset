"""
Visualization routines for NIfTI volumes.

Provides mask overlay generation and slice montage creation.
"""

import logging
import os
from typing import Optional

import nibabel as nib
import numpy as np
from PIL import Image
from tqdm import tqdm

from ._helpers import (
    ensure_dir,
    find_mask,
    run_folder,
    strip_nifti_ext,
    validate_nifti_path,
    validate_view,
    warn_if_affine_differs,
    warn_if_not_xyz,
)

logger = logging.getLogger("nidataset")


def _normalize_to_uint8(data: np.ndarray) -> np.ndarray:
    """Normalize data to [0, 255] uint8 range."""
    dmin, dmax = np.min(data), np.max(data)
    if dmax > dmin:
        return ((data - dmin) / (dmax - dmin) * 255).astype(np.uint8)
    return np.zeros_like(data, dtype=np.uint8)


def _get_colormap(name: str, n: int = 256) -> np.ndarray:
    """Return an Nx3 uint8 colormap array without requiring matplotlib at import time."""
    try:
        try:
            # matplotlib >= 3.6 registry (matplotlib.cm.get_cmap was removed in 3.9)
            from matplotlib import colormaps

            cmap = colormaps.get_cmap(name)
        except (ImportError, AttributeError):
            import matplotlib.cm as cm

            cmap = cm.get_cmap(name, n)
        colors = (cmap(np.linspace(0, 1, n))[:, :3] * 255).astype(np.uint8)
        return colors
    except ImportError:
        # Fallback: simple red colormap
        colors = np.zeros((n, 3), dtype=np.uint8)
        colors[:, 0] = np.linspace(0, 255, n).astype(np.uint8)
        return colors


def overlay_mask_on_volume(
    nii_path: str,
    mask_path: str,
    output_path: str,
    view: str = "axial",
    alpha: float = 0.4,
    colormap: str = "jet",
    output_format: str = "png",
    debug: bool = False,
) -> list[str]:
    """
    Create colored overlay images of a segmentation mask on a grayscale volume.

    For each slice along the chosen anatomical axis, saves an RGB image with
    the mask blended on top of the grayscale volume using the specified
    colormap and alpha.

    Saves:
        ``<PREFIX>_overlay_<VIEW>_<NNN>.<FORMAT>``

    :param nii_path:       Path to the grayscale NIfTI volume.
    :param mask_path:      Path to the segmentation mask NIfTI volume.
    :param output_path:    Directory for output images.
    :param view:           ``"axial"``, ``"coronal"``, or ``"sagittal"``.
    :param alpha:          Mask overlay opacity (0.0 = transparent, 1.0 = opaque).
    :param colormap:       Matplotlib colormap name (default: ``"jet"``).
    :param output_format:  Image format: ``"png"``, ``"tif"``, or ``"jpg"``.
    :param debug:          If ``True``, logs details.

    :returns: List of saved overlay image paths.

    ``nii_path`` may also be a folder; ``mask_path`` is then a folder too (same filename as the scan, or
    ``<PREFIX>_mask.nii.gz``, also in ``<PREFIX>/``;
    scans without a mask are skipped with a warning). Each case's images go in
    ``output_path/<PREFIX>/`` and the flat list of all written paths is returned. Files that fail are
    logged and skipped; if all fail, the first error is raised.

    Example
    -------
    >>> overlay_mask_on_volume("brain.nii.gz", "mask.nii.gz", "output/",
    ...                        view="axial", alpha=0.4, colormap="hot")
    """
    if os.path.isdir(nii_path):
        validate_view(view)
        ensure_dir(output_path)

        def one(path: str) -> Optional[list[str]]:
            name = os.path.basename(path)
            mask = find_mask(mask_path, name)
            if mask is None:
                logger.warning("No matching mask for '%s', skipping.", name)
                return None
            case_dir = os.path.join(output_path, strip_nifti_ext(name))
            return overlay_mask_on_volume(path, mask, case_dir, view, alpha, colormap, output_format, debug)

        return [p for paths in run_folder(nii_path, one, "Generating overlays") for p in paths]

    validate_nifti_path(nii_path)
    validate_nifti_path(mask_path)
    validate_view(view)
    ensure_dir(output_path)

    vol_img, mask_img = nib.load(nii_path), nib.load(mask_path)
    warn_if_not_xyz(vol_img.affine, nii_path)
    vol_data = vol_img.get_fdata()
    mask_data = mask_img.get_fdata()

    if vol_data.shape != mask_data.shape:
        raise ValueError(f"Shape mismatch: volume {vol_data.shape} vs mask {mask_data.shape}.")
    warn_if_affine_differs(vol_img.affine, mask_img.affine, nii_path, mask_path)

    view_mapping = {"axial": 2, "coronal": 1, "sagittal": 0}
    axis = view_mapping[view]

    prefix = strip_nifti_ext(os.path.basename(nii_path))
    cmap_colors = _get_colormap(colormap)

    saved_paths: list[str] = []
    num_slices = vol_data.shape[axis]

    for i in tqdm(range(num_slices), desc=f"Overlay {prefix} ({view})", unit="slice"):
        if axis == 2:
            vol_slice = vol_data[:, :, i]
            mask_slice = mask_data[:, :, i]
        elif axis == 1:
            vol_slice = vol_data[:, i, :]
            mask_slice = mask_data[:, i, :]
        else:
            vol_slice = vol_data[i, :, :]
            mask_slice = mask_data[i, :, :]

        # Normalize grayscale to uint8
        gray = _normalize_to_uint8(vol_slice)
        rgb = np.stack([gray, gray, gray], axis=-1)

        # Where mask is nonzero, blend color
        mask_binary = mask_slice > 0
        if np.any(mask_binary):
            mask_norm = _normalize_to_uint8(mask_slice)
            color_overlay = cmap_colors[mask_norm]

            rgb[mask_binary] = ((1 - alpha) * rgb[mask_binary] + alpha * color_overlay[mask_binary]).astype(np.uint8)

        fname = f"{prefix}_overlay_{view}_{str(i).zfill(3)}.{output_format}"
        fpath = os.path.join(output_path, fname)
        Image.fromarray(rgb).save(fpath)
        saved_paths.append(fpath)

    if debug:
        logger.info("Overlay images saved to: '%s' (%d slices)", output_path, num_slices)

    return saved_paths


def create_slice_montage(
    nii_path: str, output_path: str, view: str = "axial", num_slices: int = 16, cols: int = 4, debug: bool = False
) -> str:
    """
    Create a montage (grid) of evenly-spaced slices from a NIfTI volume.

    Saves:
        ``<PREFIX>_montage_<VIEW>.png``

    :param nii_path:    Path to the NIfTI file.
    :param output_path: Directory for the output image.
    :param view:        ``"axial"``, ``"coronal"``, or ``"sagittal"``.
    :param num_slices:  Number of slices to include in the montage.
    :param cols:        Number of columns in the grid.
    :param debug:       If ``True``, logs details.

    :returns: Path to the saved montage image.

    Example
    -------
    >>> create_slice_montage("brain.nii.gz", "output/", view="axial", num_slices=20)
    """

    validate_nifti_path(nii_path)
    validate_view(view)
    ensure_dir(output_path)

    img = nib.load(nii_path)
    warn_if_not_xyz(img.affine, nii_path)
    data = img.get_fdata()
    view_mapping = {"axial": 2, "coronal": 1, "sagittal": 0}
    axis = view_mapping[view]
    total = data.shape[axis]

    indices = np.linspace(0, total - 1, num_slices, dtype=int)
    rows = (num_slices + cols - 1) // cols

    slices = []
    for idx in indices:
        if axis == 2:
            s = data[:, :, idx]
        elif axis == 1:
            s = data[:, idx, :]
        else:
            s = data[idx, :, :]
        slices.append(_normalize_to_uint8(s))

    h, w = slices[0].shape
    montage = np.zeros((rows * h, cols * w), dtype=np.uint8)

    for i, s in enumerate(slices):
        r, c = divmod(i, cols)
        montage[r * h : (r + 1) * h, c * w : (c + 1) * w] = s

    prefix = strip_nifti_ext(os.path.basename(nii_path))
    out_file = os.path.join(output_path, f"{prefix}_montage_{view}.png")
    Image.fromarray(montage).save(out_file)

    if debug:
        logger.info("Montage saved at: '%s' (%d slices, %dx%d grid)", out_file, num_slices, rows, cols)

    return out_file
