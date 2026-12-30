import logging
import os
import shutil
import subprocess
import tempfile
from typing import Optional, Union

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from ._helpers import (
    ensure_dir,
    find_mask,
    folder_input,
    load_volume,
    run_folder,
    save_volume,
    strip_nifti_ext,
    validate_nifti_path,
    validate_saving_mode,
    validate_view,
    warn_if_not_xyz,
)

logger = logging.getLogger("nidataset")


# Skulling


def skull_CTA(
    nii_path: str,
    output_path: str,
    f_value: float = 0.1,
    clip_value: tuple = (0, 200),
    cleanup: bool = False,
    debug: bool = False,
    saving_mode: str = "case",
) -> Union[str, list[str]]:
    """
    Perform a CTA-specific skull-stripping pipeline on a single NIfTI file.

    The pipeline applies intensity thresholding, Gaussian smoothing, a second
    thresholding step, and finally FSL BET for skull-stripping. The resulting
    skull-stripped image is intensity-clipped to the specified range.
    Intermediate images can optionally be removed.

    .. note::
       - The input CTA volume must already be cropped or centered around the
         brain region. ``robust_fov`` is intentionally **not** applied to ensure
         that the input dimensions remain unchanged.
       - This function requires a local FSL installation and access to the
         command-line tools ``fslmaths`` and ``bet``.
       - The script using this function must be executed from a terminal
         (e.g., ``python3 main.py``) so that FSL's environment variables are
         correctly detected.

    :param nii_path:
        Path to the input ``.nii.gz`` file. Must contain a 3D volume of shape
        ``(X, Y, Z)``.

    :param output_path:
        Directory where all intermediate and final outputs will be stored.
        Will be created if it does not exist.

    :param f_value:
        Fractional intensity threshold passed to BET. Typical values range
        from ``0.1`` (more inclusive brain mask) to ``0.3`` (more conservative).

    :param clip_value:
        Tuple ``(min, max)`` defining the intensity range used to clip the
        skull-stripped volume (e.g., ``(0, 200)``).

    :param cleanup:
        If ``True``, removes intermediate files (thresholded and smoothed
        images). The final skull-stripped mask and clipped brain image
        are always preserved.

    :param debug:
        If ``True``, prints detailed information about each processing step.

    :raises FileNotFoundError:
        If ``nii_path`` does not exist.

    :raises ValueError:
        If the file is not a ``.nii.gz`` volume or if the data is not 3D.

    :raises RuntimeError:
        If any FSL command fails.

    Writes ``<PREFIX>_skulled_clipped.nii.gz`` and the brain mask ``<PREFIX>_mask.nii.gz``.

    ``nii_path`` may also be a folder: every NIfTI file in it is processed and the list of clipped
    image paths is returned. Files that fail are logged and skipped; if all fail, the first error is raised.

    :param saving_mode:
        Folder input only.

        - ``"case"`` (default): one subfolder per input file.
        - ``"folder"``: images in ``skulled/``, masks in ``masks/``. The ``_temp_<PREFIX>/`` working
          folders are kept unless ``cleanup=True``.

    Example
    -------
    >>> from nidataset.preprocessing import skull_CTA
    >>>
    >>> skull_CTA(
    ...     nii_path="patient001_CTA.nii.gz",
    ...     output_path="./processed/",
    ...     f_value=0.2,
    ...     clip_value=(0, 180),
    ...     cleanup=True,
    ...     debug=True
    ... )
    """
    if os.path.isdir(nii_path):
        validate_saving_mode(saving_mode, "folder")
        ensure_dir(output_path)
        if saving_mode == "folder":
            skulled_dir = os.path.join(output_path, "skulled")
            masks_dir = os.path.join(output_path, "masks")
            ensure_dir(skulled_dir)
            ensure_dir(masks_dir)

        def one(path: str) -> str:
            prefix = strip_nifti_ext(os.path.basename(path))
            if saving_mode == "case":
                case_dir = os.path.join(output_path, prefix)
                return skull_CTA(path, case_dir, f_value, clip_value, cleanup, debug)

            # "folder" mode: process in a temporary folder, then sort images and masks
            temp_dir = os.path.join(output_path, f"_temp_{prefix}")
            skull_CTA(path, temp_dir, f_value, clip_value, False, debug)
            clipped = os.path.join(skulled_dir, f"{prefix}_skulled_clipped.nii.gz")
            os.rename(os.path.join(temp_dir, f"{prefix}_skulled_clipped.nii.gz"), clipped)
            mask_name = f"{prefix}_mask.nii.gz"
            os.rename(os.path.join(temp_dir, mask_name), os.path.join(masks_dir, mask_name))
            if cleanup:
                shutil.rmtree(temp_dir)
            return clipped

        return run_folder(nii_path, one, "Skull-stripping NIfTI files")

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # validate input path
    validate_nifti_path(nii_path)

    # create output dir if it does not exists
    ensure_dir(output_path)

    # create a temporary directory without spaces for FSL processing
    temp_dir = tempfile.mkdtemp(prefix="fsl_", dir="/tmp")

    try:
        # build intermediate paths in temp directory (no spaces!)
        base_name = strip_nifti_ext(os.path.basename(nii_path))
        th_img = os.path.join(temp_dir, f"{base_name}_th.nii.gz")
        th_sm_img = os.path.join(temp_dir, f"{base_name}_th_sm.nii.gz")
        th_sm_th_img = os.path.join(temp_dir, f"{base_name}_th_sm_th.nii.gz")
        skulled_img = os.path.join(temp_dir, f"{base_name}_skulled.nii.gz")
        mask_img = os.path.join(temp_dir, f"{base_name}_skulled_mask.nii.gz")
        brain_img = os.path.join(temp_dir, f"{base_name}_brain.nii.gz")

        # final output paths (in original output_path)
        final_mask_img = os.path.join(output_path, f"{base_name}_mask.nii.gz")
        final_clipped_img = os.path.join(output_path, f"{base_name}_skulled_clipped.nii.gz")

        logger.debug("  - Using temporary directory: %s", temp_dir)

        # step 2: intensity clipping and smoothing
        subprocess.run(["fslmaths", nii_path, "-thr", "0", "-uthr", "100", th_img], check=True, capture_output=True)
        logger.debug("  - Threshold [0-100]")

        subprocess.run(["fslmaths", th_img, "-s", "1", th_sm_img], check=True, capture_output=True)
        logger.debug("  - Smoothing (sigma=1)")

        subprocess.run(
            ["fslmaths", th_sm_img, "-thr", "0", "-uthr", "100", th_sm_th_img], check=True, capture_output=True
        )
        logger.info("Step 2: Intensity thresholding and smoothing complete.")

        # step 3: BET skull stripping (creates skulled image + mask)
        logger.info("Step 3: Running BET with f=%s...", f_value)

        result = subprocess.run(
            ["bet", th_sm_th_img, skulled_img, "-R", "-f", str(f_value), "-g", "0", "-m"],
            check=True,
            capture_output=True,
            text=True,
        )

        if result.stdout:
            logger.debug("  BET stdout: %s", result.stdout)
        if result.stderr:
            logger.debug("  BET stderr: %s", result.stderr)
        logger.info("Step 3: BET skull stripping complete.")

        # verify BET outputs
        if not os.path.exists(mask_img):
            raise RuntimeError(f"BET failed to create mask: {mask_img}")
        if not os.path.exists(skulled_img):
            raise RuntimeError(f"BET failed to create skulled image: {skulled_img}")

        # step 4: apply brain mask to the ORIGINAL CTA
        subprocess.run(["fslmaths", nii_path, "-mul", mask_img, brain_img], check=True, capture_output=True)

        logger.info("Step 4: Brain mask applied to original CTA.")

        # step 5: clip the final brain image
        nii_img = nib.load(brain_img)
        nii_data = nii_img.get_fdata()
        clipped_data = np.clip(nii_data, clip_value[0], clip_value[1])
        clipped_nii = nib.Nifti1Image(clipped_data, nii_img.affine, nii_img.header)
        nib.save(clipped_nii, final_clipped_img)

        logger.info("Step 5: Final brain image clipped to range %s.", clip_value)

        # move (not copy) the mask, so BET's *_skulled_mask name is not kept among the intermediates
        shutil.move(mask_img, final_mask_img)

        logger.info("Skull-stripped image saved at: '%s'", final_clipped_img)
        logger.info("Skull mask saved at: '%s'", final_mask_img)

    except subprocess.CalledProcessError as e:
        error_msg = e.stderr if hasattr(e, "stderr") and e.stderr else ""
        if not error_msg and hasattr(e, "stdout") and e.stdout:
            error_msg = e.stdout
        if not error_msg:
            error_msg = f"Command returned exit status {e.returncode}"

        raise RuntimeError(f"FSL command failed for '{nii_path}' with error:\n{error_msg}") from e

    finally:
        # always cleanup temporary directory
        if os.path.exists(temp_dir):
            if not cleanup:
                # if user wants to keep intermediates, move them to output_path
                for file in sorted(os.listdir(temp_dir)):
                    src = os.path.join(temp_dir, file)
                    dst = os.path.join(output_path, file)
                    if os.path.isfile(src) and not os.path.exists(dst):
                        shutil.copy2(src, dst)

            # remove temp directory
            shutil.rmtree(temp_dir)
            if cleanup:
                logger.debug("Temporary files removed.")

    return final_clipped_img


# Maximum Intensity Projection


def mip(
    nii_path: str,
    output_path: str,
    window_size: int = 10,
    view: str = "axial",
    debug: bool = False,
    saving_mode: str = "case",
) -> Union[str, list[str]]:
    """
    Generate a sliding-window Maximum Intensity Projection (MIP) from a 3D NIfTI volume.

    For each slice along the chosen anatomical axis, a local neighborhood of size
    ``2 * window_size + 1`` is extracted and collapsed using a max-intensity
    projection. The output is a 3D volume of identical shape to the input, where
    every slice represents a local MIP centered on that slice index.

    The resulting file is saved as:

        ``<PREFIX>_mip_<VIEW>.nii.gz``

    .. note::
       - This is **not** a global projection. Each output slice is generated
         using a local sliding window centered around its index.
       - The input NIfTI must contain a single 3D volume (shape ``(X, Y, Z)``).
       - The affine transformation and on-disk dtype of the input NIfTI are preserved.
       - A warning is logged if the array axes are not (left-right, front-back,
         up-down), because ``view`` refers to array axes.

    :param nii_path:
        Path to the input ``.nii.gz`` file. Must contain a 3D CTA/CT volume.

    :param output_path:
        Directory where the MIP output file will be saved.
        Created automatically if it does not exist.

    :param window_size:
        Number of slices on each side of the current slice used to compute
        the local MIP. Effective window length is ``2 * window_size + 1``.

    :param view:
        Anatomical orientation that defines the projection axis:

        - ``"axial"``   → projection along the Z-axis (default)
        - ``"coronal"`` → projection along the Y-axis
        - ``"sagittal"``→ projection along the X-axis

    :param debug:
        If ``True``, prints progress information and the output filename.

    :raises FileNotFoundError:
        If the input file does not exist.

    :raises ValueError:
        If the input file is not ``.nii.gz``, if the NIfTI data is not 3D,
        or if ``view`` is not one of the allowed values.

    ``nii_path`` may also be a folder: every NIfTI file in it is processed and the list of output paths
    is returned. Files that fail are logged and skipped; if all fail, the first error is raised.

    :param saving_mode:
        Folder input only. ``"case"`` (default) writes to ``<case>/<view>/``, ``"view"`` writes every
        output to ``<view>/``.

    Example
    -------
    >>> from nidataset.preprocessing import mip
    >>>
    >>> mip(
    ...     nii_path="CTA_patient001.nii.gz",
    ...     output_path="./MIP_results/",
    ...     window_size=20,
    ...     view="axial",
    ...     debug=True
    ... )
    """
    if os.path.isdir(nii_path):
        validate_view(view)
        validate_saving_mode(saving_mode, "view")

        def one(path: str) -> str:
            case = strip_nifti_ext(os.path.basename(path)) if saving_mode == "case" else ""
            return mip(path, os.path.join(output_path, case, view), window_size, view, debug)

        return run_folder(nii_path, one, "Processing NIfTI files")

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # validate input path and extension
    validate_nifti_path(nii_path)

    # validate view parameter
    validate_view(view)

    # create output dir if it does not exists
    ensure_dir(output_path)

    # load the NIfTI file (on-disk dtype)
    nii_img, nii_data = load_volume(nii_path)
    affine = nii_img.affine  # preserve transformation matrix
    warn_if_not_xyz(affine, nii_path)

    # validate NIfTI data dimensions
    if nii_data.ndim != 3:
        raise ValueError(f"Error: expected a 3D NIfTI file. Got shape '{nii_data.shape}' instead.")

    # define projection axis
    view_mapping = {"axial": 2, "coronal": 1, "sagittal": 0}
    axis_index = view_mapping[view]

    # define prefix as the nii.gz filename
    prefix = strip_nifti_ext(os.path.basename(nii_path))

    # initialize MIP output volume
    mip_data = np.zeros_like(nii_data)

    # iterate over each slice along the chosen axis
    tqdm_desc = f"Processing MIP ({view}, {window_size} slices) for {prefix}"
    for i in tqdm(range(nii_data.shape[axis_index]), desc=tqdm_desc, unit="slice"):
        # define the range of slices from i - window_size to i + window_size
        start_slice = max(0, i - window_size)  # ensure range doesn't go below 0
        end_slice = min(nii_data.shape[axis_index], i + window_size + 1)  # ensure range doesn't exceed data

        # extract the subvolume for projection
        if view == "axial":
            subvolume = nii_data[:, :, start_slice:end_slice]
            mip_result = np.max(subvolume, axis=2)
            mip_data[:, :, i] = mip_result
        elif view == "coronal":
            subvolume = nii_data[:, start_slice:end_slice, :]
            mip_result = np.max(subvolume, axis=1)
            mip_data[:, i, :] = mip_result
        elif view == "sagittal":
            subvolume = nii_data[start_slice:end_slice, :, :]
            mip_result = np.max(subvolume, axis=0)
            mip_data[i, :, :] = mip_result

    # save the new image to a file
    mip_filename = os.path.join(output_path, f"{prefix}_mip_{view}.nii.gz")
    save_volume(mip_data, affine, nii_img.header, mip_filename)

    logger.info("MIP saved at: %s", mip_filename)

    return mip_filename


# Resampling


_INTERPOLATORS = {"bspline": sitk.sitkBSpline, "linear": sitk.sitkLinear, "nearest": sitk.sitkNearestNeighbor}


def _check_interpolation(interpolation: str) -> None:
    if interpolation not in _INTERPOLATORS:
        raise ValueError(f"Error: interpolation must be one of {list(_INTERPOLATORS)}. Got '{interpolation}' instead.")


def _check_spacing(spacing) -> np.ndarray:
    values = np.asarray(spacing, dtype=float)
    if values.ndim == 0:
        values = np.repeat(values, 3)
    if values.shape != (3,) or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"Error: spacing must be a positive number or three positive numbers. Got {spacing!r}.")
    return values


def _resample_file(nii_path: str, out_file: str, interpolation: str, size=None, spacing=None) -> str:
    """
    Resample *nii_path* to a grid given by *size* (field of view kept exactly) or by
    *spacing* (kept exactly, size rounded), centred on the input field of view.
    """
    image = sitk.ReadImage(nii_path)
    if image.GetDimension() != 3:
        raise ValueError(f"Error: expected a 3D NIfTI file. Got {image.GetDimension()} dimensions instead.")
    old_size = np.array(image.GetSize())
    old_spacing = np.array(image.GetSpacing())

    if size is None:
        new_spacing = spacing
        new_size = np.maximum(1, np.round(old_size * old_spacing / new_spacing)).astype(int)
    else:
        new_size = np.array(size, dtype=int)
        new_spacing = old_spacing * old_size / new_size

    # both grids share the same physical centre; origin is the centre of voxel 0
    shift = ((old_size - 1) * old_spacing - (new_size - 1) * new_spacing) / 2
    direction = np.array(image.GetDirection()).reshape(3, 3)
    origin = np.array(image.GetOrigin()) + direction @ shift

    values = sitk.GetArrayViewFromImage(image)
    low, high = float(values.min()), float(values.max())

    # interpolate in float64, so integer types are rounded below instead of truncated by ITK
    resampled = sitk.Resample(
        image,
        new_size.tolist(),
        sitk.Transform(),  # identity transform
        _INTERPOLATORS[interpolation],
        origin.tolist(),
        new_spacing.tolist(),
        image.GetDirection(),
        low,
        sitk.sitkFloat64,
    )
    data = np.clip(sitk.GetArrayFromImage(resampled), low, high)  # B-spline overshoots
    if np.issubdtype(values.dtype, np.integer):
        data = np.round(data)
    result = sitk.GetImageFromArray(data.astype(values.dtype))
    result.CopyInformation(resampled)
    sitk.WriteImage(result, out_file)

    logger.info("Resampled image saved at: '%s'", out_file)
    return out_file


def resampling(
    nii_path: str,
    output_path: str,
    desired_volume: tuple,
    debug: bool = False,
    interpolation: str = "bspline",
    saving_mode: str = "case",
) -> Union[str, list[str]]:
    """
    Resample a 3D NIfTI volume to a target spatial size while preserving its
    physical field of view.

    The function computes a new voxel spacing such that the original physical
    dimensions of the volume are maintained when interpolating the data into the
    new ``desired_volume`` grid. The output is saved as:

        ``<PREFIX>_resampled.nii.gz``

    .. note::
       - Only 3D NIfTI files (shape ``(X, Y, Z)``) are supported.
       - The affine information (origin, spacing, direction) is recalculated
         consistently using SimpleITK: the outer corners of the volume do not move.
       - Values are clipped to the input intensity range and keep the input dtype.

    :param nii_path:
        Path to the input ``.nii.gz`` file containing a single 3D volume.

    :param output_path:
        Directory where the resampled volume will be saved. Created if it does
        not exist.

    :param desired_volume:
        Target volume size as a tuple ``(X, Y, Z)``. Must contain exactly three
        integers.

    :param debug:
        If ``True``, prints the location of the saved output.

    :param interpolation:
        ``"bspline"`` (default), ``"linear"`` or ``"nearest"``. Use ``"nearest"``
        for masks and label maps: it never creates new values.

    :raises FileNotFoundError:
        If the input file does not exist.

    :raises ValueError:
        If the file format is incorrect, the input volume is invalid,
        ``desired_volume`` does not contain three values, or ``interpolation``
        is unknown.

    ``nii_path`` may also be a folder: every NIfTI file in it is processed and the list of output paths
    is returned. Files that fail are logged and skipped; if all fail, the first error is raised.

    :param saving_mode:
        Folder input only. ``"case"`` (default) creates a subfolder per image, ``"folder"`` saves all
        images in ``output_path``.

    Example
    -------
    >>> from nidataset.preprocessing import resampling
    >>>
    >>> resampling(
    ...     nii_path="path/to/input_image.nii.gz",
    ...     output_path="path/to/output/",
    ...     desired_volume=(224, 224, 128),
    ...     debug=True
    ... )
    """
    if os.path.isdir(nii_path):
        validate_saving_mode(saving_mode, "folder")

        def one(path: str) -> str:
            case = strip_nifti_ext(os.path.basename(path))
            out_dir = os.path.join(output_path, case) if saving_mode == "case" else output_path
            return resampling(path, out_dir, desired_volume, debug, interpolation)

        return run_folder(nii_path, one, "Processing NIfTI files")

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # validate input path and extension
    validate_nifti_path(nii_path)

    # ensure tuple has three values
    if len(desired_volume) != 3:
        raise ValueError(
            f"Error: invalid desired_volume value. Expected three values. Got '{len(desired_volume)}' instead."
        )

    _check_interpolation(interpolation)

    # create output dir if it does not exist
    ensure_dir(output_path)

    prefix = strip_nifti_ext(os.path.basename(nii_path))
    resampled_filename = os.path.join(output_path, f"{prefix}_resampled.nii.gz")
    return _resample_file(nii_path, resampled_filename, interpolation, size=desired_volume)


@folder_input("Resampling to spacing")
def resample_to_spacing(
    nii_path: str,
    output_path: str,
    spacing: Union[float, tuple] = (1.0, 1.0, 1.0),
    interpolation: str = "bspline",
    debug: bool = False,
) -> Union[str, list[str]]:
    """
    Resample a 3D NIfTI volume to a target voxel spacing.

    The output is saved as ``<PREFIX>_resampled_spacing.nii.gz``. Its spacing is
    exactly the requested one; each axis has ``max(1, round(size * old / new))``
    voxels and the new grid is centred on the input field of view.

    :param nii_path:      Path to the input 3D NIfTI file.
    :param output_path:   Directory for the output. Created if missing.
    :param spacing:       Spacing in mm, in array-axis order, or a single number
                          for isotropic voxels.
    :param interpolation: ``"bspline"`` (default), ``"linear"`` or ``"nearest"``
                          (masks and label maps).
    :param debug:         If ``True``, logs details.

    :returns: Path to the resampled file.

    :raises FileNotFoundError: If the input file does not exist.
    :raises ValueError: If the input is not a 3D NIfTI file, or ``spacing`` or
        ``interpolation`` is invalid.

    ``nii_path`` may also be a folder: every NIfTI file in it is processed with the same options
    (outputs go directly in ``output_path``) and the list of output paths is returned. Files that fail are
    logged and skipped; if all fail, the first error is raised.

    Example
    -------
    >>> resample_to_spacing("scan.nii.gz", "output/", spacing=1.0)
    """
    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    validate_nifti_path(nii_path)
    new_spacing = _check_spacing(spacing)
    _check_interpolation(interpolation)
    ensure_dir(output_path)

    prefix = strip_nifti_ext(os.path.basename(nii_path))
    out_file = os.path.join(output_path, f"{prefix}_resampled_spacing.nii.gz")
    return _resample_file(nii_path, out_file, interpolation, spacing=new_spacing)


# Registration


def register_CTA(
    nii_path: str,
    mask_path: str,
    template_path: str,
    template_mask_path: str,
    output_path: str,
    cleanup: bool = False,
    debug: bool = False,
    number_histogram_bins: int = 128,
    learning_rate: Optional[float] = None,
    number_iterations: int = 2000,
    initialization_strategy: int = sitk.CenteredTransformInitializerFilter.MOMENTS,
    sigma_first: float = 2.0,
    sigma_second: float = 3.0,
    metric_sampling_percentage: float = 0.5,
    initial_transform=None,
    random_seed: Optional[int] = 42,
    fill_value: Optional[float] = None,
    saving_mode: str = "case",
) -> Union[str, list[str]]:
    """
    Registers a CTA volume to a reference template using Mutual Information.
    The pipeline applies Gaussian-based preprocessing on the CTA, loads the
    corresponding masks, performs MI-driven rigid registration, and saves:

        <PREFIX>_registered.nii.gz
        <PREFIX>_gaussian_filtered.nii.gz
        <PREFIX>_transformation.tfm

    .. note::
       - The registration uses a configurable initializer (MOMENTS or GEOMETRY),
         Mattes Mutual Information, and Gradient Descent optimization.
       - The CTA undergoes low/high-intensity suppression and two sequential
         Gaussian smoothings before registration.
       - The template and CTA masks are used to constrain the metric.

    :param nii_path:
        Path to the input CTA ``.nii.gz`` volume.

    :param mask_path:
        Path to the CTA brain mask used to restrict the registration metric.

    :param template_path:
        Path to the reference template image (typically MNI-like CTA template).

    :param template_mask_path:
        Path to the template mask, used as the fixed-image mask.

    :param output_path:
        Directory where all output files will be saved (registered CTA,
        transformation, and temporary filtered CTA). Created if it does not exist.

    :param cleanup:
        If ``True``, deletes the intermediate
        ``<PREFIX>_gaussian_filtered.nii.gz`` file after registration.

    :param debug:
        If ``True``, prints detailed information about the registration process.

    :param number_histogram_bins:
        Number of histogram bins for Mattes Mutual Information metric.
        Default: 128. Common values: 10, 50, 64, 128.

    :param learning_rate:
        Learning rate for the Gradient Descent optimizer. ``None`` (default) lets
        SimpleITK estimate it once from the physical-shift scales, which is the
        recommended setting. A number is used as given (no estimation).

    :param number_iterations:
        Maximum number of optimization iterations.
        Default: 2000. Common values: 500-5000.

    :param initialization_strategy:
        Strategy for initializing the transformation. Options:

        - ``sitk.CenteredTransformInitializerFilter.MOMENTS`` (default) —
          align based on image moments (center of mass)
        - ``sitk.CenteredTransformInitializerFilter.GEOMETRY`` —
          align based on image geometry (center and orientation)

    :param sigma_first:
        Standard deviation for the first Gaussian smoothing filter.
        Default: 2.0.

    :param sigma_second:
        Standard deviation for the second Gaussian smoothing filter.
        Default: 3.0.

    :param metric_sampling_percentage:
        Percentage of voxels to sample for metric evaluation (0.0-1.0).
        Default: 0.5 (50%).

    :param initial_transform:
        Initial transformation object. If ``None``, defaults to
        ``sitk.Euler3DTransform()``. Can be any SimpleITK transform type
        (e.g., ``sitk.Euler3DTransform()``, ``sitk.AffineTransform(3)``).

    :param random_seed:
        Positive seed for the random metric sampling, so the same inputs always give
        the same transform. ``None`` seeds from the wall clock (results then vary from
        run to run). ``0`` is rejected: SimpleITK reads it
        as "use the wall clock", which would silently defeat the seed.

    :param fill_value:
        Value of the registered image outside the scan's field of view. ``None``
        (default) uses the scan's minimum (air for CT in HU).

    :raises FileNotFoundError:
        If any input file does not exist.

    :raises ValueError:
        If the input file is not a valid ``.nii.gz`` or has invalid dimensions.

    ``nii_path`` may also be a folder; ``mask_path`` is then a folder holding ``<PREFIX>_mask.nii.gz``
    (also in a ``<PREFIX>/`` subfolder, as ``skull_CTA`` writes it) for each scan (scans without one are
    skipped with a warning). The list of registered image paths is returned. Files that fail are logged
    and skipped; if all fail, the first error is raised.

    :param saving_mode:
        Folder input only.

        - ``"case"`` (default): everything for a scan goes in ``<PREFIX>/``.
        - ``"folder"``: images in ``registered/``, transforms in ``transforms/``. The ``_temp_<PREFIX>/``
          working folders are kept unless ``cleanup=True``.

    Example
    -------
    >>> from nidataset.preprocessing import register_CTA
    >>> import SimpleITK as sitk
    >>>
    >>> # basic usage with default parameters
    >>> register_CTA(
    ...     nii_path="dataset/case001.nii.gz",
    ...     mask_path="dataset/case001_mask.nii.gz",
    ...     template_path="templates/CTA_template.nii.gz",
    ...     template_mask_path="templates/CTA_template_mask.nii.gz",
    ...     output_path="output/case001/",
    ...     cleanup=True
    ... )
    >>>
    >>> # custom registration parameters
    >>> register_CTA(
    ...     nii_path="dataset/case001.nii.gz",
    ...     mask_path="dataset/case001_mask.nii.gz",
    ...     template_path="templates/CTA_template.nii.gz",
    ...     template_mask_path="templates/CTA_template_mask.nii.gz",
    ...     output_path="output/case001/",
    ...     number_histogram_bins=64,
    ...     learning_rate=0.01,
    ...     number_iterations=1000,
    ...     initialization_strategy=sitk.CenteredTransformInitializerFilter.GEOMETRY,
    ...     debug=True
    ... )
    """
    options = dict(locals())  # must stay the first statement: exactly the arguments, reused per file
    if os.path.isdir(nii_path):
        validate_saving_mode(saving_mode, "folder")
        ensure_dir(output_path)
        if saving_mode == "folder":
            registered_dir = os.path.join(output_path, "registered")
            transforms_dir = os.path.join(output_path, "transforms")
            ensure_dir(registered_dir)
            ensure_dir(transforms_dir)

        def one(path: str) -> Optional[str]:
            prefix = strip_nifti_ext(os.path.basename(path))
            mask = find_mask(mask_path, os.path.basename(path), same_name=False)
            if mask is None:
                logger.warning("No mask found for %s in '%s', skipping...", os.path.basename(path), mask_path)
                return None
            # "folder" mode registers into a temporary folder, then sorts the outputs
            work_dir = os.path.join(output_path, prefix if saving_mode == "case" else f"_temp_{prefix}")
            result = register_CTA(**{**options, "nii_path": path, "mask_path": mask, "output_path": work_dir})
            if saving_mode == "case":
                return result
            registered = os.path.join(registered_dir, f"{prefix}_registered.nii.gz")
            os.rename(result, registered)
            transform_name = f"{prefix}_transformation.tfm"
            os.rename(os.path.join(work_dir, transform_name), os.path.join(transforms_dir, transform_name))
            if cleanup:
                shutil.rmtree(work_dir)
            return registered

        return run_folder(nii_path, one, "Processing CTA files")

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # check if input files exist and validate NIfTI path
    for file_path in [nii_path, mask_path, template_path, template_mask_path]:
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Error: the input file '{file_path}' does not exist.")

    # ensure the file is a valid NIfTI file
    validate_nifti_path(nii_path)

    # create output directory if it does not exist
    ensure_dir(output_path)

    # extract case number
    prefix = strip_nifti_ext(os.path.basename(nii_path))

    # paths for saving outputs
    transformation_path = os.path.join(output_path, f"{prefix}_transformation.tfm")
    registered_folder = os.path.join(output_path, f"{prefix}_registered.nii.gz")

    # load CTA image
    image = nib.load(nii_path).get_fdata().astype(np.float32)

    # apply preprocessing steps
    image[image < 0] = 0  # remove negative values
    image = gaussian_filter(image, sigma=sigma_first)  # first Gaussian filter
    image[image > 95] = 0  # remove high-intensity values
    image = gaussian_filter(image, sigma=sigma_second)  # second Gaussian filter

    # save preprocessed CTA
    image_gaussian_path = os.path.join(output_path, f"{prefix}_gaussian_filtered.nii.gz")
    nib.save(nib.Nifti1Image(image, nib.load(nii_path).affine), image_gaussian_path)

    # load images for registration
    image_gaussian = sitk.ReadImage(image_gaussian_path, sitk.sitkFloat32)
    template = sitk.ReadImage(template_path, sitk.sitkFloat32)
    template_mask = sitk.ReadImage(template_mask_path, sitk.sitkFloat32)
    mask = sitk.ReadImage(mask_path, sitk.sitkFloat32)

    # ensure input CTA has the same pixel type as the template
    image_gaussian = sitk.Cast(image_gaussian, template.GetPixelID())

    # clip intensity values in CTA (0 to 100)
    image_gaussian = sitk.Clamp(
        image_gaussian, lowerBound=0, upperBound=100, outputPixelType=image_gaussian.GetPixelID()
    )

    # registration method
    registration_method = sitk.ImageRegistrationMethod()

    # set initial transform type (default to Euler3DTransform if None)
    if initial_transform is None:
        initial_transform = sitk.Euler3DTransform()

    # initialize transformation based on selected strategy
    initial_transform = sitk.CenteredTransformInitializer(
        template_mask, mask, initial_transform, initialization_strategy
    )
    registration_method.SetInitialTransform(initial_transform, inPlace=False)

    # set metric as Mutual Information
    registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=number_histogram_bins)
    registration_method.SetMetricMovingMask(mask)
    registration_method.SetMetricFixedMask(template_mask)
    registration_method.SetMetricSamplingStrategy(registration_method.RANDOM)
    if random_seed is not None and random_seed <= 0:
        raise ValueError(f"Error: random_seed must be a positive integer or None. Got {random_seed!r}.")
    if random_seed is None:
        registration_method.SetMetricSamplingPercentage(metric_sampling_percentage)
    else:
        registration_method.SetMetricSamplingPercentage(metric_sampling_percentage, random_seed)

    # interpolation method
    registration_method.SetInterpolator(sitk.sitkLinear)

    # optimizer settings
    registration_method.SetOptimizerAsGradientDescent(
        learningRate=1.0 if learning_rate is None else learning_rate,
        numberOfIterations=number_iterations,
        estimateLearningRate=registration_method.Once if learning_rate is None else registration_method.Never,
    )
    registration_method.SetOptimizerScalesFromPhysicalShift()

    # perform the registration
    transformation = registration_method.Execute(template, image_gaussian)

    # save the registered images
    original = sitk.ReadImage(nii_path)
    fill = float(sitk.GetArrayViewFromImage(original).min()) if fill_value is None else float(fill_value)
    image_registered = sitk.Resample(original, template, transformation, sitk.sitkLinear, fill)
    sitk.WriteImage(image_registered, registered_folder)

    # save the transformation
    sitk.WriteTransform(transformation, transformation_path)

    # delete the temporary gaussian image if cleanup is True
    if cleanup and os.path.exists(image_gaussian_path):
        os.remove(image_gaussian_path)

    logger.info("Registered image saved at: '%s'.", registered_folder)
    logger.info("Transformation file saved at: '%s'.", transformation_path)

    return registered_folder


def _register_folder(
    func, folder, suffix, transform_folder, registered_folder, output_path, saving_mode, desc, **options
) -> list[str]:
    """Folder mode of ``register_mask`` / ``register_annotation``: match each file to its case by prefix."""
    validate_saving_mode(saving_mode, "folder")
    ensure_dir(output_path)

    def one(path: str) -> Optional[str]:
        prefix = strip_nifti_ext(os.path.basename(path)).removesuffix(suffix)
        case = prefix if saving_mode == "case" else ""
        transform_file = os.path.join(transform_folder, case, f"{prefix}_transformation.tfm")
        registered_file = os.path.join(registered_folder, case, f"{prefix}_registered.nii.gz")
        if not os.path.exists(transform_file):
            logger.warning("Transformation file not found at '%s', skipping...", transform_file)
            return None
        if not os.path.exists(registered_file):
            logger.warning("Reference image not found at '%s', skipping...", registered_file)
            return None
        out_file = os.path.join(output_path, case, f"{prefix}_registered{suffix}.nii.gz")
        return func(path, transform_file, registered_file, out_file, **options)

    return run_folder(folder, one, desc)


def register_mask(
    mask_path: str,
    transform_path: str,
    registered_path: str,
    output_path: str,
    is_binary: bool = True,
    debug: bool = False,
    saving_mode: str = "case",
) -> Union[str, list[str]]:
    """
    Apply a saved spatial transformation to a mask using a registered image
    as reference.

    This function propagates a mask through a previously computed registration
    by resampling it into the space of a registered image. It is typically used
    to align brain masks, vessel masks, segmentation masks, or ROIs after image
    registration workflows.

    .. note::
       - The transformation must already exist (e.g. produced by ``register_CTA``)
       - The registered image defines the target space, resolution, and grid
       - Binary masks are resampled with nearest-neighbor interpolation to
         preserve labels
       - Continuous-valued masks are resampled with linear interpolation
       - The input mask filename is expected to end with ``_mask.nii.gz``

    :param mask_path:
        Path to the input mask file (``*_mask.nii.gz``) to be transformed.

    :param transform_path:
        Path to the saved transformation file (``.tfm``) obtained from a previous
        registration.

    :param registered_path:
        Path to the registered image (``.nii.gz``) that defines the target space.
        This must correspond to the image used when computing the transformation.

    :param output_path:
        Path (including filename) where the transformed mask will be saved.

    :param is_binary:
        If ``True``, uses nearest-neighbor interpolation to preserve discrete
        labels (recommended for binary or multi-class masks).
        If ``False``, uses linear interpolation for continuous-valued masks.
        Default: ``True``.

    :param debug:
        If ``True``, prints additional information about the transformation and
        output path.

    :raises FileNotFoundError:
        If the mask, transformation, or reference image file does not exist.

    :raises ValueError:
        If the input mask filename does not end with ``_mask.nii.gz``.

    ``mask_path`` may also be a folder; ``transform_path`` and ``registered_path`` are then folders too, and
    ``output_path`` is a directory. Files are matched by the name without ``_mask``; a case without its
    transform or registered image is skipped with a warning. The list of output paths is returned. Files that
    fail are logged and skipped; if all fail, the first error is raised.

    :param saving_mode:
        Folder input only.

        - ``"case"`` (default): reads ``<folder>/<PREFIX>/<PREFIX>_transformation.tfm`` and
          ``<PREFIX>_registered.nii.gz``, writes ``output_path/<PREFIX>/<PREFIX>_registered_mask.nii.gz``.
        - ``"folder"``: the same files directly in the folders, without the per-case subfolder.

    Example
    -------
    >>> from nidataset.preprocessing import register_CTA, register_mask
    >>>
    >>> # Step 1: register the CTA image
    >>> register_CTA(
    ...     nii_path="scan.nii.gz",
    ...     mask_path="scan_mask.nii.gz",
    ...     template_path="template.nii.gz",
    ...     template_mask_path="template_mask.nii.gz",
    ...     output_path="registered/",
    ...     debug=True
    ... )
    >>>
    >>> # Step 2: apply the same transformation to another mask
    >>> register_mask(
    ...     mask_path="scan_vessel_mask.nii.gz",
    ...     transform_path="registered/scan_transformation.tfm",
    ...     registered_path="registered/scan_registered.nii.gz",
    ...     output_path="registered/scan_vessel_registered_mask.nii.gz",
    ...     is_binary=True,
    ...     debug=True
    ... )
    """
    if os.path.isdir(mask_path):
        return _register_folder(
            register_mask,
            mask_path,
            "_mask",
            transform_path,
            registered_path,
            output_path,
            saving_mode,
            "Processing masks",
            is_binary=is_binary,
            debug=debug,
        )

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # check if input files exist
    for file_path in [mask_path, transform_path, registered_path]:
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Error: the input file '{file_path}' does not exist.")

    # ensure the mask is a _mask.nii.gz file
    if not mask_path.endswith("_mask.nii.gz"):
        raise ValueError(f"Error: invalid file format. Expected a '_mask.nii.gz' file. Got '{mask_path}' instead.")

    # create output directory if it does not exist
    output_dir = os.path.dirname(output_path)
    if output_dir:
        ensure_dir(output_dir)

    # load the input mask
    mask = sitk.ReadImage(mask_path, sitk.sitkFloat32)

    # load the reference image (defines target space)
    reference_image = sitk.ReadImage(registered_path, sitk.sitkFloat32)

    # load the saved transformation
    transformation = sitk.ReadTransform(transform_path)

    # choose interpolation method based on mask type
    if is_binary:
        interpolator = sitk.sitkNearestNeighbor
    else:
        interpolator = sitk.sitkLinear

    # apply the transformation
    registered_mask = sitk.Resample(mask, reference_image, transformation, interpolator, 0.0, mask.GetPixelID())

    # save the transformed mask
    sitk.WriteImage(registered_mask, output_path)

    logger.info("Registered mask saved at: '%s'.", output_path)

    return output_path


def register_annotation(
    annotation_path: str,
    transform_path: str,
    registered_path: str,
    output_path: str,
    recalculate_bbox: bool = True,
    debug: bool = False,
    saving_mode: str = "case",
) -> Union[str, list[str]]:
    """
    Apply a saved spatial transformation to an annotation and optionally
    recalculate a tight axis-aligned bounding box.

    This function propagates an annotation volume (typically a bounding-box mask)
    through a previously computed registration by resampling it into the space
    of a registered reference image. After transformation, it can either preserve
    the exact deformed annotation or recompute tight, axis-aligned bounding
    boxes: one per source lesion (26-connected component of each label value),
    keeping its label value. Where boxes overlap, the smaller one wins.

    .. note::
       - The transformation must already exist (e.g. generated by ``register_CTA``)
       - The registered image defines the target space, resolution, and grid
       - Nearest-neighbor interpolation is used to preserve discrete labels
       - ``recalculate_bbox=True`` is recommended when annotations represent
         axis-aligned bounding boxes and the registration includes rotations
       - If the transformed annotation contains no foreground voxels, an empty
         mask is saved

    :param annotation_path:
        Path to the input annotation file (``*_bbox.nii.gz``), typically encoding
        a bounding box or binary region of interest.

    :param transform_path:
        Path to the saved transformation file (``.tfm``) obtained from a previous
        registration.

    :param registered_path:
        Path to the registered reference image (``.nii.gz``) that defines the
        target space and sampling grid.

    :param output_path:
        Path (including filename) where the transformed annotation will be saved.

    :param recalculate_bbox:
        If ``True``, computes a tight, axis-aligned bounding box around each
        transformed lesion.
        If ``False``, preserves the exact deformed annotation shape after
        transformation.
        Default: ``True``.

    :param debug:
        If ``True``, prints detailed information about the transformation,
        bounding box recalculation, and output path.

    :raises FileNotFoundError:
        If the annotation, transformation, or reference image file does not exist.

    :raises ValueError:
        If the input annotation filename does not end with ``_bbox.nii.gz``.

    ``annotation_path`` may also be a folder; ``transform_path`` and ``registered_path`` are then folders too, and
    ``output_path`` is a directory. Files are matched by the name without ``_bbox``; a case without its
    transform or registered image is skipped with a warning. The list of output paths is returned. Files that
    fail are logged and skipped; if all fail, the first error is raised.

    :param saving_mode:
        Folder input only.

        - ``"case"`` (default): reads ``<folder>/<PREFIX>/<PREFIX>_transformation.tfm`` and
          ``<PREFIX>_registered.nii.gz``, writes ``output_path/<PREFIX>/<PREFIX>_registered_bbox.nii.gz``.
        - ``"folder"``: the same files directly in the folders, without the per-case subfolder.

    Example
    -------
    >>> from nidataset.preprocessing import register_CTA, register_annotation
    >>>
    >>> # Step 1: register the CTA image
    >>> register_CTA(
    ...     nii_path="scan.nii.gz",
    ...     mask_path="scan_mask.nii.gz",
    ...     template_path="template.nii.gz",
    ...     template_mask_path="template_mask.nii.gz",
    ...     output_path="registered/",
    ...     debug=True
    ... )
    >>>
    >>> # Step 2: transform annotation with bounding box recalculation
    >>> register_annotation(
    ...     annotation_path="scan_lesion_bbox.nii.gz",
    ...     transform_path="registered/scan_transformation.tfm",
    ...     registered_path="registered/scan_registered.nii.gz",
    ...     output_path="registered/scan_lesion_bbox_registered_mask.nii.gz",
    ...     recalculate_bbox=True,
    ...     debug=True
    ... )
    >>>
    >>> # Alternative: preserve the exact deformed annotation
    >>> register_annotation(
    ...     annotation_path="scan_lesion_precise_bbox.nii.gz",
    ...     transform_path="registered/scan_transformation.tfm",
    ...     registered_path="registered/scan_registered.nii.gz",
    ...     output_path="registered/scan_lesion_precise_registered.nii.gz",
    ...     recalculate_bbox=False,
    ...     debug=True
    ... )
    """
    if os.path.isdir(annotation_path):
        return _register_folder(
            register_annotation,
            annotation_path,
            "_bbox",
            transform_path,
            registered_path,
            output_path,
            saving_mode,
            "Processing annotations",
            recalculate_bbox=recalculate_bbox,
            debug=debug,
        )

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # check if input files exist
    for file_path in [annotation_path, transform_path, registered_path]:
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Error: the input file '{file_path}' does not exist.")

    # ensure the annotation is a _bbox.nii.gz file
    if not annotation_path.endswith("_bbox.nii.gz"):
        raise ValueError(
            f"Error: invalid file format. Expected a '_bbox.nii.gz' file. Got '{annotation_path}' instead."
        )

    # create output directory if it does not exist
    output_dir = os.path.dirname(output_path)
    if output_dir:
        ensure_dir(output_dir)

    # load the annotation
    annotation = sitk.ReadImage(annotation_path, sitk.sitkFloat32)

    # load the reference image (defines target space)
    reference_image = sitk.ReadImage(registered_path, sitk.sitkFloat32)

    # load the saved transformation
    transformation = sitk.ReadTransform(transform_path)

    # apply the transformation to the annotation
    transformed_annotation = sitk.Resample(
        annotation, reference_image, transformation, sitk.sitkNearestNeighbor, 0.0, annotation.GetPixelID()
    )

    if recalculate_bbox:
        _write_lesion_boxes(annotation_path, transformation, reference_image, output_path)
    else:
        # save the deformed annotation without recalculation
        sitk.WriteImage(transformed_annotation, output_path)

    logger.info("Registered annotation saved at: '%s'.", output_path)

    return output_path


def _write_lesion_boxes(annotation_path: str, transformation, reference_image, output_path: str) -> None:
    """
    One tight box per source lesion (26-connected component of one label value),
    painted with that label value on the reference grid.
    """
    annotation = sitk.ReadImage(annotation_path)
    source = sitk.GetArrayFromImage(annotation)

    components = np.zeros(source.shape, dtype=np.int32)
    values: list = []  # values[i] is the label of component i + 1
    for value in np.unique(source[source > 0]):
        labelled, count = ndi.label(source == value, structure=np.ones((3, 3, 3)))
        components[labelled > 0] = labelled[labelled > 0] + len(values)
        values += [value] * count

    component_image = sitk.GetImageFromArray(components)
    component_image.CopyInformation(annotation)
    moved = sitk.GetArrayFromImage(
        sitk.Resample(component_image, reference_image, transformation, sitk.sitkNearestNeighbor, 0.0)
    )

    top = max(values, default=1)
    if any(v != int(v) for v in values):
        dtype = np.float32
    else:
        dtype = np.uint8 if top <= 255 else np.uint16 if top <= 65535 else np.int32
    boxes = np.zeros(moved.shape, dtype=dtype)

    found = ndi.find_objects(moved, max_label=len(values)) if values else []
    lost = sum(box is None for box in found)
    if lost:
        logger.warning("%d lesion(s) of '%s' fall outside the registered grid.", lost, annotation_path)
    if lost == len(values):
        logger.warning("Transformed annotation is empty.")

    # largest first, so a small box overlapping a big one stays visible
    present = [(box, value) for box, value in zip(found, values) if box is not None]
    present.sort(key=lambda item: -np.prod([s.stop - s.start for s in item[0]]))
    for box, value in present:
        boxes[box] = value
        logger.debug("  Box of label %s: %s", value, box[::-1])

    result = sitk.GetImageFromArray(boxes)
    result.CopyInformation(reference_image)
    sitk.WriteImage(result, output_path)
