import csv
import logging
import os
from typing import Optional

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import ball, closing
from tqdm import tqdm

from ._helpers import (
    ensure_dir,
    find_mask,
    list_nifti_files,
    load_volume,
    run_nifti_dataset,
    save_volume,
    strip_nifti_ext,
    validate_nifti_path,
    warn_if_affine_differs,
)

logger = logging.getLogger("nidataset")


def swap_nifti_views(nii_path: str, output_path: str, source_view: str, target_view: str, debug: bool = False) -> str:
    """
    Swaps the anatomical view of a 3D NIfTI image by reordering axes, applying
    a 90-degree rotation, and updating the affine matrix to preserve orientation.
    Saves:

        <PREFIX>_swapped_<SOURCE VIEW>_to_<TARGET VIEW>.nii.gz

    .. note::
       - Supports swaps between axial, coronal, and sagittal views.
       - Each swap applies the necessary axis permutation and 90-degree rotation.
       - The affine matrix is updated to reflect the new orientation.
       - Voxel values and on-disk dtype are preserved exactly.
       - Input files must be 3D NIfTI images.
       - Output directory is created if it does not exist.

    :param nii_path:
        Path to the input 3D NIfTI (.nii.gz) file.

    :param output_path:
        Directory where the swapped NIfTI file will be saved. Created if missing.

    :param source_view:
        Current anatomical view of the volume. Must be one of ``"axial"``,
        ``"coronal"``, or ``"sagittal"``.

    :param target_view:
        Desired anatomical view. Must be one of ``"axial"``, ``"coronal"``,
        or ``"sagittal"``.

    :param debug:
        If ``True``, prints detailed information about the input shape, swapped
        shape, and saved file path.

    :returns:
        Path to the saved swapped NIfTI file.

    :raises FileNotFoundError:
        If the input NIfTI file does not exist.

    :raises ValueError:
        If the input file is not 3D, has invalid dimensions, or if the views
        are not among the allowed choices.

    Example
    -------
    >>> from nidataset.volume import swap_nifti_views
    >>>
    >>> swap_nifti_views(
    ...     nii_path="dataset/CTA_raw/case_01.nii.gz",
    ...     output_path="output/CTA_swapped/",
    ...     source_view="axial",
    ...     target_view="sagittal",
    ...     debug=True
    ... )
    """

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # check if the input file exists and has a valid NIfTI extension
    validate_nifti_path(nii_path)

    # validate the view parameters
    valid_views = {"axial", "coronal", "sagittal"}
    if source_view not in valid_views:
        raise ValueError(f"Error: The source view must be one of {valid_views}. Got '{source_view}' instead.")
    if target_view not in valid_views:
        raise ValueError(f"Error: The target view must be one of {valid_views}. Got '{target_view}' instead.")

    # create output dir if it does not exist
    ensure_dir(output_path)

    # load the NIfTI file, keeping the on-disk dtype
    nii_img, nii_data = load_volume(nii_path)
    affine = nii_img.affine.copy()  # preserve transformation matrix

    # validate NIfTI data dimensions
    if nii_data.ndim != 3:
        raise ValueError(f"Error: expected a 3D NIfTI file. Got shape '{nii_data.shape}' instead.")

    # Define valid swaps and corresponding axis reordering
    valid_swaps = {
        ("axial", "coronal"): (0, 2, 1),  # swap Y and Z → (X, Z, Y)
        ("coronal", "axial"): (0, 2, 1),  # swap back (X, Z, Y) → (X, Y, Z)
        ("axial", "sagittal"): (2, 1, 0),  # swap X and Z → (Z, Y, X)
        ("sagittal", "axial"): (2, 1, 0),  # swap back (Z, Y, X) → (X, Y, Z)
        ("coronal", "sagittal"): (1, 0, 2),  # swap X and Y → (Y, X, Z)
        ("sagittal", "coronal"): (1, 0, 2),  # swap back (Y, X, Z) → (X, Y, Z)
    }

    # Define necessary rotations (90 degrees clockwise)
    rotation_axes = {
        ("axial", "coronal"): (1, 2),  # Rotate around X
        ("coronal", "axial"): (1, 2),  # Rotate back around X
        ("axial", "sagittal"): (0, 2),  # Rotate around Y
        ("sagittal", "axial"): (0, 2),  # Rotate back around Y
        ("coronal", "sagittal"): (0, 1),  # Rotate around Z
        ("sagittal", "coronal"): (0, 1),  # Rotate back around Z
    }

    # check if the provided view swap is valid
    if (source_view, target_view) not in valid_swaps:
        raise ValueError(
            "Error: Invalid view swap. Choices are: axial ↔ coronal, axial ↔ sagittal, coronal ↔ sagittal."
        )

    # get the new axis order
    new_axes = valid_swaps[(source_view, target_view)]

    # swap axes in data
    swapped_data = np.transpose(nii_data, new_axes)

    # Apply the required 90-degree rotation
    rot_axes = rotation_axes[(source_view, target_view)]
    swapped_data = np.rot90(swapped_data, k=1, axes=rot_axes)  # k=1 means 90 degrees clockwise

    # Recompute the affine so every output voxel keeps the world-space position of
    # the input voxel it came from. The data is only relabeled (transpose + 90°
    # rotation, no interpolation), so the output-index -> input-index mapping is an
    # exact integer affine. We recover it by pushing a flat index volume through the
    # identical relabeling and reading back where each output voxel originated.
    # ponytail: builds one extra int volume the size of the input; negligible vs the
    #           data already in memory.
    flat_idx_swapped = np.rot90(
        np.transpose(np.arange(nii_data.size).reshape(nii_data.shape), new_axes),
        k=1,
        axes=rot_axes,
    )

    def _src_index(out_index: tuple) -> np.ndarray:
        # input (i, j, k) that maps to the given output voxel
        return np.array(np.unravel_index(int(flat_idx_swapped[out_index]), nii_data.shape), dtype=np.float64)

    origin_src = _src_index((0, 0, 0))
    index_matrix = np.zeros((3, 3), dtype=np.float64)
    for ax in range(3):
        if swapped_data.shape[ax] > 1:
            step = [0, 0, 0]
            step[ax] = 1
            index_matrix[:, ax] = _src_index(tuple(step)) - origin_src
        # axis of length 1: input coordinate is constant, column stays zero

    new_affine = affine.copy()
    new_affine[:3, :3] = affine[:3, :3] @ index_matrix
    new_affine[:3, 3] = affine[:3, :3] @ origin_src + affine[:3, 3]
    new_affine[3, :] = [0.0, 0.0, 0.0, 1.0]

    # extract filename prefix
    prefix = strip_nifti_ext(os.path.basename(nii_path))

    # save the swapped image, voxel values stored exactly
    swapped_filename = os.path.join(output_path, f"{prefix}_swapped_{source_view}_to_{target_view}.nii.gz")
    save_volume(swapped_data, new_affine, nii_img.header, swapped_filename)

    # debug logging
    logger.info(f"Input file: '{nii_path}' | Output path: '{output_path}'")
    logger.debug(f"Original shape: {nii_data.shape} | Swapped shape: {swapped_data.shape}")
    logger.info(f"View swapped from {source_view} to {target_view}")
    logger.info(f"Swapped NIfTI saved at: {swapped_filename}")

    return swapped_filename


def _find_boxes(
    mask_data: np.ndarray, voxel_size: tuple, volume_threshold: float, mask_value: int
) -> list[tuple[slice, ...]]:
    """Slices enclosing each connected component of ``mask_value`` whose volume is >= ``volume_threshold``."""
    labeled, _ = ndi.label(mask_data == mask_value)
    volumes = np.bincount(labeled.ravel())[1:] * np.prod(voxel_size)
    return [box for box, volume in zip(ndi.find_objects(labeled), volumes) if volume >= volume_threshold]


def extract_bounding_boxes(
    mask_path: str,
    output_path: str,
    voxel_size: Optional[tuple] = None,
    volume_threshold: float = 1000.0,
    mask_value: int = 1,
    debug: bool = False,
) -> str:
    """
    Extracts 3D bounding boxes from a segmentation mask by identifying connected
    components, filtering out small regions, and generating a bounding-box
    annotation volume. Saves:

        <PREFIX>_bounding_boxes.nii.gz

    .. note::
       - Connected components are detected from the input mask using the value
         specified in ``mask_value``.
       - Components with physical volume below ``volume_threshold`` (mm³)
         are discarded.
       - The output file contains a binary volume where each bounding box is
         filled with the value ``255``.
       - The output directory is created automatically if missing.

    :param mask_path:
        Path to the input 3D segmentation mask (``.nii.gz``). The mask must be
        a single-label or multi-label volume containing the target region.

    :param output_path:
        Directory where the bounding box annotation NIfTI file will be saved.

    :param voxel_size:
        Physical voxel dimensions in millimeters, given as ``(sx, sy, sz)``.
        Used to compute component volumes. If ``None`` (default), the voxel
        spacing stored in the file header is used.

    :param volume_threshold:
        Minimum physical volume (in mm³) required for a connected component
        to be considered valid.

    :param mask_value:
        Integer label in the mask corresponding to the region of interest.

    :param debug:
        If ``True``, prints detailed information about detected components,
        bounding box sizes, and final output path.

    :returns:
        Path to the saved bounding box NIfTI file.

    :raises FileNotFoundError:
        If the mask file does not exist.

    :raises ValueError:
        If the file is not a valid ``.nii.gz`` or is not a 3D NIfTI image.

    Example
    -------
    >>> from nidataset.volume import extract_bounding_boxes
    >>>
    >>> extract_bounding_boxes(
    ...     mask_path="dataset/masks/case_01_mask.nii.gz",
    ...     output_path="output/bounding_boxes/",
    ...     voxel_size=(3.0, 3.0, 3.0),
    ...     volume_threshold=1500.0,
    ...     mask_value=1,
    ...     debug=True
    ... )
    """

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # check if the input mask file exists and has a valid NIfTI extension
    validate_nifti_path(mask_path)

    # create output dir if it does not exists
    ensure_dir(output_path)

    # load the NIfTI mask file
    mask_img = nib.load(mask_path)
    mask_data = mask_img.get_fdata()

    # extract filename prefix
    prefix = strip_nifti_ext(os.path.basename(mask_path))

    if voxel_size is None:
        voxel_size = mask_img.header.get_zooms()[:3]
    bounding_boxes = _find_boxes(mask_data, voxel_size, volume_threshold, mask_value)

    # create an empty image for the bounding box annotation
    bounding_box_image = np.zeros_like(mask_data, dtype=np.uint8)

    # draw bounding boxes on the new image
    for bbox in bounding_boxes:
        bounding_box_image[bbox] = 255

    # save the bounding box NIfTI file
    bbox_nifti = nib.Nifti1Image(bounding_box_image, mask_img.affine)
    bbox_filename = os.path.join(output_path, f"{prefix}_bounding_boxes.nii.gz")
    nib.save(bbox_nifti, bbox_filename)

    # debug logging
    logger.info(
        f"Input file: '{mask_path}' | Output path: '{bbox_filename}' | "
        f"Total bounding boxes extracted: {len(bounding_boxes)}"
    )

    return bbox_filename


def extract_bounding_boxes_dataset(
    mask_folder: str,
    output_path: str,
    voxel_size: Optional[tuple] = None,
    volume_threshold: float = 1000.0,
    mask_value: int = 1,
    save_stats: bool = True,
    debug: bool = False,
) -> list:
    """
    Extracts 3D bounding boxes from all segmentation masks in a dataset folder and
    saves a NIfTI file for each case:

        <PREFIX>_bounding_boxes.nii.gz

    Optionally generates a CSV file reporting the number of bounding boxes per mask.

    .. note::
       - Only connected components larger than ``volume_threshold`` (mm³) are kept.
       - Bounding boxes are extracted from voxels equal to ``mask_value``.
       - Output directory is created if it does not exist.
       - If ``save_stats`` is True, a CSV file named ``bounding_boxes_stats.csv`` is saved.
       - Input masks must be 3D NIfTI images (``.nii.gz``).

    :param mask_folder:
        Path to the directory containing 3D segmentation masks (``.nii.gz`` files).

    :param output_path:
        Directory where bounding box NIfTI files (and statistics CSV, if enabled)
        will be saved.

    :param voxel_size:
        Physical voxel size in millimeters as ``(x, y, z)`` used to compute
        connected component volumes. If ``None`` (default), each file's own
        header spacing is used.

    :param volume_threshold:
        Minimum component volume (in mm³) required for a bounding box to be included.

    :param mask_value:
        Integer value inside the mask that represents the target region.

    :param save_stats:
        If ``True``, saves a CSV summarizing the number of bounding boxes per file.

    :param debug:
        If ``True``, prints internal diagnostic information and summaries.

    :returns:
        List of output file paths for all generated bounding box NIfTI files.

    :raises FileNotFoundError:
        If ``mask_folder`` does not exist or contains no ``.nii.gz`` files.

    Example
    -------
    >>> from nidataset.volume import extract_bounding_boxes_dataset
    >>>
    >>> extract_bounding_boxes_dataset(
    ...     mask_folder="dataset/CTA_masks/",
    ...     output_path="output/CTA_bounding_boxes/",
    ...     voxel_size=(3.0, 3.0, 3.0),
    ...     volume_threshold=1500.0,
    ...     mask_value=1,
    ...     save_stats=True,
    ...     debug=True
    ... )
    """

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # get all NIfTI mask files in the dataset folder (sorted)
    mask_files = list_nifti_files(mask_folder)

    # create output directory if it does not exist
    ensure_dir(output_path)

    # initialize statistics tracking
    stats = []
    total_bounding_boxes = 0
    output_files = []
    stats_file = os.path.join(output_path, "bounding_boxes_stats.csv") if save_stats else None

    # iterate over mask files with tqdm progress bar
    for mask_file in tqdm(mask_files, desc="Processing NIfTI mask files", unit="file"):
        # mask file path
        mask_path = os.path.join(mask_folder, mask_file)

        # extract bounding box count for statistics
        try:
            mask_img = nib.load(mask_path)
            mask_data = mask_img.get_fdata()
            zooms = mask_img.header.get_zooms()[:3] if voxel_size is None else voxel_size
            num_bboxes = len(_find_boxes(mask_data, zooms, volume_threshold, mask_value))

            total_bounding_boxes += num_bboxes
            if save_stats:
                stats.append([mask_file, num_bboxes])

        except Exception as e:
            tqdm.write(f"Error processing {mask_file} for statistical analysis: {e}")
            continue  # skip this file if an error occurs

        # call extract_bounding_boxes function (without modifications)
        result_path = extract_bounding_boxes(
            mask_path, output_path, voxel_size, volume_threshold, mask_value, debug=False
        )
        output_files.append(result_path)

    # save statistics if enabled
    if save_stats:
        with open(stats_file, mode="w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["FILENAME", "NUM_BOUNDING_BOXES"])
            writer.writerows(stats)
            writer.writerow(["TOTAL_BOUNDING_BOXES", total_bounding_boxes])

        logger.info(f"Bounding box statistics saved in: '{stats_file}'")

    # debug logging
    logger.info(f"Input folder: '{mask_folder}' | Output path: '{output_path}'")
    logger.debug(f"Total files processed: {len(mask_files)} | Total bounding boxes extracted: {total_bounding_boxes}")

    return output_files


def generate_brain_mask(
    nii_path: str, output_path: str, threshold: Optional[tuple] = None, closing_radius: int = 3, debug: bool = False
) -> str:
    """
    Generates a brain mask from a brain CTA scan in NIfTI format and saves the file as:

        <PREFIX>_mask.nii.gz

    .. note::
       - If ``threshold`` is None, Otsu's thresholding is used automatically.
       - The mask is refined via hole filling and morphological closing.
       - Only the largest connected component is kept (assumed to be the brain).
       - Output directory is created if it does not exist.
       - Input file must be a valid 3D NIfTI image.

    :param nii_path:
        Path to the input brain CTA file (``.nii.gz``).

    :param output_path:
        Directory where the brain mask NIfTI file will be saved.

    :param threshold:
        Tuple ``(low, high)`` defining the intensity range used for segmentation.
        If None, Otsu's method determines the threshold automatically.

    :param closing_radius:
        Radius (in voxels) used for morphological closing to smooth the mask.

    :param debug:
        If ``True``, prints diagnostic information about thresholds, data shapes,
        and saved file locations.

    :returns:
        Path to the saved brain mask NIfTI file.

    :raises FileNotFoundError:
        If the input NIfTI file does not exist.

    :raises ValueError:
        If the input file is not a 3D image, if the threshold tuple is invalid,
        or if thresholding leaves no foreground voxel.

    Example
    -------
    >>> from nidataset.volume import generate_brain_mask
    >>>
    >>> generate_brain_mask(
    ...     nii_path="dataset/CTA_raw/case_01.nii.gz",
    ...     output_path="output/CTA_brain_masks/",
    ...     threshold=None,
    ...     closing_radius=3,
    ...     debug=True
    ... )
    """

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # check if the input file exists and has a valid NIfTI extension
    validate_nifti_path(nii_path)

    # create output dir if it does not exists
    ensure_dir(output_path)

    # load the CTA NIfTI file
    nii_img = nib.load(nii_path)
    nii_data = nii_img.get_fdata()
    affine = nii_img.affine  # preserve transformation matrix

    # validate NIfTI data dimensions
    if nii_data.ndim != 3:
        raise ValueError(f"Error: expected a 3D NIfTI file. Got shape '{nii_data.shape}' instead.")

    # validate threshold dimensions
    if threshold is not None and len(threshold) != 2:
        raise ValueError(f"Error: expected two threshold values, but got shape {len(threshold)}")

    # automatically determine threshold using Otsu if none provided
    no_foreground = f"Error: thresholding left no foreground voxels in '{nii_path}'; cannot build a brain mask."
    if threshold is None:
        if not np.any(nii_data > 0):
            raise ValueError(no_foreground)
        otsu_thresh = threshold_otsu(nii_data[nii_data > 0])  # ignore background
        lower_bound = otsu_thresh * 0.5  # relax lower bound to capture soft tissue
        upper_bound = otsu_thresh * 2.0  # allow brighter regions
        logger.debug(
            f"Using Otsu's threshold: {otsu_thresh:.2f} | Adjusted range: ({lower_bound:.2f}, {upper_bound:.2f})"
        )
    else:
        lower_bound, upper_bound = threshold

    # apply thresholding to create an initial brain mask
    binary_mask = (nii_data >= lower_bound) & (nii_data <= upper_bound)

    # fill small holes inside the mask
    binary_mask_filled = ndi.binary_fill_holes(binary_mask)

    # apply morphological closing to refine the mask
    brain_mask = closing(binary_mask_filled, ball(closing_radius))

    # extract the largest connected component (assumed to be the brain)
    labeled_mask, num_components = ndi.label(brain_mask)
    if num_components == 0:
        raise ValueError(no_foreground)
    component_sizes = np.bincount(labeled_mask.ravel())
    largest_component_label = np.argmax(component_sizes[1:]) + 1  # ignore background label (0)
    brain_mask = labeled_mask == largest_component_label

    # convert mask to uint8 format (0 and 1)
    brain_mask = brain_mask.astype(np.uint8)

    # create new NIfTI image with the brain mask
    brain_mask_nifti = nib.Nifti1Image(brain_mask, affine)

    # extract filename prefix
    prefix = strip_nifti_ext(os.path.basename(nii_path))

    # save the new brain mask image
    mask_filename = os.path.join(output_path, f"{prefix}_mask.nii.gz")
    nib.save(brain_mask_nifti, mask_filename)

    # debug logging
    logger.info(f"Input file: '{nii_path}' | Output path: '{output_path}' | Brain mask saved at: {mask_filename}")

    return mask_filename


def generate_brain_mask_dataset(
    nii_folder: str, output_path: str, threshold: Optional[tuple] = None, closing_radius: int = 3, debug: bool = False
) -> list:
    """
    Generates brain masks for all brain CTA scans inside a dataset folder and
    saves each output as:

        <PREFIX>_mask.nii.gz

    .. note::
       - All ``.nii.gz`` files in the folder are processed.
       - Each scan is segmented using ``generate_brain_mask``.
       - If ``threshold`` is None, Otsu's thresholding is used per-volume.
       - Output directory is created if missing.
       - Input scans must be 3D NIfTI images.

    :param nii_folder:
        Path to the directory containing CTA volumes in ``.nii.gz`` format.

    :param output_path:
        Directory where generated brain masks will be saved.

    :param threshold:
        Tuple ``(low, high)`` specifying the intensity bounds for segmentation.
        If None, automatic Otsu thresholding is applied per scan.

    :param closing_radius:
        Radius used for morphological closing to refine segmentation.

    :param debug:
        If ``True``, prints summary information after processing the dataset.

    :returns:
        List of output file paths for all generated brain mask NIfTI files.

    :raises FileNotFoundError:
        If the folder does not exist or contains no ``.nii.gz`` files.

    Example
    -------
    >>> from nidataset.volume import generate_brain_mask_dataset
    >>>
    >>> generate_brain_mask_dataset(
    ...     nii_folder="dataset/CTA_raw/",
    ...     output_path="output/CTA_brain_masks/",
    ...     threshold=None,
    ...     closing_radius=3,
    ...     debug=True
    ... )
    """

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # get all NIfTI files in the dataset folder (sorted)
    nii_files = list_nifti_files(nii_folder)

    # create output directory if it does not exist
    ensure_dir(output_path)

    # iterate over NIfTI files with tqdm progress bar
    output_files = []
    for nii_file in tqdm(nii_files, desc="Processing Brain CTA files", unit="file"):
        # construct full file path
        nii_path = os.path.join(nii_folder, nii_file)

        # call generate_brain_mask function
        result_path = generate_brain_mask(nii_path, output_path, threshold, closing_radius, debug=debug)
        output_files.append(result_path)

    # debug logging
    logger.info(f"Input folder: '{nii_folder}' | Output path: '{output_path}'")
    logger.debug(f"Total brain masks generated: {len(nii_files)}")

    return output_files


def crop_and_pad(nii_path: str, output_path: str, target_shape: tuple = (128, 128, 128), debug: bool = False) -> str:
    """
    Finds the minimum bounding box around a CTA scan, crops the volume, pads it
    to a fixed target size, and preserves spatial orientation. Saves the result as:

        <PREFIX>_cropped_padded.nii.gz

    .. note::
       - Automatically identifies the non-zero bounding box of the volume.
       - Applies centered cropping if the scan exceeds the target size.
       - Applies symmetric padding when the scan is smaller than the target size.
       - Affine and header information are updated to maintain correct orientation.
       - Voxel values and on-disk dtype are preserved exactly.
       - Input scans must be 3D NIfTI images.

    :param nii_path:
        Path to the input CTA volume in ``.nii.gz`` format.

    :param output_path:
        Directory where the cropped and padded scan will be saved.

    :param target_shape:
        Desired output shape ``(X, Y, Z)`` after cropping/padding.

    :param debug:
        If ``True``, prints detailed shape information and the output file path.

    :returns:
        Path to the saved cropped and padded NIfTI file.

    :raises FileNotFoundError:
        If the input file does not exist.

    :raises ValueError:
        If the file is not 3D or contains invalid dimensions.

    Example
    -------
    >>> from nidataset.volume import crop_and_pad
    >>>
    >>> crop_and_pad(
    ...     nii_path="dataset/CTA_raw/case_01.nii.gz",
    ...     output_path="output/CTA_cropped/",
    ...     target_shape=(128, 128, 128),
    ...     debug=True
    ... )
    """

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # check if the input file exists and has a valid NIfTI extension
    validate_nifti_path(nii_path)

    # create output dir if it does not exists
    ensure_dir(output_path)

    # load the CTA NIfTI file, keeping the on-disk dtype
    nii_img, nii_data = load_volume(nii_path)
    affine = nii_img.affine.copy()  # preserve original transformation matrix

    # validate NIfTI data dimensions
    if nii_data.ndim != 3:
        raise ValueError(f"Error: Expected a 3D NIfTI file. Got shape '{nii_data.shape}' instead.")

    # validate target shape dimensions
    if len(target_shape) != 3:
        raise ValueError(f"Error: Expected a 3D target shape, but got shape {len(target_shape)}")

    # find the bounding box of nonzero voxels
    coords = np.argwhere(nii_data > 0)
    if coords.size == 0:
        raise ValueError(
            f"Error: the input volume '{nii_path}' has no positive voxels; cannot compute a bounding box for cropping."
        )
    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0)

    # crop the image to the bounding box
    cropped_data = nii_data[
        min_coords[0] : max_coords[0] + 1, min_coords[1] : max_coords[1] + 1, min_coords[2] : max_coords[2] + 1
    ]

    # get the new cropped shape
    cropped_shape = cropped_data.shape

    # calculate the padding required to reach the target shape
    pad_x = max(0, target_shape[0] - cropped_shape[0])
    pad_y = max(0, target_shape[1] - cropped_shape[1])
    pad_z = max(0, target_shape[2] - cropped_shape[2])

    # calculate how much to crop if the volume is too large
    crop_x = max(0, cropped_shape[0] - target_shape[0])
    crop_y = max(0, cropped_shape[1] - target_shape[1])
    crop_z = max(0, cropped_shape[2] - target_shape[2])

    # split each crop into before/after amounts; the extra voxel for an odd crop
    # is removed from the 'after' side so the result matches target_shape exactly
    crop_before = np.array([crop_x // 2, crop_y // 2, crop_z // 2])
    crop_after = np.array([crop_x - crop_before[0], crop_y - crop_before[1], crop_z - crop_before[2]])

    # apply centered cropping deterministically (handles odd crops and crop==1)
    cropped_data = cropped_data[
        crop_before[0] : cropped_shape[0] - crop_after[0],
        crop_before[1] : cropped_shape[1] - crop_after[1],
        crop_before[2] : cropped_shape[2] - crop_after[2],
    ]

    # apply padding if needed
    pad_width = ((pad_x // 2, pad_x - pad_x // 2), (pad_y // 2, pad_y - pad_y // 2), (pad_z // 2, pad_z - pad_z // 2))
    padded_data = np.pad(cropped_data, pad_width, mode="constant", constant_values=0)

    # adjust the affine matrix to maintain spatial alignment.
    # the first retained data voxel sits at (bounding-box min + centered-crop
    # offset) in the original grid, and is shifted by the leading pad in the output
    pad_offset = np.array([pad_width[0][0], pad_width[1][0], pad_width[2][0]])
    crop_offset = np.array([min_coords[0], min_coords[1], min_coords[2]]) + crop_before

    # adjust affine transformation: shift back by cropping, then by padding
    new_affine = affine.copy()
    new_affine[:3, 3] += np.dot(new_affine[:3, :3], crop_offset - pad_offset)

    # store the new affine in both qform and sform
    header = nii_img.header.copy()
    header.set_qform(new_affine)
    header.set_sform(new_affine)

    # extract filename prefix
    prefix = strip_nifti_ext(os.path.basename(nii_path))

    # save the processed image, voxel values stored exactly
    processed_filename = os.path.join(output_path, f"{prefix}_cropped_padded.nii.gz")
    save_volume(padded_data, new_affine, header, processed_filename)

    # debug logging
    logger.info(f"Input File: '{nii_path}' | Output Path: '{output_path}'")
    logger.debug(
        f"Original Shape: {nii_data.shape} | Cropped Shape: {cropped_shape} | Final Shape: {padded_data.shape}"
    )
    logger.info(f"Processed CTA Saved at: {processed_filename}")

    return processed_filename


def crop_and_pad_dataset(
    nii_folder: str, output_path: str, target_shape: tuple = (128, 128, 128), save_stats: bool = False
) -> list:
    """
    Processes all CTA scans inside a dataset folder, applies ``crop_and_pad`` to each
    volume, and saves every output as:

        <PREFIX>_cropped_padded.nii.gz

    .. note::
       - All ``.nii.gz`` files inside the folder are processed.
       - Each scan is cropped to its non-zero bounding box and padded/cropped to ``target_shape``.
       - Output directory is created automatically if missing.
       - Optionally saves a CSV file with original and final shapes.
       - Input scans must be 3D NIfTI images.

    :param nii_folder:
        Path to the directory containing CTA volumes in ``.nii.gz`` format.

    :param output_path:
        Directory where the cropped and padded scans will be saved.

    :param target_shape:
        Desired output shape ``(X, Y, Z)`` applied uniformly to all scans.

    :param save_stats:
        If ``True``, saves a ``crop_pad_stats.csv`` file containing
        ``FILENAME``, ``ORIGINAL_SHAPE``, and ``FINAL_SHAPE``.

    :returns:
        List of output file paths for all generated cropped and padded NIfTI files.

    :raises FileNotFoundError:
        If the folder does not exist or contains no ``.nii.gz`` files.

    Example
    -------
    >>> from nidataset.volume import crop_and_pad_dataset
    >>>
    >>> crop_and_pad_dataset(
    ...     nii_folder="dataset/CTA_raw/",
    ...     output_path="output/CTA_cropped_padded/",
    ...     target_shape=(128, 128, 128),
    ...     save_stats=True
    ... )
    """

    # get all NIfTI files in the dataset folder (sorted)
    nii_files = list_nifti_files(nii_folder)

    # create output directory if it does not exist
    ensure_dir(output_path)

    # initialize statistics tracking
    stats = []
    output_files = []
    stats_file = os.path.join(output_path, "crop_pad_stats.csv") if save_stats else None

    # iterate over nii.gz files with tqdm progress bar
    for nii_file in tqdm(nii_files, desc="Processing NIfTI files", unit="file"):
        # nii.gz file path
        nii_path = os.path.join(nii_folder, nii_file)

        # extract the filename prefix (case ID)
        prefix = strip_nifti_ext(os.path.basename(nii_path))

        # update tqdm description with the current file prefix
        tqdm.write(f"Processing: {prefix}")

        # get the original shape for statistics
        try:
            nii_img = nib.load(nii_path)
            nii_data = nii_img.get_fdata()
            original_shape = nii_data.shape
        except Exception as e:
            tqdm.write(f"Error processing {nii_file}: {e}")
            continue  # skip this file if an error occurs

        # call crop_and_pad function
        result_path = crop_and_pad(nii_path, output_path, target_shape, debug=False)
        output_files.append(result_path)

        # get the final shape for statistics
        processed_filename = os.path.join(output_path, f"{prefix}_cropped_padded.nii.gz")
        try:
            processed_img = nib.load(processed_filename)
            processed_data = processed_img.get_fdata()
            final_shape = processed_data.shape
        except Exception as e:
            tqdm.write(f"Error loading processed file {processed_filename}: {e}")
            continue  # skip this file if an error occurs

        # store statistics
        if save_stats:
            stats.append([nii_file, original_shape, final_shape])

    # save statistics if enabled
    if save_stats:
        with open(stats_file, mode="w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["FILENAME", "ORIGINAL_SHAPE", "FINAL_SHAPE"])
            writer.writerows(stats)

        logger.info(f"Crop and pad statistics saved in: '{stats_file}'")

    return output_files


def generate_heatmap_volume(
    nii_folder: str,
    output_path: str,
    output_filename: str = "heatmap_volume.nii.gz",
    use_mean: bool = True,
    clip_to_input_range: bool = True,
    normalize: bool = False,
    debug: bool = False,
) -> str:
    """
    Generates a synthetic heatmap volume by averaging or summing all NIfTI files in a folder.
    The resulting volume represents the spatial probability/density across all inputs.
    Saves:

        <output_filename> (default: heatmap_volume.nii.gz)

    .. note::
       - All input volumes must have the same shape and spatial orientation.
       - Values are averaged (default) or summed voxel-wise across all volumes.
       - When using mean, output represents probability/frequency of occurrence.
       - Output can be clipped to the original intensity range of input files.
       - Optionally normalizes the output to [0, 1] range.
       - Useful for creating probability maps, annotation overlays, or heat maps.
       - Output directory is created if it does not exist.
       - The affine matrix from the first file is used for the output; a warning
         is logged for files whose affine differs from it.

    :param nii_folder:
        Path to the directory containing input NIfTI files (``.nii.gz``).

    :param output_path:
        Directory where the heatmap volume will be saved.

    :param output_filename:
        Name of the output heatmap file (default: ``"heatmap_volume.nii.gz"``).

    :param use_mean:
        If ``True`` (default), computes the mean across volumes, resulting in a
        probability/density map. If ``False``, sums all volumes instead.

    :param clip_to_input_range:
        If ``True``, clips the output values to match the min/max range found
        across all input files. If ``False``, allows values to accumulate beyond
        the original range.

    :param normalize:
        If ``True``, normalizes the output to [0, 1] range after mean/sum.
        Applied after clipping if both are enabled.

    :param debug:
        If ``True``, prints detailed information about input files, value ranges,
        and output statistics.

    :returns:
        Path to the saved heatmap NIfTI file.

    :raises FileNotFoundError:
        If the folder does not exist or contains no ``.nii.gz`` files.

    :raises ValueError:
        If input volumes have mismatched shapes or if files cannot be loaded.

    Example
    -------
    >>> from nidataset.volume import generate_heatmap_volume
    >>>
    >>> # Generate a probability heatmap from multiple brain masks (mean)
    >>> generate_heatmap_volume(
    ...     nii_folder="dataset/brain_masks/",
    ...     output_path="output/heatmaps/",
    ...     output_filename="brain_probability_map.nii.gz",
    ...     use_mean=True,
    ...     clip_to_input_range=True,
    ...     normalize=False,
    ...     debug=True
    ... )
    >>>
    >>> # Generate a cumulative heatmap from bounding box annotations (sum)
    >>> generate_heatmap_volume(
    ...     nii_folder="output/bounding_boxes/",
    ...     output_path="output/heatmaps/",
    ...     output_filename="bbox_density_map.nii.gz",
    ...     use_mean=False,
    ...     clip_to_input_range=False,
    ...     normalize=False,
    ...     debug=True
    ... )
    """

    if debug:
        logging.basicConfig(level=logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # get all NIfTI files in the folder (sorted)
    nii_files = list_nifti_files(nii_folder)

    # create output directory if it does not exist
    ensure_dir(output_path)

    # initialize variables for accumulation
    accumulated_volume = None
    reference_affine = None
    reference_header = None
    reference_shape = None
    global_min = np.inf
    global_max = -np.inf

    # iterate over all NIfTI files with progress bar
    for idx, nii_file in enumerate(tqdm(nii_files, desc="Loading and accumulating volumes", unit="file")):
        # construct full file path
        nii_path = os.path.join(nii_folder, nii_file)

        try:
            # load the NIfTI file
            nii_img = nib.load(nii_path)
            nii_data = nii_img.get_fdata()

            # validate dimensions (must be 3D)
            if nii_data.ndim != 3:
                raise ValueError(f"Error: expected a 3D NIfTI file. File '{nii_file}' has shape {nii_data.shape}.")

            # initialize accumulation volume with the first file
            if accumulated_volume is None:
                accumulated_volume = np.zeros_like(nii_data, dtype=np.float64)
                reference_affine = nii_img.affine.copy()
                reference_header = nii_img.header.copy()
                reference_shape = nii_data.shape

                logger.debug(f"Reference volume: '{nii_file}' | Reference shape: {reference_shape}")

            # check shape consistency
            if nii_data.shape != reference_shape:
                raise ValueError(
                    f"Error: shape mismatch. Expected {reference_shape}, "
                    f"but file '{nii_file}' has shape {nii_data.shape}."
                )

            warn_if_affine_differs(reference_affine, nii_img.affine, nii_files[0], nii_file)

            # accumulate the volume
            accumulated_volume += nii_data

            # track global min and max for clipping
            if clip_to_input_range:
                file_min = np.min(nii_data)
                file_max = np.max(nii_data)
                global_min = min(global_min, file_min)
                global_max = max(global_max, file_max)

                logger.debug(f"File {idx + 1}/{len(nii_files)}: '{nii_file}' | Range: [{file_min:.2f}, {file_max:.2f}]")

        except Exception as e:
            tqdm.write(f"Error processing file '{nii_file}': {e}")
            raise ValueError(f"Failed to process file '{nii_file}': {e}") from e

    # count total files processed
    num_files = len(nii_files)

    # apply mean or keep sum
    if use_mean:
        logger.debug(f"Computing mean across {num_files} volumes...")
        accumulated_volume = accumulated_volume / num_files
    else:
        logger.debug(f"Using sum of {num_files} volumes...")

    # apply clipping if requested
    if clip_to_input_range:
        logger.debug(f"Clipping output to input range: [{global_min:.2f}, {global_max:.2f}]")
        accumulated_volume = np.clip(accumulated_volume, global_min, global_max)

    # apply normalization if requested
    if normalize:
        min_val = np.min(accumulated_volume)
        max_val = np.max(accumulated_volume)
        if max_val > min_val:  # avoid division by zero
            accumulated_volume = (accumulated_volume - min_val) / (max_val - min_val)
            logger.debug("Normalized output to [0, 1] range")
        else:
            logger.debug("Skipping normalization (volume is constant)")

    # create new NIfTI image with the accumulated heatmap
    heatmap_img = nib.Nifti1Image(accumulated_volume.astype(np.float32), reference_affine, header=reference_header)

    # update header with correct data type
    new_header = reference_header.copy()
    new_header.set_data_dtype(np.float32)
    heatmap_img = nib.Nifti1Image(accumulated_volume.astype(np.float32), reference_affine, header=new_header)

    # save the heatmap volume
    output_file = os.path.join(output_path, output_filename)
    nib.save(heatmap_img, output_file)

    # debug logging
    logger.info("Heatmap generation complete:")
    logger.info(f"  Input folder: '{nii_folder}'")
    logger.info(f"  Output file: '{output_file}'")
    logger.info(f"  Total files processed: {len(nii_files)}")
    logger.debug(f"  Aggregation method: {'Mean' if use_mean else 'Sum'}")
    logger.debug(f"  Output shape: {accumulated_volume.shape}")
    logger.debug(f"  Output value range: [{np.min(accumulated_volume):.2f}, {np.max(accumulated_volume):.2f}]")
    logger.debug(f"  Clipping enabled: {clip_to_input_range}")
    logger.debug(f"  Normalization enabled: {normalize}")

    return output_file


def apply_mask(nii_path: str, mask_path: str, output_path: str, outside_value: float = 0.0, debug: bool = False) -> str:
    """
    Keeps the voxels of a volume where the mask is positive and sets all the others
    to ``outside_value``. Saves:

        <PREFIX>_masked.nii.gz

    The input dtype is kept when ``outside_value`` fits in it, otherwise it is promoted.

    :param nii_path:
        Path to the input 3D NIfTI file.

    :param mask_path:
        Path to the 3D mask, with the same shape as the volume. Voxels ``> 0`` are kept.

    :param output_path:
        Directory where the masked volume will be saved.

    :param outside_value:
        Value written outside the mask.

    :param debug:
        If ``True``, logs the output path.

    :returns:
        Path to the saved masked NIfTI file.

    :raises FileNotFoundError:
        If an input file does not exist.

    :raises ValueError:
        If the volume is not 3D or the mask shape differs from the volume shape.

    Example
    -------
    >>> from nidataset.volume import apply_mask
    >>> apply_mask("scan.nii.gz", "scan_mask.nii.gz", "out/", outside_value=-1000)
    """
    img, data = load_volume(nii_path)
    mask_img, mask = load_volume(mask_path)
    if data.ndim != 3:
        raise ValueError(f"Error: expected a 3D NIfTI file. Got shape '{data.shape}' instead.")
    if data.shape != mask.shape:
        raise ValueError(f"Shape mismatch: volume {data.shape} vs mask {mask.shape}.")
    warn_if_affine_differs(img.affine, mask_img.affine, nii_path, mask_path)
    ensure_dir(output_path)

    dtype = data.dtype
    if np.issubdtype(dtype, np.integer):
        if not float(outside_value).is_integer():
            dtype = np.result_type(dtype, np.float32)
        elif not np.iinfo(dtype).min <= outside_value <= np.iinfo(dtype).max:
            dtype = np.result_type(dtype, np.min_scalar_type(int(outside_value)))
    masked = data.astype(dtype)  # astype copies
    masked[~(mask > 0)] = outside_value

    out_file = os.path.join(output_path, f"{strip_nifti_ext(os.path.basename(nii_path))}_masked.nii.gz")
    save_volume(masked, img.affine, img.header, out_file)
    if debug:
        logger.info("Masked volume saved at: '%s'", out_file)
    return out_file


def apply_mask_dataset(
    nii_folder: str, mask_folder: str, output_path: str, outside_value: float = 0.0, debug: bool = False
) -> list[str]:
    """
    Applies :func:`apply_mask` to every NIfTI file in ``nii_folder``. The mask of each
    scan is the file in ``mask_folder`` with the same name or named
    ``<PREFIX>_mask.nii.gz``; scans without a mask are skipped with a warning.

    :param nii_folder:    Folder with the input volumes.
    :param mask_folder:   Folder with the masks.
    :param output_path:   Output directory.
    :param outside_value: Value written outside the mask.
    :param debug:         If ``True``, logs details.

    :returns: List of output file paths.

    :raises FileNotFoundError: If a folder does not exist or ``nii_folder`` has no NIfTI files.

    Example
    -------
    >>> from nidataset.volume import apply_mask_dataset
    >>> apply_mask_dataset("scans/", "masks/", "out/")
    """
    if not os.path.isdir(mask_folder):
        raise FileNotFoundError(f"Error: the folder '{mask_folder}' does not exist.")

    def _apply(nii_path: str, out_dir: str, debug: bool = False) -> str:
        name = os.path.basename(nii_path)
        mask_path = find_mask(mask_folder, name)
        if mask_path is None:
            raise FileNotFoundError(f"no matching mask in '{mask_folder}', skipping.")
        return apply_mask(nii_path, mask_path, out_dir, outside_value=outside_value, debug=debug)

    return run_nifti_dataset(_apply, nii_folder, output_path, desc="Applying masks", debug=debug)


def remap_labels(
    nii_path: str, output_path: str, mapping: Optional[dict] = None, binarize: bool = False, debug: bool = False
) -> str:
    """
    Changes the label values of a segmentation volume. Saves:

        <PREFIX>_remapped.nii.gz

    All replacements of ``mapping`` happen at once, so ``{1: 2, 2: 1}`` swaps the two
    labels. Labels not listed are left unchanged. The output uses the smallest integer
    dtype that holds the result.

    :param nii_path:
        Path to the input 3D label volume.

    :param output_path:
        Directory where the remapped volume will be saved.

    :param mapping:
        ``{old: new}`` label values. Numeric strings are accepted (JSON keys).

    :param binarize:
        If ``True``, sets every value ``> 0`` to ``1`` (after ``mapping``) and the rest to ``0``.

    :param debug:
        If ``True``, logs the output path.

    :returns:
        Path to the saved NIfTI file.

    :raises FileNotFoundError:
        If the input file does not exist.

    :raises ValueError:
        If neither ``mapping`` nor ``binarize`` is given, the volume is not 3D, or the
        volume or ``mapping`` contain non-integer values.

    Example
    -------
    >>> from nidataset.volume import remap_labels
    >>> remap_labels("seg.nii.gz", "out/", mapping={1: 2, 2: 1})
    >>> remap_labels("seg.nii.gz", "out/", binarize=True)
    """
    if not mapping and not binarize:
        raise ValueError("Error: provide a mapping, binarize=True, or both.")
    pairs = [(float(old), float(new)) for old, new in (mapping or {}).items()]
    if not all(value.is_integer() for pair in pairs for value in pair):
        raise ValueError(f"Error: mapping labels must be integers. Got {mapping}.")

    img, data = load_volume(nii_path)
    if data.ndim != 3:
        raise ValueError(f"Error: expected a 3D NIfTI file. Got shape '{data.shape}' instead.")
    if not np.all(np.mod(data, 1) == 0):
        raise ValueError(f"Error: '{nii_path}' has non-integer values; it is not a label volume.")
    ensure_dir(output_path)

    remapped = data.astype(np.int64)
    for old, new in pairs:
        remapped[data == old] = int(new)  # compare with the original: replacements are simultaneous
    if binarize:
        remapped = (remapped > 0).astype(np.uint8)
    dtype = np.result_type(np.min_scalar_type(int(remapped.min())), np.min_scalar_type(int(remapped.max())))

    out_file = os.path.join(output_path, f"{strip_nifti_ext(os.path.basename(nii_path))}_remapped.nii.gz")
    save_volume(remapped.astype(dtype), img.affine, img.header, out_file)
    if debug:
        logger.info("Remapped volume saved at: '%s'", out_file)
    return out_file


def remap_labels_dataset(
    nii_folder: str, output_path: str, mapping: Optional[dict] = None, binarize: bool = False, debug: bool = False
) -> list[str]:
    """
    Applies :func:`remap_labels` to every NIfTI file in ``nii_folder``.

    :returns: List of output file paths.

    :raises ValueError: If neither ``mapping`` nor ``binarize`` is given.

    Example
    -------
    >>> from nidataset.volume import remap_labels_dataset
    >>> remap_labels_dataset("segs/", "out/", mapping={2: 1})
    """
    if not mapping and not binarize:
        raise ValueError("Error: provide a mapping, binarize=True, or both.")
    return run_nifti_dataset(
        remap_labels,
        nii_folder,
        output_path,
        desc="Remapping labels",
        debug=debug,
        mapping=mapping,
        binarize=binarize,
    )
