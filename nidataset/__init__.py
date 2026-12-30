# nidataset/__init__.py

# Subpackages exposed as ``nid.qc`` (quality control) and ``nid.pipeline`` (config-driven runs).
from . import pipeline, qc
from ._version import __version__
from .analysis import (
    compare_volumes,
    compute_volume_statistics,
    split_dataset,
)
from .draw import draw_2D_annotations, draw_3D_boxes, from_2D_to_3D_coords
from .pipeline import run_pipeline
from .preprocessing import (
    mip,
    register_annotation,
    register_CTA,
    register_mask,
    resample_to_spacing,
    resampling,
    skull_CTA,
)
from .slices import extract_annotations, extract_slices
from .spatial import (
    crop_to_content,
    crop_volume,
    flip_volume,
    reorient,
    rotate_volume,
)
from .transforms import (
    CT_WINDOW_PRESETS,
    apply_transform,
    dicom_to_nifti,
    intensity_normalization,
    list_dicom_series,
    nifti_to_dicom,
    nifti_to_numpy,
    numpy_to_nifti,
    resample_to_reference,
    rescale_intensity,
    windowing,
)
from .utility import dataset_annotations_info, dataset_images_info, volume_info
from .visualization import create_slice_montage, overlay_mask_on_volume
from .volume import (
    apply_mask,
    crop_and_pad,
    extract_bounding_boxes,
    generate_brain_mask,
    generate_heatmap_volume,
    remap_labels,
    swap_nifti_views,
)

__all__ = [
    "CT_WINDOW_PRESETS",
    "__version__",
    "apply_mask",
    "apply_transform",
    "compare_volumes",
    "compute_volume_statistics",
    "create_slice_montage",
    "crop_and_pad",
    "crop_to_content",
    "crop_volume",
    "dataset_annotations_info",
    "dataset_images_info",
    "dicom_to_nifti",
    "draw_2D_annotations",
    "draw_3D_boxes",
    "extract_annotations",
    "extract_bounding_boxes",
    "extract_slices",
    "flip_volume",
    "from_2D_to_3D_coords",
    "generate_brain_mask",
    "generate_heatmap_volume",
    "intensity_normalization",
    "list_dicom_series",
    "mip",
    "nifti_to_dicom",
    "nifti_to_numpy",
    "numpy_to_nifti",
    "overlay_mask_on_volume",
    "pipeline",
    "qc",
    "register_CTA",
    "register_annotation",
    "register_mask",
    "remap_labels",
    "reorient",
    "resample_to_reference",
    "resample_to_spacing",
    "resampling",
    "rescale_intensity",
    "rotate_volume",
    "run_pipeline",
    "skull_CTA",
    "split_dataset",
    "swap_nifti_views",
    "volume_info",
    "windowing",
]
