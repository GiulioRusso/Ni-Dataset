"""
Shared helpers for nidataset modules.

Provides common validation, file discovery, and directory creation utilities
to eliminate duplicated boilerplate across the package.
"""

import functools
import inspect
import json
import logging
import os
from typing import Any, Callable, Optional

import nibabel as nib
import numpy as np

logger = logging.getLogger("nidataset")

# Valid NIfTI extensions
NIFTI_EXTENSIONS = (".nii.gz", ".nii")


def is_nifti(path: str) -> bool:
    """Check whether a file path has a valid NIfTI extension."""
    return path.endswith(".nii.gz") or path.endswith(".nii")


def strip_nifti_ext(filename: str) -> str:
    """Remove the NIfTI extension (.nii.gz or .nii) from a filename."""
    if filename.endswith(".nii.gz"):
        return filename[:-7]
    if filename.endswith(".nii"):
        return filename[:-4]
    return filename


def validate_nifti_path(nii_path: str) -> None:
    """
    Validate that a NIfTI file exists and has a valid extension.

    :raises FileNotFoundError: If the file does not exist.
    :raises ValueError: If the file does not have a .nii.gz or .nii extension.
    """
    if not os.path.isfile(nii_path):
        raise FileNotFoundError(f"Error: the input file '{nii_path}' does not exist.")
    if not is_nifti(nii_path):
        raise ValueError(f"Error: invalid file format. Expected a '.nii.gz' or '.nii' file. Got '{nii_path}' instead.")


def list_nifti_files(folder: str) -> list[str]:
    """
    Return a sorted list of NIfTI filenames inside *folder*.

    :raises FileNotFoundError: If the folder does not exist or contains no NIfTI files.
    """
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Error: the folder '{folder}' does not exist.")
    nii_files = sorted(f for f in os.listdir(folder) if is_nifti(f) and not f.startswith("._"))
    if not nii_files:
        raise FileNotFoundError(f"Error: no NIfTI files found in '{folder}'.")
    return nii_files


def ensure_dir(path: str) -> None:
    """Create directory (and parents) if it does not already exist."""
    os.makedirs(path, exist_ok=True)


def run_folder(folder: str, per_file: Callable[[str], Any], desc: str) -> list:
    """
    Call ``per_file(path)`` for every NIfTI in *folder* (sorted), the shared loop of folder inputs.

    A file that raises is logged and skipped. ``None`` means *per_file* skipped it on purpose
    (e.g. no matching mask) and is left out of the result.

    :raises FileNotFoundError: If the folder does not exist or has no NIfTI files.
    :raises Exception: The first error, if at least one file raised and none succeeded.
    """
    from tqdm import tqdm  # local import: keeps import-time deps minimal

    results: list = []
    errors: list[Exception] = []
    for name in tqdm(list_nifti_files(folder), desc=desc, unit="file"):
        try:
            result = per_file(os.path.join(folder, name))
        except Exception as e:
            errors.append(e)
            logger.warning("Error processing %s: %s", name, e)
            continue
        if result is not None:
            results.append(result)
    if errors and not results:
        raise errors[0]  # most likely a wrong argument: don't hide it behind warnings
    return results


def folder_input(desc: str) -> Callable:
    """
    Let a ``func(path, ...)`` also take a folder as ``path``: it runs on every NIfTI in it
    with the other arguments unchanged and returns the list of results.
    """

    def decorate(func: Callable) -> Callable:
        first = next(iter(inspect.signature(func).parameters))

        @functools.wraps(func)  # inspect.signature still reports func's parameters
        def wrapper(*args, **kwargs):
            path = args[0] if args else kwargs.get(first)
            if path is None or not os.path.isdir(path):
                return func(*args, **kwargs)

            def one(file_path: str):
                if args:
                    return func(file_path, *args[1:], **kwargs)
                return func(**{**kwargs, first: file_path})

            return run_folder(path, one, desc)

        return wrapper

    return decorate


def validate_saving_mode(saving_mode: str, other: str) -> None:
    """:raises ValueError: If *saving_mode* is neither ``"case"`` nor *other*."""
    if saving_mode not in ("case", other):
        raise ValueError(f"Error: saving_mode must be either 'case' or '{other}'. Got '{saving_mode}' instead.")


def validate_view(view: str) -> None:
    """
    Validate an anatomical view string.

    :raises ValueError: If view is not 'axial', 'coronal', or 'sagittal'.
    """
    valid_views = {"axial", "coronal", "sagittal"}
    if view not in valid_views:
        raise ValueError(f"Error: view must be one of {valid_views}. Got '{view}' instead.")


def load_mapping(path: str) -> dict:
    """
    Load a ``.json`` (stdlib) or ``.yaml`` / ``.yml`` (needs PyYAML) file whose root is a mapping.

    An empty file loads as ``{}``.

    :raises FileNotFoundError: If *path* does not exist.
    :raises ImportError:       If a YAML file is given but PyYAML is missing.
    :raises ValueError:        On an unsupported extension or a non-mapping root.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: '{path}'")
    ext = os.path.splitext(path)[1].lower()
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if ext in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:  # ponytail: yaml is optional, JSON works dep-free
            raise ImportError(
                "YAML config requires the optional 'pyyaml' package. "
                "Install it (`pip install 'nidataset[yaml]'`) or use a .json config instead."
            ) from exc
        data = yaml.safe_load(text) or {}
    elif ext == ".json":
        data = json.loads(text) if text.strip() else {}
    else:
        raise ValueError(f"Unsupported config extension '{ext}'. Use .json, .yaml or .yml.")
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping, got {type(data).__name__}.")
    return data


def load_volume(nii_path: str) -> tuple[nib.Nifti1Image, np.ndarray]:
    """
    Validate and load a NIfTI file, keeping the on-disk dtype.

    ``get_fdata()`` always returns float64; writing that back under an integer header
    makes nibabel rescale the values, so label 1 comes back as 0.996. Use this wherever
    voxels are moved rather than computed.
    """
    validate_nifti_path(nii_path)
    img = nib.load(nii_path)
    return img, np.asarray(img.dataobj)


def save_volume(data: np.ndarray, affine: np.ndarray, header, out_file: str) -> str:
    """
    Save *data* with the header's dtype set to match the array, so values are stored exactly.

    bool is stored as uint8, and int64/uint64 as int32 when the values fit (else float64):
    NIfTI tools handle 64-bit integers poorly.
    """
    data = np.asarray(data)
    if data.dtype == bool:
        data = data.astype(np.uint8)
    elif data.dtype in (np.int64, np.uint64):
        info = np.iinfo(np.int32)
        fits = data.size == 0 or (data.min() >= info.min and data.max() <= info.max)
        data = data.astype(np.int32 if fits else np.float64)
    header = header.copy() if header is not None else nib.Nifti1Header()
    header.set_data_dtype(data.dtype)
    header.set_slope_inter(1, 0)
    nib.save(nib.Nifti1Image(data, affine, header=header), out_file)
    return out_file


def warn_if_not_xyz(affine: np.ndarray, nii_path: str) -> None:
    """
    Warn when array axes are not ordered (left-right, front-back, up-down).

    View names map to fixed array axes (axial=2, coronal=1, sagittal=0). It is a warning,
    not an error, because ``swap_nifti_views`` produces such volumes on purpose.
    """
    codes = nib.aff2axcodes(affine)
    order = [next((i for i, pair in enumerate(("LR", "PA", "IS")) if c in pair), None) if c else None for c in codes]
    if order != [0, 1, 2]:
        name = "".join(c or "?" for c in codes)
        logger.warning(
            "'%s' has orientation %s: view names refer to array axes, so 'axial' is not anatomically axial here. "
            "Run reorient() (`nii reorient`) first.",
            nii_path,
            name,
        )


def warn_if_affine_differs(affine_a: np.ndarray, affine_b: np.ndarray, name_a: str, name_b: str) -> None:
    """Warn when two volumes sharing a voxel grid sit at different places in world space."""
    if not np.allclose(affine_a, affine_b, atol=1e-3):
        logger.warning("'%s' and '%s' have different affines; voxels are compared by index only.", name_a, name_b)


def find_mask(mask_folder: str, nii_file: str, same_name: bool = True) -> Optional[str]:
    """
    Mask of *nii_file*: same filename, else ``<PREFIX>_mask.nii.gz``, else ``<PREFIX>/<PREFIX>_mask.nii.gz``.

    ``same_name=False`` skips the first one, for callers where it could be the scan itself.
    """
    prefix = strip_nifti_ext(nii_file)
    mask_name = f"{prefix}_mask.nii.gz"
    names = ([nii_file] if same_name else []) + [mask_name, os.path.join(prefix, mask_name)]
    for name in names:
        path = os.path.join(mask_folder, name)
        if os.path.isfile(path):
            return path
    return None
