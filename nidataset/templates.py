"""Bundled MNI152 template (ICBM 2009c Nonlinear Asymmetric, 1 mm, brain only).

Both constants are absolute paths to .nii.gz files. The image is a T1-weighted
MRI: when registering another contrast (e.g. CT) to it, use a multi-modal
metric such as mutual information.

The files are not covered by the nidataset MIT licence: see
``data/LICENSE-MNI152.txt`` for the McGill copyright notice. Please cite Fonov
et al. (NeuroImage 2011 and 2009, references in that file) if you use them.
"""

import os

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

MNI152_BRAIN = os.path.join(_DATA, "mni152_2009c_asym_t1_brain.nii.gz")
MNI152_BRAIN_MASK = os.path.join(_DATA, "mni152_2009c_asym_brain_mask.nii.gz")
