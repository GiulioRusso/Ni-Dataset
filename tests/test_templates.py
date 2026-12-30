import os

import nibabel as nib
import numpy as np

from nidataset.templates import MNI152_BRAIN, MNI152_BRAIN_MASK


def test_mni152_brain_and_mask():
    assert os.path.isfile(MNI152_BRAIN) and os.path.isfile(MNI152_BRAIN_MASK)
    brain, mask = nib.load(MNI152_BRAIN), nib.load(MNI152_BRAIN_MASK)
    assert brain.shape == mask.shape
    np.testing.assert_array_equal(brain.affine, mask.affine)
    assert nib.aff2axcodes(brain.affine) == ("R", "A", "S")
    for img in (brain, mask):
        assert img.header["sform_code"] == img.header["qform_code"] == 4
    m = np.asanyarray(mask.dataobj)
    assert set(np.unique(m)) == {0, 1}
    data = np.asanyarray(brain.dataobj)
    assert not data[m == 0].any() and data[m == 1].any()
