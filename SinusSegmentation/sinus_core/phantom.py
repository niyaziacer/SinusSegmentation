"""Synthetic head phantom used by the Slicer self-test and scripts/test_phantom.py."""

import numpy as np


def make_phantom():
    """Returns a (k, j, i) int16 HU array, 1 mm voxels. RAS = diag(-1,-1,1) * ijk,
    so +i is patient LEFT and +j is POSTERIOR."""
    shape = (140, 160, 160)
    v = np.full(shape, -1000, np.int16)                 # outside air
    k, j, i = np.ogrid[:shape[0], :shape[1], :shape[2]]
    v[10:130, 20:150, 20:140] = 40                       # head (soft tissue/bone mix)
    ci = 80

    def box(k0, k1, j0, j1, i0, i1, val=-1000):
        v[k0:k1, j0:j1, i0:i1] = val

    box(30, 70, 0, 100, ci - 4, ci + 5)                  # nasal airway, open anteriorly (j small = anterior)
    for side in (-1, 1):
        c = ci + side * 28
        box(30, 60, 30, 65, c - 10, c + 10)              # maxillary
        # 2 mm ostium to the airway; -700 HU mimics partial volume, as on real CT
        box(44, 46, 45, 47, min(c, ci) + 1, max(c, ci), val=-700)
        box(95, 115, 25, 40, ci + side * 10 - 6, ci + side * 10 + 6)   # frontal
        box(50, 65, 105, 120, ci + side * 7 - 5, ci + side * 7 + 5)    # sphenoid (behind the airway)
    return v
