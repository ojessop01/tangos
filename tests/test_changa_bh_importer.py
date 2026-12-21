import numpy as np
import numpy.testing as npt
import pynbody

from tangos.tools import changa_bh_importer


def _snapshot_with_black_holes():
    f = pynbody.new(dm=10, star=4)
    f.s['tform'] = np.array([1.0, -1.0, 1.0, -1.0]) # negative formation time indicates a black hole
    f['grp'] = np.array([0]*10 + [0, 0, 1, 1])
    return f

def test_bh_halo_assignment_without_host_halos():
    """If the halo catalogue has no information about subhalos, there is no separate top-level halo to return"""
    importer = changa_bh_importer.ChangaBHImporter()
    bh_cen_halos, bh_halos = importer._get_bh_halo_assignments(_snapshot_with_black_holes())
    npt.assert_equal(bh_cen_halos, [0, 1])
    assert bh_halos is None
