import numpy as np
import pynbody
import pytest

import tangos
from tangos import log, parallel_tasks, testing
from tangos.tools import property_importer


class _DummyEagleFile(dict):
    """Stands in for the pynbody view of an Eagle file, providing the group numbers of each particle"""
    def loadable_keys(self):
        return list(self.keys())

@pytest.fixture
def eagle_simulation(monkeypatch):
    # Group 1 has subgroups (0,1), which tangos numbers 2 and 3; group 2 has a subgroup (0), numbered 4.
    # Particles that aren't in any subgroup are given the largest number.
    not_in_subgroup = 2**30
    eagle_file = _DummyEagleFile(GroupNumber=np.array([1, 1, 2, 3, 3]),
                                 SubGroupNumber=np.array([0, 1, 0, 0, not_in_subgroup]),
                                 TangosSubGroupNumber=np.array([2, 3, 4, 5, not_in_subgroup]))
    monkeypatch.setattr(pynbody, "load", lambda filename: eagle_file)

    parallel_tasks.use('null')
    testing.init_blank_db_for_testing()
    session = tangos.get_default_session()
    sim = tangos.core.simulation.Simulation("test_eagle")
    session.add(sim)
    session.commit()
    sim["handler"] = "eagle.EagleLikeInputHandler"
    ts = tangos.core.timestep.TimeStep(sim, "snapshot_028_z000p000")
    ts.time_gyr, ts.redshift = 13.8, 0.0
    session.add(ts)
    session.add_all([tangos.core.halo.Halo(ts, number, finder_id, finder_id, 100, 0, 0)
                     for number, finder_id in ((1, 2), (2, 3))])
    session.add(tangos.core.halo.Group(ts, 1, 1, 1, 200, 0, 0))
    session.commit()
    yield sim
    tangos.core.close_db()

def test_eagle_import_properties(eagle_simulation):
    for typetag in "halo", "group":
        importer = property_importer.PropertyImporter()
        importer.parse_command_line(["--for", "test_eagle", "--type", typetag])
        with log.LogCapturer():
            importer.run_calculation_loop()

    halo_1, halo_2, group_1 = (tangos.get_object("test_eagle/snapshot_028_z000p000/"+name)
                               for name in ("halo_1", "halo_2", "group_1"))

    testing.assert_halolists_equal([halo_1['parent'], halo_2['parent']], [group_1, group_1])
    testing.assert_halolists_equal(group_1['child'], [halo_1, halo_2])
    assert halo_1['original_subgroup_number'] == 0
    assert halo_2['original_subgroup_number'] == 1
