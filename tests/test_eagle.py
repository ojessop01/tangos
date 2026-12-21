import h5py
import numpy as np
import pytest

import tangos
from tangos import config, input_handlers, log, testing
from tangos.tools import add_simulation

_NOT_IN_GROUP = 2**30 # value of GroupNumber or SubGroupNumber for particles not in a group or subgroup

def _write_eagle_snapshot(path, group_number, subgroup_number):
    """Write a minimal dark-matter-only file with the structure of an Eagle snapshot"""
    num_part = len(group_number)
    with h5py.File(path, "w") as f:
        header = f.create_group("Header")
        header.attrs['NumPart_ThisFile'] = header.attrs['NumPart_Total'] = [0, num_part, 0, 0, 0, 0]
        header.attrs['NumPart_Total_HighWord'] = np.zeros(6, dtype=np.int32)
        header.attrs['MassTable'] = [0, 1e-3, 0, 0, 0, 0]
        header.attrs['NumFilesPerSnapshot'] = 1
        for name, value in {'ExpansionFactor': 1.0, 'Time': 1.0, 'Redshift': 0.0, 'BoxSize': 10.0,
                            'Omega0': 0.3, 'OmegaLambda': 0.7, 'HubbleParam': 0.7}.items():
            header.attrs[name] = value

        units = f.create_group("Units")
        units.attrs['UnitLength_in_cm'] = 3.085678e24
        units.attrs['UnitMass_in_g'] = 1.989e43
        units.attrs['UnitVelocity_in_cm_per_s'] = 1e5

        dm = f.create_group("PartType1")
        dm['Coordinates'] = np.random.RandomState(0).uniform(0.0, 10.0, size=(num_part, 3))
        dm['Velocity'] = np.zeros((num_part, 3))
        dm['ParticleIDs'] = np.arange(num_part)
        dm['GroupNumber'] = np.asarray(group_number, dtype=np.int32)
        dm['SubGroupNumber'] = np.asarray(subgroup_number, dtype=np.int32)

@pytest.fixture
def eagle_simulation(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "base", str(tmp_path))
    snapshot_dir = tmp_path / "test_eagle" / "snapshot_028_z000p000"
    snapshot_dir.mkdir(parents=True)

    # Group 1 has two subgroups; group 2 has one, plus some particles that aren't in any subgroup
    group_number = [1]*50 + [2]*10 + [_NOT_IN_GROUP]*5
    subgroup_number = [0]*30 + [1]*20 + [0]*8 + [_NOT_IN_GROUP]*7
    _write_eagle_snapshot(snapshot_dir / "snap_028_z000p000.0.hdf5", group_number, subgroup_number)

    testing.init_blank_db_for_testing()
    yield "test_eagle"
    tangos.core.close_db()

def test_add_eagle_simulation(eagle_simulation):
    adder = add_simulation.SimulationAdderUpdater(input_handlers.eagle.EagleLikeInputHandler(eagle_simulation))
    adder.min_halo_particles = 5
    with log.LogCapturer():
        adder.scan_simulation_and_add_all_descendants()

    ts = tangos.get_timestep("test_eagle/snapshot_028_z000p000")
    assert [halo.NDM for halo in ts.halos] == [30, 20, 8]
    assert [group.NDM for group in ts.groups] == [50, 10]
