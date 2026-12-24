import h5py
import numpy as np
import pytest

import tangos
from tangos import config, input_handlers, log, parallel_tasks, testing
from tangos.tools import add_simulation, property_importer


def _write_gadget4_snapshot(path, num_part):
    """Write a minimal dark-matter-only Gadget-4 snapshot"""
    with h5py.File(path, "w") as f:
        header = f.create_group("Header")
        header.attrs['NumPart_ThisFile'] = header.attrs['NumPart_Total'] = [0, num_part]
        header.attrs['MassTable'] = [0, 1e-3]
        header.attrs['NumFilesPerSnapshot'] = 1
        header.attrs['Time'] = 1.0
        header.attrs['Redshift'] = 0.0
        header.attrs['BoxSize'] = 10.0

        parameters = f.create_group("Parameters")
        for name, value in {'Omega0': 0.3, 'OmegaLambda': 0.7, 'HubbleParam': 0.7, 'BoxSize': 10.0,
                            'UnitLength_in_cm': 3.085678e24, 'UnitMass_in_g': 1.989e43,
                            'UnitVelocity_in_cm_per_s': 1e5}.items():
            parameters.attrs[name] = value

        dm = f.create_group("PartType1")
        dm['Coordinates'] = np.random.RandomState(0).uniform(0.0, 10.0, size=(num_part, 3))
        dm['Velocities'] = np.zeros((num_part, 3))
        dm['ParticleIDs'] = np.arange(num_part)

def _write_hbtplus_catalogue(path, track_ids, parent_track_ids, num_part):
    """Write a minimal HBT+ catalogue, in which subhalos occupy successive ranges of particle IDs"""
    subhalos = np.zeros(len(track_ids), dtype=[('TrackId', np.int64), ('Nbound', np.int64),
                                               ('HostHaloId', np.int64), ('NestedParentTrackId', np.int64)])
    subhalos['TrackId'] = track_ids
    subhalos['Nbound'] = num_part
    subhalos['NestedParentTrackId'] = parent_track_ids
    offsets = np.concatenate(([0], np.cumsum(num_part)))

    with h5py.File(path, "w") as f:
        f['NumberOfSubhalosInAllFiles'] = [len(track_ids)]
        f['NumberOfFiles'] = [1]
        f['Subhalos'] = subhalos
        particles = f.create_dataset('SubhaloParticles', (len(track_ids),), dtype=h5py.vlen_dtype(np.int64))
        for i in range(len(track_ids)):
            particles[i] = np.arange(offsets[i], offsets[i+1])

@pytest.fixture
def hbtplus_simulation(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "base", str(tmp_path))
    (tmp_path / "test_hbtplus").mkdir()
    _write_gadget4_snapshot(tmp_path / "test_hbtplus" / "snap_010.hdf5", 60)
    # the second subhalo is nested within the first
    _write_hbtplus_catalogue(tmp_path / "test_hbtplus" / "SubSnap_010.0.hdf5",
                             track_ids=[100, 101, 102], parent_track_ids=[-1, 100, -1], num_part=[30, 20, 10])

    parallel_tasks.use('null')
    testing.init_blank_db_for_testing()
    adder = add_simulation.SimulationAdderUpdater(
        input_handlers.pynbody.Gadget4HBTPlusInputHandler("test_hbtplus"))
    adder.min_halo_particles = 5
    with log.LogCapturer():
        adder.scan_simulation_and_add_all_descendants()
    yield
    tangos.core.close_db()

@pytest.mark.parametrize("property_names", [["parent"], ["TrackId", "parent"], []])
def test_hbtplus_import_parent(hbtplus_simulation, property_names):
    importer = property_importer.PropertyImporter()
    importer.parse_command_line(property_names + ["--for", "test_hbtplus"])
    with log.LogCapturer():
        importer.run_calculation_loop()

    halo_1, halo_2, halo_3 = tangos.get_timestep("test_hbtplus/snap_010.hdf5").halos.all()
    assert halo_2['parent'] == halo_1
    assert 'parent' not in halo_1
    assert 'parent' not in halo_3
