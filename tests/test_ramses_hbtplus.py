import gc
import os
import shutil
import tempfile

import h5py
import numpy as np
import numpy.testing as npt
from pytest import raises as assert_raises

import tangos
import tangos as db
import tangos.input_handlers.pynbody as pynbody_outputs
from tangos import log, parallel_tasks, testing
from tangos.tools import add_simulation, crosslink, property_importer

# A tiny synthetic dark-matter-only HBT+ catalogue of a Ramses simulation. Star particles and gas tracers carry
# identities that collide with dark matter identities, as they do in real Ramses outputs, so that any confusion
# between families shows up as wrong particles in the halos.

n_dm = 500
n_star = 20
n_gas_tracer = 10

# HBT+ subhalos at each Ramses output number: TrackId -> (dark matter identities, NestedParentTrackId)
tracks = {
    1: {0: (np.arange(1, 201), -1),
        1: (np.arange(201, 301), 0),
        2: (np.arange(301, 306), -1)},
    2: {0: (np.concatenate((np.arange(1, 201), np.arange(301, 306))), -1),
        1: (np.arange(201, 281), 0),
        2: (np.array([], dtype=np.int64), 0),
        3: (np.arange(401, 461), -1)},
    4: {}  # a catalogue without any subhalos, as HBT+ writes for outputs before the first haloes form
}

# HBT+ snapshot index (which names its files) of each Ramses output, deliberately different from the output number
hbt_snapshot_index = {1: 0, 2: 1, 4: 2}

# TrackIds in the second simulation are unrelated to those in the first, as they would be in an independent run
track_id_offset_in_copy = 10

sim_name = "test_ramses_hbtplus"
copy_sim_name = "test_ramses_hbtplus_copy"


def _write_fortran_record(f, data):
    data = np.ascontiguousarray(data)
    np.array(data.nbytes, dtype=np.int32).tofile(f)
    data.tofile(f)
    np.array(data.nbytes, dtype=np.int32).tofile(f)


def _write_ramses_output(sim_dir, output_number):
    output_dir = os.path.join(sim_dir, "output_%05d" % output_number)
    os.makedirs(output_dir)

    aexp = 0.2 + 0.1 * output_number

    with open(os.path.join(output_dir, "info_%05d.txt" % output_number), "w") as f:
        f.write("ncpu        =          1\n"
                "ndim        =          3\n"
                "levelmin    =          7\n"
                "levelmax    =         10\n"
                "ngridmax    =     100000\n"
                "nstep_coarse=        100\n\n"
                "boxlen      =  0.100000000000000E+01\n"
                "time        = -0.250000000000000E+01\n"
                "aexp        =  %.15E\n"
                "H0          =  0.677699966430664E+02\n"
                "omega_m     =  0.308600008487701E+00\n"
                "omega_l     =  0.691399991512299E+00\n"
                "omega_k     =  0.000000000000000E+00\n"
                "omega_b     =  0.494000000000000E-01\n"
                "unit_l      =  %.15E\n"
                "unit_d      =  %.15E\n"
                "unit_t      =  0.451800058790197E+17\n\n"
                "ordering type=hilbert\n"
                "   DOMAIN   ind_min                 ind_max\n"
                "       1   0.000000000000000E+00   0.100000000000000E+31\n"
                % (aexp, 1.53e26 * aexp, 2.7e-30 / aexp ** 3))

    columns = [("position_x", "d"), ("position_y", "d"), ("position_z", "d"),
               ("velocity_x", "d"), ("velocity_y", "d"), ("velocity_z", "d"),
               ("mass", "d"), ("identity", "i"), ("levelp", "i"), ("family", "b"), ("tag", "b"),
               ("birth_time", "d")]
    with open(os.path.join(output_dir, "part_file_descriptor.txt"), "w") as f:
        f.write("# version:  1\n# ivar, variable_name, variable_type\n")
        for i, (name, dtype) in enumerate(columns):
            f.write("%2d, %s, %s\n" % (i + 1, name, dtype))

    rng = np.random.default_rng(output_number)
    family = np.concatenate((np.ones(n_dm), 2 * np.ones(n_star), np.zeros(n_gas_tracer))).astype(np.int8)
    identity = np.concatenate((np.arange(1, n_dm + 1), np.arange(1, n_star + 1),
                               np.arange(1, n_gas_tracer + 1))).astype(np.int32)
    npart = len(family)
    values = {
        "position_x": rng.uniform(0.4, 0.6, npart),
        "position_y": rng.uniform(0.4, 0.6, npart),
        "position_z": rng.uniform(0.4, 0.6, npart),
        "velocity_x": rng.normal(size=npart),
        "velocity_y": rng.normal(size=npart),
        "velocity_z": rng.normal(size=npart),
        "mass": np.where(family == 1, 1e-6, np.where(family == 2, 1e-7, 0.0)),
        "identity": identity,
        "levelp": 7 * np.ones(npart),
        "family": family,
        "tag": np.zeros(npart),
        "birth_time": np.where(family == 2, -1.0, 0.0)
    }

    with open(os.path.join(output_dir, "part_%05d.out00001" % output_number), "wb") as f:
        _write_fortran_record(f, np.array([1], dtype=np.int32))  # ncpu
        _write_fortran_record(f, np.array([3], dtype=np.int32))  # ndim
        _write_fortran_record(f, np.array([npart], dtype=np.int32))  # npart
        _write_fortran_record(f, np.zeros(4, dtype=np.int32))  # localseed
        _write_fortran_record(f, np.array([n_star], dtype=np.int32))  # nstar_tot
        _write_fortran_record(f, np.array([1e-6], dtype=np.float64))  # mstar_tot
        _write_fortran_record(f, np.array([0.0], dtype=np.float64))  # mstar_lost
        _write_fortran_record(f, np.array([0], dtype=np.int32))  # nsink
        for name, dtype in columns:
            _write_fortran_record(f, values[name].astype(dtype))


def _write_hbt_catalogue(sim_dir, output_number, track_id_offset):
    snapshot_index = hbt_snapshot_index[output_number]
    hbt_dir = os.path.join(sim_dir, "hbt", "%03d" % snapshot_index)
    os.makedirs(hbt_dir)

    these_tracks = tracks[output_number]
    subhalo_dtype = np.dtype([("TrackId", np.int64), ("Nbound", np.int64), ("Mbound", np.float32),
                              ("HostHaloId", np.int64), ("Depth", np.int32),
                              ("NestedParentTrackId", np.int64),
                              ("ComovingMostBoundPosition", np.float32, (3,)),
                              ("VmaxPhysical", np.float32), ("RHalfComoving", np.float32)])
    subhalos = np.zeros(len(these_tracks), dtype=subhalo_dtype)
    particles = np.empty(len(these_tracks), dtype=object)
    nested = np.empty(len(these_tracks), dtype=object)
    for i, (track_id, (identities, parent_track_id)) in enumerate(these_tracks.items()):
        subhalos[i]["TrackId"] = track_id + track_id_offset
        subhalos[i]["Nbound"] = len(identities)
        subhalos[i]["Mbound"] = 1e-4 * len(identities)
        subhalos[i]["HostHaloId"] = 0
        subhalos[i]["Depth"] = 0 if parent_track_id == -1 else 1
        subhalos[i]["NestedParentTrackId"] = parent_track_id + track_id_offset if parent_track_id != -1 else -1
        subhalos[i]["ComovingMostBoundPosition"] = [16.9, 16.9, 16.9]
        subhalos[i]["VmaxPhysical"] = 10.0 + track_id
        subhalos[i]["RHalfComoving"] = 2.0
        particles[i] = np.asarray(identities, dtype=np.int64)
        nested[i] = np.array([child + track_id_offset for child, (_, parent) in these_tracks.items()
                              if parent == track_id], dtype=np.int64)

    with h5py.File(os.path.join(hbt_dir, "SubSnap_%03d.0.hdf5" % snapshot_index), "w") as f:
        f["NumberOfFiles"] = np.array([1], dtype=np.int32)
        f["NumberOfSubhalosInAllFiles"] = np.array([len(these_tracks)], dtype=np.int64)
        f["SnapshotId"] = np.array([output_number], dtype=np.int32)
        f["Subhalos"] = subhalos
        f.create_dataset("SubhaloParticles", data=particles, dtype=h5py.vlen_dtype(np.int64))
        f.create_dataset("NestedSubhalos", data=nested, dtype=h5py.vlen_dtype(np.int64))
        f["Units/LengthInMpch"] = np.array([1.0])
        f["Units/MassInMsunh"] = np.array([1e10])
        f["Units/VelInKmS"] = np.array([1.0])


def _write_simulation(sim_dir, track_id_offset):
    for output_number in (1, 2, 3, 4):
        _write_ramses_output(sim_dir, output_number)
    # output 3 has no HBT+ catalogue, and should not be added
    for output_number in (1, 2, 4):
        _write_hbt_catalogue(sim_dir, output_number, track_id_offset)


def setup_module():
    global base_dir, handler, pynbody_threads
    import pynbody

    # Tests that fork processes later (e.g. the pynbody server tests) can deadlock if pynbody has started OpenMP
    # threads in this process beforehand, so keep pynbody single-threaded here
    pynbody_threads = pynbody.config['number_of_threads']
    pynbody.config['number_of_threads'] = 1

    parallel_tasks.use('null')
    testing.init_blank_db_for_testing()

    base_dir = tempfile.mkdtemp()
    _write_simulation(os.path.join(base_dir, sim_name), 0)
    _write_simulation(os.path.join(base_dir, copy_sim_name), track_id_offset_in_copy)
    db.config.base = base_dir

    handler = pynbody_outputs.RamsesHBTPlusInputHandler(sim_name)

    for name in (sim_name, copy_sim_name):
        adder = add_simulation.SimulationAdderUpdater(pynbody_outputs.RamsesHBTPlusInputHandler(name))
        adder.min_halo_particles = 50
        with log.LogCapturer():
            adder.scan_simulation_and_add_all_descendants()

def teardown_module():
    global handler
    tangos.core.close_db()
    # release the snapshots and the HBT+ files they keep open before removing them
    handler = None
    gc.collect()
    shutil.rmtree(base_dir, ignore_errors=True)

    # Some pynbody versions read Ramses files with a pool of processes that otherwise lives until exit
    import pynbody.snapshot.ramses
    ramses_snap = getattr(pynbody.snapshot.ramses, "RamsesSnap", None)
    if getattr(ramses_snap, "reader_pool", None) is not None:
        ramses_snap._cleanup_reader_pool()
    pynbody.config['number_of_threads'] = pynbody_threads

def test_handler_name():
    assert pynbody_outputs.RamsesHBTPlusInputHandler.handler_class_name() == "pynbody.RamsesHBTPlusInputHandler"

def test_catalogues_matched_by_snapshot_id():
    assert handler._hbt_filename("output_00001").endswith(os.path.join("hbt", "000", "SubSnap_000.0.hdf5"))
    assert handler._hbt_filename("output_00002").endswith(os.path.join("hbt", "001", "SubSnap_001.0.hdf5"))
    with assert_raises(OSError):
        handler._hbt_filename("output_00003")

def test_timesteps_without_catalogue_are_skipped():
    assert [ts.extension for ts in db.get_simulation(sim_name).timesteps] == ["output_00001", "output_00002",
                                                                              "output_00004"]

def test_empty_catalogue():
    assert list(handler.enumerate_objects("output_00004", min_halo_particles=50)) == []
    assert handler.available_object_property_names_for_timestep("output_00004", "halo") == []
    assert list(handler.iterate_object_properties_for_timestep("output_00004", "halo", ["Mbound"])) == []
    assert handler.match_objects("output_00002", "output_00004", 0, None, output_handler_for_ts2=handler) == {}
    copy_handler = pynbody_outputs.RamsesHBTPlusInputHandler(copy_sim_name)
    assert handler.match_objects("output_00004", "output_00004", 0, None, output_handler_for_ts2=copy_handler) == {}
    assert handler.match_objects("output_00002", "output_00004", 0, None, output_handler_for_ts2=copy_handler) == {}
    # the timestep itself is still added, with no objects
    assert db.get_timestep(sim_name + "/output_00004").halos.count() == 0

def test_enumerate_objects():
    # tracks are enumerated as (finder_offset, TrackId, NDM, 0, 0); tracks below min_halo_particles are skipped
    assert list(handler.enumerate_objects("output_00001", min_halo_particles=50)) == [(0, 0, 200, 0, 0),
                                                                                     (1, 1, 100, 0, 0)]
    assert list(handler.enumerate_objects("output_00002", min_halo_particles=50)) == [(0, 0, 205, 0, 0),
                                                                                     (1, 1, 80, 0, 0),
                                                                                     (3, 3, 60, 0, 0)]

def test_halos_in_database():
    ts1 = db.get_timestep(sim_name + "/output_00001")
    ts2 = db.get_timestep(sim_name + "/output_00002")
    assert [(h.halo_number, h.finder_id, h.NDM) for h in ts1.halos] == [(1, 0, 200), (2, 1, 100)]
    assert [(h.halo_number, h.finder_id, h.NDM) for h in ts2.halos] == [(1, 0, 205), (2, 1, 80), (3, 3, 60)]

def test_halo_particles_are_dark_matter_only():
    for halo_path, (output_number, track_id) in [("output_00001/1", (1, 0)), ("output_00001/2", (1, 1)),
                                                 ("output_00002/1", (2, 0)), ("output_00002/3", (2, 3))]:
        h = db.get_halo(sim_name + "/" + halo_path).load()
        assert len(h.st) == 0
        assert len(h.dm) == len(h)
        npt.assert_equal(np.sort(h.dm['iord']), tracks[output_number][track_id][0])

def test_halo_is_view_of_full_snapshot():
    h = db.get_halo(sim_name + "/output_00001/1").load()
    assert len(h.ancestor) == n_dm + n_star + n_gas_tracer

def test_catalogue_survives_reattachment_to_snapshot():
    # load-mode=server-shared-mem moves catalogues between processes through their portable state, and
    # reattaches them to the full snapshot; the particle indices must refer to that snapshot
    import pynbody
    f = handler.load_timestep("output_00002")
    h = handler.get_catalogue("output_00002", "halo")
    h.load_all()
    h_shared = pynbody.halo.HaloCatalogue.from_portable_state(h.get_portable_state(), f)
    for track_id in (0, 1, 3):
        halo = h_shared[track_id]
        assert len(halo.st) == 0
        npt.assert_equal(np.sort(halo.dm['iord']), tracks[2][track_id][0])

def test_import_properties():
    importer = property_importer.PropertyImporter()
    importer.parse_command_line("Mbound VmaxPhysical ComovingMostBoundPosition parent child --for".split()
                                + [sim_name])
    with log.LogCapturer():
        importer.run_calculation_loop()

    ts1 = db.get_timestep(sim_name + "/output_00001")
    npt.assert_allclose(ts1.halos[0]['Mbound'], 0.02)
    npt.assert_allclose(ts1.halos[1]['VmaxPhysical'], 11.0)
    npt.assert_allclose(ts1.halos[0]['ComovingMostBoundPosition'], [16.9, 16.9, 16.9], rtol=1e-6)

    assert ts1.halos[1]['parent'] == ts1.halos[0]
    assert ts1.halos[0]['child'] == ts1.halos[1]
    with assert_raises(KeyError):
        ts1.halos[0]['parent']

    # TrackId 0 at output 2 has two nested subhalos, but TrackId 2 is an orphan that is not in the database
    ts2 = db.get_timestep(sim_name + "/output_00002")
    assert ts2.halos[0]['child'] == ts2.halos[1]
    assert ts2.halos[1]['parent'] == ts2.halos[0]

def test_hbt_length_unit_is_a_simulation_property():
    assert db.get_simulation(sim_name)['hbt_length_in_mpch'] == 1.0

def test_shrink_center_seeded_by_hbt():
    from tangos.properties import providing_class
    from tangos.properties.pynbody.centring import HBTPlusCentreAndRadius
    assert providing_class("shrink_center", pynbody_outputs.RamsesHBTPlusInputHandler) is HBTPlusCentreAndRadius
    # other handlers keep the unseeded centre (CentreAndRadius, unless another test module overrides it)
    assert not issubclass(providing_class("shrink_center", pynbody_outputs.PynbodyInputHandler),
                          HBTPlusCentreAndRadius)
    assert set(HBTPlusCentreAndRadius(None).requires_property()) == {"ComovingMostBoundPosition", "RHalfComoving"}

def test_write_shrink_center_seeded_by_hbt():
    from tangos.tools import property_writer
    importer = property_importer.PropertyImporter()
    importer.parse_command_line(["ComovingMostBoundPosition", "RHalfComoving", "--for", sim_name])
    with log.LogCapturer():
        importer.run_calculation_loop()

    # the prerequisites ComovingMostBoundPosition and RHalfComoving are imported, not calculated
    writer = property_writer.PropertyWriter()
    writer.parse_command_line(["shrink_center", "--with-prerequisites", "--for", sim_name,
                               "--timesteps-matching", "%output_00001"])
    with log.LogCapturer():
        writer.run_calculation_loop()

    # the particles fill a cube 0.4-0.6 of the box across, and the most-bound positions are its centre
    ts1 = db.get_timestep(sim_name + "/output_00001")
    f = handler.load_timestep("output_00001")
    box = float(f.properties['boxsize'].in_units('kpc', **f.conversion_context()))
    for halo in ts1.halos:
        npt.assert_allclose(halo['shrink_center'], [0.5 * box] * 3, atol=0.1 * box)

def test_available_property_names():
    names = handler.available_object_property_names_for_timestep("output_00001", "halo")
    assert "Mbound" in names and "TrackId" in names
    assert "parent" in names and "child" in names
    assert "children" not in names

def test_time_linking_by_track_id():
    tl = crosslink.TimeLinker()
    tl.parse_command_line(["--for", sim_name])
    with log.LogCapturer():
        tl.run_calculation_loop()

    assert db.get_halo(sim_name + "/output_00001/1").next == db.get_halo(sim_name + "/output_00002/1")
    assert db.get_halo(sim_name + "/output_00001/2").next == db.get_halo(sim_name + "/output_00002/2")
    assert db.get_halo(sim_name + "/output_00002/3").previous is None

def test_track_id_matches_are_exact():
    matches = handler.match_objects("output_00001", "output_00002", 0, None, output_handler_for_ts2=handler)
    assert matches == {0: [(0, 1.0)], 1: [(1, 1.0)], 2: [(2, 1.0)]}

def test_crosslinking_between_simulations_uses_particles():
    cl = crosslink.CrossLinker()
    cl.parse_command_line([copy_sim_name, sim_name])
    with log.LogCapturer():
        cl.run_calculation_loop()

    for halo_number in (1, 2):
        halo = db.get_halo(sim_name + "/output_00001/%d" % halo_number)
        assert halo.calculate('match("%s").dbid()' % copy_sim_name) == \
               db.get_halo(copy_sim_name + "/output_00001/%d" % halo_number).id
        assert db.get_halo(copy_sim_name + "/output_00001/%d" % halo_number).finder_id == \
               halo.finder_id + track_id_offset_in_copy
