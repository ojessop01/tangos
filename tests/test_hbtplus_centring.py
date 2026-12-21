import numpy as np
import numpy.testing as npt

from tangos.properties.pynbody.centring import CentreAndRadius, HBTPlusCentreAndRadius

# scale factor and Hubble parameter of the test snapshot, and the most-bound position of its halo in HBT+ units
# (comoving Mpc/h) such that it lies at the core, (5, 5, 5) physical kpc
a, h = 0.1, 0.7
core_physical_kpc = np.array([5.0, 5.0, 5.0])
most_bound_mpch = core_physical_kpc / a * h / 1e3


def _lopsided_halo():
    """A dense core, a more massive but looser clump 0.6 kpc away and a diffuse envelope offset towards the clump

    The centre of mass of all the particles lies near the clump rather than the core, as it does for a subhalo
    while a merging clump is still part of it."""
    import pynbody
    rng = np.random.default_rng(1)
    core = rng.normal(0.0, 0.01, (400, 3))
    clump = rng.normal(0.0, 0.05, (800, 3)) + [0.6, 0.0, 0.0]
    envelope = rng.normal(0.0, 1.0, (6000, 3))
    envelope = envelope / np.linalg.norm(envelope, axis=1)[:, None] * rng.uniform(0, 1, 6000)[:, None] ** (1 / 3)
    envelope += [0.8, 0.0, 0.0]
    f = pynbody.new(dm=len(core) + len(clump) + len(envelope))
    f['pos'] = np.concatenate((core, clump, envelope)) + core_physical_kpc
    f['pos'].units = 'kpc'
    f['mass'] = 1.0
    f['mass'].units = 'Msol'
    f.properties['boxsize'] = pynbody.units.Unit("10 kpc")
    f.properties['a'] = a
    f.properties['h'] = h
    return f


def _hbt_centre_and_max_radius(f, most_bound=most_bound_mpch, length_in_mpch=1.0):
    calculation = HBTPlusCentreAndRadius({"hbt_length_in_mpch": length_in_mpch})
    return calculation.calculate(f, {"ComovingMostBoundPosition": most_bound})


def test_shrinking_sphere_finds_the_clump():
    # documents why HBT+ subhalos are not centred with the shrinking sphere
    calculation = CentreAndRadius(None)
    with calculation.timing_monitor(calculation):
        centre, _ = calculation._get_centre_and_max_radius(_lopsided_halo())
    npt.assert_allclose(centre, [5.6, 5.0, 5.0], atol=0.05)


def test_hbt_centre_is_the_most_bound_position():
    f = _lopsided_halo()
    centre, rmax = _hbt_centre_and_max_radius(f)
    npt.assert_allclose(centre, core_physical_kpc, rtol=1e-12)
    npt.assert_allclose(rmax, np.linalg.norm(np.asarray(f['pos']) - core_physical_kpc, axis=1).max())


def test_hbt_length_unit():
    # the same position in a catalogue that stores lengths in kpc/h
    centre, _ = _hbt_centre_and_max_radius(_lopsided_halo(), most_bound_mpch * 1e3, length_in_mpch=1e-3)
    npt.assert_allclose(centre, core_physical_kpc, rtol=1e-12)


def test_hbt_max_radius_across_periodic_boundary():
    f = _lopsided_halo()
    f['pos'] = (np.asarray(f['pos']) - 5.0) % 10.0   # the core now straddles the corner of the box
    f['pos'].units = 'kpc'
    centre, rmax = _hbt_centre_and_max_radius(f, most_bound=np.zeros(3))
    npt.assert_allclose(centre, [0.0, 0.0, 0.0])
    assert rmax < 3.0   # the extent of the halo, not of the box
