import numpy as np
import numpy.testing as npt

from tangos.properties.pynbody.centring import CentreAndRadius


def _lopsided_halo():
    """A dense core, a more massive but looser clump 0.6 kpc away and a diffuse envelope offset towards the clump

    The centre of mass of all the particles lies near the clump rather than the core, as it does for a subhalo
    while a merging clump is still part of it. Within 0.02 kpc of the core there are ~300 particles, and ~10 of
    the clump's centre."""
    import pynbody
    rng = np.random.default_rng(1)
    core = rng.normal(0.0, 0.01, (400, 3))
    clump = rng.normal(0.0, 0.05, (800, 3)) + [0.6, 0.0, 0.0]
    envelope = rng.normal(0.0, 1.0, (6000, 3))
    envelope = envelope / np.linalg.norm(envelope, axis=1)[:, None] * rng.uniform(0, 1, 6000)[:, None] ** (1 / 3)
    envelope += [0.8, 0.0, 0.0]
    f = pynbody.new(dm=len(core) + len(clump) + len(envelope))
    f['pos'] = np.concatenate((core, clump, envelope)) + 5.0
    f['pos'].units = 'kpc'
    f['mass'] = 1.0
    f['mass'].units = 'Msol'
    f.properties['boxsize'] = pynbody.units.Unit("10 kpc")
    return f


def _centre_and_max_radius(f, **kwargs):
    calculation = CentreAndRadius(None)
    with calculation.timing_monitor(calculation):
        return calculation._get_centre_and_max_radius(f, **kwargs)


def test_unseeded_centre_finds_the_clump():
    # documents the failure that the seed is there to prevent
    centre, _ = _centre_and_max_radius(_lopsided_halo())
    npt.assert_allclose(centre, [5.6, 5.0, 5.0], atol=0.05)


def test_seeded_centre_finds_the_core():
    f = _lopsided_halo()
    centre, rmax = _centre_and_max_radius(f, seed=[5.01, 5.0, 5.0], seed_radius=0.1)
    npt.assert_allclose(centre, [5.0, 5.0, 5.0], atol=0.01)
    npt.assert_allclose(rmax, np.linalg.norm(np.asarray(f['pos']) - centre, axis=1).max())


def test_seeded_centre_with_too_small_seed_radius():
    # fewer particles than the shrinking-sphere minimum lie within the seed radius, so it is widened
    centre, _ = _centre_and_max_radius(_lopsided_halo(), seed=[5.0, 5.0, 5.0], seed_radius=1e-4)
    npt.assert_allclose(centre, [5.0, 5.0, 5.0], atol=0.01)


def test_seeded_centre_across_periodic_boundary():
    f = _lopsided_halo()
    f['pos'] = (np.asarray(f['pos']) - 5.0) % 10.0   # the core now straddles the corner of the box
    f['pos'].units = 'kpc'
    centre, _ = _centre_and_max_radius(f, seed=[9.99, 0.0, 0.01], seed_radius=0.1)
    npt.assert_allclose((np.asarray(centre) + 5.0) % 10.0, [5.0, 5.0, 5.0], atol=0.01)
