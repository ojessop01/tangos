import contextlib
import functools

import numpy as np

from .. import LivePropertyCalculation
from ...input_handlers import pynbody as pynbody_handler_module
from . import PynbodyPropertyCalculation
from .spherical_region import SphericalRegionPropertyCalculation


class CentreAndRadius(PynbodyPropertyCalculation):
    names = "shrink_center", "max_radius"

    def calculate(self, halo, existing_properties):
        dm_center, dm_max_radius = self._get_centre_and_max_radius(halo.dm)
        return dm_center, dm_max_radius

    # the shrinking sphere stops once fewer particles than this remain inside it (pynbody's default)
    _min_particles_shrink = 100

    def _get_centre_and_max_radius(self, particle_data, seed=None, seed_radius=None):
        """Shrinking-sphere centre of particle_data and the largest particle distance from it.

        Without a seed, the sphere starts from the centre of mass of all the particles, as pynbody does. That can
        converge on the wrong density peak when the particles are lopsided, e.g. while a merging clump is still
        part of the object. A seed (an independent estimate of the centre, in the units of particle_data['pos'])
        avoids this: the sphere then starts from the particles within seed_radius of the seed (widened if fewer
        than the shrinking-sphere minimum remain), so it can only refine the centre, not move to another clump.
        """
        # this does not appear at module level because we want tangos to be importable even when pynbody is not
        # present:
        import pynbody

        # Throw a more informative error message if particle data is empty
        if len(particle_data) == 0:
            raise RuntimeError("No particle of this type are available for centering")

        # ensure the box is wrapped correctly by centring on one of the particles (or on the seed):
        temporary_centre = np.array(particle_data['pos'][0]) if seed is None else np.asarray(seed, dtype=float)
        with _recenter(particle_data, temporary_centre):
            if seed is None:
                center = pynbody.analysis.halo.shrink_sphere_center(particle_data, shrink_factor=0.8,
                                                                    particles_for_velocity=0) # i.e., don't calc velocity
            else:
                center = self._seeded_shrink_sphere_center(particle_data, float(seed_radius))

            # mark_timer can be used to track timing of parts of the calculation. The results of these timings
            # appears in the tangos_writer logs:
            self.mark_timer('cen')

            if any(center != center):
                raise RuntimeError("Something bizarre has happened with the centering")

            # measure rmax from the robust centre we have now identified:
            particle_data['pos'] -= center

            center += temporary_centre  # centre should be relative to original snapshot!

            rmax = pynbody.derived.r(particle_data).max()
            # N.B. not using halo['r'] which could end up calculating r across entire simulation, needlessly

        return center.view(np.ndarray), rmax


    def _seeded_shrink_sphere_center(self, particle_data, seed_radius):
        """Shrinking-sphere centre starting from the particles within seed_radius of the origin

        particle_data must already be centred on the seed."""
        import pynbody
        r = np.asarray(pynbody.derived.r(particle_data))
        radius = seed_radius
        while (r < radius).sum() < self._min_particles_shrink and radius < r.max():
            radius *= 2
        inner = particle_data[np.where(r < radius)[0]]
        if len(inner) < self._min_particles_shrink:
            inner, radius = particle_data, None   # too few particles for a seeded start: as without a seed
        return pynbody.analysis.halo.shrink_sphere_center(inner, r=radius, shrink_factor=0.8,
                                                          particles_for_velocity=0)


class HBTPlusCentreAndRadius(CentreAndRadius):
    """Centre and maximum radius of HBT+ subhaloes, seeded at HBT+'s most-bound particle

    HBT+ provides the position of each subhalo's most-bound particle, which is the minimum of its potential.
    Starting the shrinking sphere from the particles within the half-mass radius of that point stops the centre
    from settling on a neighbouring clump of a lopsided or merging subhalo, which the unseeded sphere does when the
    centre of mass of all the bound particles lies away from the potential minimum."""
    names = "shrink_center", "max_radius"
    works_with_handler = pynbody_handler_module.RamsesHBTPlusInputHandler

    def requires_property(self):
        return ["ComovingMostBoundPosition", "RHalfComoving"]

    def calculate(self, halo, existing_properties):
        import pynbody
        particle_data = halo.dm
        # HBT+ positions and radii are comoving, in units of LengthInMpch Mpc/h (stored at 'tangos add')
        length_unit = pynbody.units.Unit("%r Mpc a h^-1" % self.get_simulation_property("hbt_length_in_mpch", 1.0))
        target_units = particle_data['pos'].units
        context = particle_data.conversion_context()
        seed = pynbody.array.SimArray(np.asarray(existing_properties['ComovingMostBoundPosition'], dtype=float),
                                      length_unit).in_units(target_units, **context)
        seed_radius = pynbody.array.SimArray(float(existing_properties['RHalfComoving']),
                                             length_unit).in_units(target_units, **context)
        return self._get_centre_and_max_radius(particle_data, seed=np.asarray(seed), seed_radius=float(seed_radius))


class CentreAndRadiusStars(CentreAndRadius, SphericalRegionPropertyCalculation):
    names = "stars_shrink_center", "stars_max_radius"
    # Inherit from Spherical Region in case halo finder does not link gas
    # and star particles to the actual "halo" object
    # in pynbody (as for HOP)

    def calculate(self, halo, existing_properties):
        stars_center, stars_max_radius = self._get_centre_and_max_radius(halo.st)
        return stars_center, stars_max_radius


class CentreAndRadiusGas(CentreAndRadius, SphericalRegionPropertyCalculation):
    names = "gas_shrink_center", "gas_max_radius"

    def calculate(self, halo, existing_properties):
        gas_center, gas_max_radius = self._get_centre_and_max_radius(halo.g)
        return gas_center, gas_max_radius


class CentreAndRadiusComoving(LivePropertyCalculation):
    names = "shrink_center_comoving", "max_radius_comoving"

    def requires_property(self):
        return ['shrink_center','max_radius']

    def calculate(self, _, halo):
        scalefactor = 1./(1.+halo.timestep.redshift)
        return halo['shrink_center']/scalefactor, halo['max_radius']/scalefactor


@contextlib.contextmanager
def _recenter(halo, centre):
    original_positions = np.array(halo['pos'])  # take a copy so we can put everything back at the end
    halo['pos'] -= centre
    halo.wrap()
    yield
    halo['pos'] = original_positions


def centred_calculation(fn):
    """Wrap a calculation with a robust recentring of the halo particles that is automatically reverted"""
    @functools.wraps(fn)
    def new_fn(self, halo, existing_properties):
        # Note that we recenter halo.ancestor i.e. the whole snapshot, if it is loaded into memory, so that there
        # is no confusion when performing whole-snapshot operations such as smoothing/density calculations.
        with _recenter(halo.ancestor, existing_properties['shrink_center']):
            return fn(self, halo, existing_properties)

    return new_fn
