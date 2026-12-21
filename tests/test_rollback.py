import pytest

import tangos
import tangos.testing.simulation_generator
from tangos import testing
from tangos.core import creator
from tangos.scripts import manager


@pytest.fixture
def fresh_database():
    testing.init_blank_db_for_testing()
    yield
    tangos.core.close_db()

def test_rollback_tracker_and_simulation_property(fresh_database):
    session = tangos.get_default_session()
    generator = tangos.testing.simulation_generator.SimulationGeneratorForTests()
    generator.add_timestep()
    generator.sim["original_property"] = 1

    creator.set_creator(None) # subsequent changes are attributed to a new run
    tracker = tangos.core.tracking.TrackData(generator.sim)
    tracker.particles = [1, 2, 3]
    session.add(tracker)
    tracker.create_objects()
    generator.sim["new_property"] = 2
    run_id = creator.get_creator_id()

    manager.rem_run(run_id, confirm=False)

    assert session.query(tangos.core.halo.Tracker).count() == 0
    assert session.query(tangos.core.tracking.TrackData).count() == 0
    assert tangos.get_simulation("sim").keys() == ["original_property"]
