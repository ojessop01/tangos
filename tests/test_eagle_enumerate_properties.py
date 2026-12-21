import numpy as np
import pynbody
import pytest

from tangos import input_handlers, log


class _DummyEagleFile(dict):
    """Stands in for the pynbody view of an Eagle file, providing the group numbers of each particle"""
    def loadable_keys(self):
        return list(self.keys())

@pytest.fixture
def handler(monkeypatch):
    # Group 1 has subgroups (0,1), which tangos numbers 2 and 3; groups 2 and 3 each have one subgroup.
    # Particles that aren't in any subgroup are given the largest number.
    not_in_subgroup = 2**30
    eagle_file = _DummyEagleFile(GroupNumber=np.array([1, 1, 2, 3, 3]),
                                 SubGroupNumber=np.array([0, 1, 0, 0, not_in_subgroup]),
                                 TangosSubGroupNumber=np.array([2, 3, 4, 5, not_in_subgroup]))
    monkeypatch.setattr(pynbody, "load", lambda filename: eagle_file)
    return input_handlers.eagle.EagleLikeInputHandler("test_eagle")

def _get_properties(handler, typetag, name):
    """Return a dictionary mapping from object number to the named property, where it is available"""
    with log.LogCapturer():
        rows = list(handler.iterate_object_properties_for_timestep("snapshot_028_z000p000", typetag, [name]))
    return {row[0]: row[-1] for row in rows if row[-1] is not None}

def test_eagle_subgroup_properties(handler):
    parents = _get_properties(handler, "halo", "parent")
    assert {number: parent._finder_id for number, parent in parents.items()} == {2: 1, 3: 1, 4: 2, 5: 3}

def test_eagle_group_properties(handler):
    children = _get_properties(handler, "group", "child")
    assert {number: [child._finder_id for child in children_this_group]
            for number, children_this_group in children.items()} == {1: [2, 3], 2: [4], 3: [5]}
