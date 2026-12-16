#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""Every simulation the test package declares, run by PartCAD the way 'pc qual test' runs it.

'tests/data' is a package that imports this one the way a user's package does,
and declares on its objects the claims PartCAD's own examples hold MuJoCo and
Gazebo to, each with its closed form: a block that rests and one that falls
g t^2 / 2, a pendulum's speed and time through the bottom, a stack that holds in
a world tilted 15 degrees and one that does not, and a float that rises at
(rho V - m) g / m. PartCAD exports each scene as URDF with its sidecar, installs
PyBullet into the sandbox it runs this plugin in, runs it, and evaluates the
claim; so this is the whole chain, and it needs the PartCAD that hands a run
its world and writes the sidecar.
"""

import asyncio
import os

import pytest

pc = pytest.importorskip("partcad")
from partcad import simulation  # noqa: E402

if not hasattr(simulation, "plugin_request"):
    pytest.skip(
        "this PartCAD hands a simulation no world and writes no URDF sidecar (partcad/partcad#1066)",
        allow_module_level=True,
    )

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "data")

CASES = [
    ("part", ":block", "rests"),
    ("part", ":block", "falls"),
    ("part", ":float", "floats"),
    ("assembly", ":pendulum", "swings_through"),
    ("scene", ":stable", "stands"),
    ("scene", ":slippery", "slides_off"),
]


@pytest.fixture(scope="module")
def context():
    return pc.Context(DATA)


def _shape(context, kind, name):
    if kind == "part":
        return context.get_part(name)
    if kind == "assembly":
        return context.get_assembly(name)
    return context.get_scene(name)


@pytest.mark.parametrize("kind,name,claim", CASES, ids=["%s/%s" % (name[1:], claim) for _, name, claim in CASES])
def test_the_claim_holds(context, kind, name, claim):
    shape = _shape(context, kind, name)
    assert shape is not None, "%s is not declared" % name
    (entry,) = [entry for entry in simulation.of_shape(shape) if entry.name == claim]
    result = asyncio.run(simulation.run_async(context, shape, kind, entry, report=False))
    assert result.error is None, result.error
    assert result.passed is True, "%s:%s did not validate: %s" % (name, claim, result.problem)
    assert result.result["simulator"] == "pybullet"
