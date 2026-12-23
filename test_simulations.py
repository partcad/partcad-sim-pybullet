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
import json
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


def test_partcad_draws_the_run_from_its_poses_and_its_record_keeps_the_scene(context):
    """A PartCAD that draws a run itself asks for its poses (the declaration's 'feed: poses'), not pictures.

    And the run's record - its directory - keeps the scene Bullet was started with,
    for 'pc qual sim export'.
    """
    if not hasattr(simulation, "feed_of"):
        pytest.skip("this PartCAD draws no run itself (partcad/partcad#1078)")
    shape = context.get_part(":block")
    (entry,) = [entry for entry in simulation.of_shape(shape) if entry.name == "falls"]
    result = asyncio.run(simulation.run_async(context, shape, "part", entry, report=False))
    assert result.error is None, result.error
    fed = result.result["feed"]
    # A tenth of a second at 25 frames a second: frames at 0, 0.04 and 0.08 s.
    assert fed["kind"] == "poses" and fed["frames"] == 3 and fed["manifest"]["bodies"] == ["subject"]
    assert "snapshots" not in result.result and "video" not in result.result
    directory = simulation.run_directory(context, "%s:%s" % (shape.project_name, shape.name), "falls")
    record = os.path.join(directory, "record.json")
    with open(record, encoding="utf-8") as f:
        kept = json.load(f)["kept"]
    assert kept["urdf"] == ["scene.urdf", "scene_meshes/subject.stl", "scene.urdf.names.json"]
    assert sorted(kept) == ["urdf"]
