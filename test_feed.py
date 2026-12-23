#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""The poses feed a run in Bullet hands a PartCAD that draws the run itself, and what it keeps for an export.

Real runs of the fixtures in 'tests/fixtures', as PartCAD runs them: asked for a
feed, the run writes where every body is at the feed's rate into the spool the
request names, frame by frame as Bullet steps, each under its number, the
manifest first, and draws nothing of its own; the first frame is where 'before'
says everything was, and each frame says where each joint is. Asked for a
record, it keeps the scene it was started with for 'pc qual sim export -t urdf'.
And the declaration says both, so that PartCAD knows before anything runs.

pybullet and PartCAD's 'feed' and 'record' are needed for the runs; the
declaration is read without either.
"""

import json
import os
import shutil

import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "tests", "fixtures")
EARTH = {"gravity": [0.0, 0.0, -9.81]}


@pytest.fixture
def engine():
    pytest.importorskip("pybullet")
    pytest.importorskip("kinematics", reason="PartCAD's sandbox helpers ('wrappers') are not installed")
    import simulate_pybullet

    return simulate_pybullet


@pytest.fixture
def feed():
    return pytest.importorskip("feed", reason="this PartCAD has no feeds")


def run(engine, tmp_path, fixture, **request):
    """Run the plugin on a copy of one fixture, as PartCAD runs it: the scene in the run's own directory."""
    directory = tmp_path / fixture
    shutil.copytree(os.path.join(FIXTURES, fixture), directory)
    request.setdefault("scene_file", str(directory / "scene.urdf"))
    request.setdefault("world", EARTH)
    return engine.process(str(directory), request), directory


def asked_for_poses(tmp_path, rate=25.0):
    spool = tmp_path / "spool"
    spool.mkdir()
    return {"feed": {"spool": str(spool), "kind": "poses", "rate": rate}, "feed_spool": str(spool)}, spool


def frames_in(feed, spool):
    names = sorted(name for name in os.listdir(spool) if name.startswith("frame-"))
    assert names == ["frame-%08d.json" % k for k in range(len(names))]
    return [feed.decode_frame((spool / name).read_bytes(), k) for k, name in enumerate(names)]


def test_a_run_asked_for_its_poses_hands_them_over_frame_by_frame_and_draws_nothing(engine, feed, tmp_path):
    asked, spool = asked_for_poses(tmp_path)
    result, _ = run(engine, tmp_path, "slippery", duration=0.2, timestep=0.0005, **asked)

    assert result["success"] and "snapshots" not in result and "video" not in result
    frames = frames_in(feed, spool)
    # One frame every 1/25 s of simulated time, from the start to the end.
    assert [frame["time"] for frame in frames] == pytest.approx([0.0, 0.04, 0.08, 0.12, 0.16, 0.2])
    # The first is where 'before' says everything was, under PartCAD's names, in millimetres.
    assert frames[0]["bodies"] == {
        name: {"pos": body["pos"], "quat": body["quat"]} for name, body in result["before"]["bodies"].items()
    }
    assert set(frames[0]["bodies"]) == {"bottom", "top"}
    manifest = feed.decode_manifest((spool / "manifest.json").read_bytes())
    assert manifest["bodies"] == ["bottom", "top"]
    assert [item["kind"] for item in manifest["added"]] == ["plane"]
    assert manifest["timestep"] == 0.0005 and manifest["duration"] == pytest.approx(0.2)
    assert manifest["gravity"] == pytest.approx([0.0, 0.0, -9.81])
    assert "warnings" not in result


def test_each_frame_says_where_each_joint_is(engine, feed, tmp_path):
    asked, spool = asked_for_poses(tmp_path)
    result, _ = run(engine, tmp_path, "pendulum", duration=0.2, timestep=0.0005, **asked)

    frames = frames_in(feed, spool)
    swing = [frame["joints"]["swing"] for frame in frames]
    # Released level: it starts at 90 degrees, as 'before' reads it, and falls from there.
    assert swing[0] == pytest.approx(result["before"]["joints"]["swing"]["pos"]) and swing[0] == pytest.approx(90.0)
    assert swing == sorted(swing, reverse=True) and swing[-1] < 60.0


def test_a_run_asked_for_no_feed_writes_none(engine, tmp_path):
    spool = tmp_path / "spool"
    spool.mkdir()
    result, _ = run(engine, tmp_path, "slippery", duration=0.04)
    assert result["success"] and os.listdir(spool) == []


def test_a_run_keeps_the_scene_it_was_started_with(engine, tmp_path):
    pytest.importorskip("record", reason="this PartCAD has no record writer")
    directory = tmp_path / "pendulum"
    result, _ = run(engine, tmp_path, "pendulum", duration=0.01, record=str(directory))

    assert result["success"]
    kept = json.loads((directory / "record.json").read_text())["kept"]
    assert kept == {"urdf": ["scene.urdf", "scene_meshes/frame.stl", "scene_meshes/bar.stl", "scene.urdf.names.json"]}


def test_the_declaration_says_it_feeds_and_what_it_keeps():
    with open(os.path.join(HERE, "partcad.yaml"), encoding="utf-8") as f:
        declared = yaml.safe_load(f)
    (simulation,) = declared["simulation"].values()
    assert simulation["feed"] == "poses"
    assert list(simulation["keeps"]) == ["urdf"]
