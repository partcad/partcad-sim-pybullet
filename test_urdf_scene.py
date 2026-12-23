#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""What a run of an engine that reads PartCAD's URDF does that is not the engine ('urdf_scene.py').

No engine is needed for any of it: the URDFs here are written by hand, the way
PartCAD's exporter writes them -- a 'world' link, a body welded to it by a fixed
joint, free bodies hung off it by 'floating' joints, a mechanism inside a body
-- with a sidecar whose joint maps PartCAD's own 'kinematics.joint_map()'
makes. What is checked is that the scene is split into the pieces an engine can
load, each started where the sidecar says; that every joint is started at its
value; that what an engine reads back is reported in PartCAD's terms; and the
arithmetic of the run's bounds, its gravity and a fluid's lift.
"""

import json
import math
import os

import pytest

kinematics = pytest.importorskip("kinematics", reason="PartCAD's sandbox helpers ('wrappers') are not installed")

import urdf_scene  # noqa: E402

BOX = '<collision><geometry><box size="0.02 0.02 0.02"/></geometry></collision>'
INERTIAL = '<inertial><mass value="%g"/><inertia ixx="1e-6" ixy="0" ixz="0" iyy="1e-6" iyz="0" izz="1e-6"/></inertial>'


def link(name, mass=0.0216, extra=""):
    return '<link name="%s">%s%s%s</link>' % (name, INERTIAL % mass if mass else "", BOX if mass else "", extra)


def joint(name, kind, parent, child, xyz="0 0 0", rpy="0 0 0", axis=None, limit=None):
    text = '<joint name="%s" type="%s"><parent link="%s"/><child link="%s"/><origin xyz="%s" rpy="%s"/>' % (
        name,
        kind,
        parent,
        child,
        xyz,
        rpy,
    )
    if axis:
        text += '<axis xyz="%s"/>' % axis
    if limit:
        text += '<limit lower="%g" upper="%g" effort="1000" velocity="100"/>' % limit
    return text + "</joint>"


def write(tmp_path, links, joints, sidecar=None, gazebo=""):
    path = tmp_path / "scene.urdf"
    path.write_text(
        '<?xml version="1.0"?><robot name="scene">%s%s%s</robot>' % ("".join(links), "".join(joints), gazebo)
    )
    if sidecar is not None:
        (tmp_path / "scene.urdf.names.json").write_text(json.dumps(dict({"version": 1, "format": "urdf"}, **sidecar)))
    return str(path)


def free(kind, axis, lower=None, upper=None, value=0.0):
    return {
        "type": "free",
        "kind": kind,
        "axis": list(axis),
        "lower": lower,
        "upper": upper,
        "value": value,
        "source": [{"side": "to", "parameter": "p"}],
        "coupling": None,
    }


def a_joint(steps, name="swing"):
    return kinematics.Joint({"name": name, "parent": "frame", "child": "bar", "steps": steps})


def body(
    link_name, pose=((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), frame=((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), **extra
):
    """A sidecar body entry: its link, where it starts and its frame in its link, in mm."""
    entry = {
        "path": [link_name],
        "parts": [],
        "pose": [list(pose[0]), list(pose[1])],
        "frame": [list(frame[0]), list(frame[1])],
    }
    entry.update(extra)
    return entry


#
# The pieces an engine loads
#


def test_a_scene_is_the_welded_piece_and_one_piece_per_free_body(tmp_path):
    """What PartCAD writes for a scene: the world, a table welded to it, two blocks floating off it."""
    path = write(
        tmp_path,
        [link("world", 0), link("table"), link("a"), link("b")],
        [
            joint("world_to_table", "fixed", "world", "table", "0 0 0.4"),
            joint("world_to_a", "floating", "world", "a", "0 0 0.5"),
            joint("world_to_b", "floating", "world", "b", "0.1 0 0.5"),
        ],
        sidecar={
            "names": {},
            "bodies": {
                "table": body("table", pose=((1, 0, 0, 0), (0, 0, 400))),
                "a": body("a", pose=((1, 0, 0, 0), (0, 0, 500))),
                "b": body("b", pose=((1, 0, 0, 0), (100, 0, 500))),
            },
            "joints": {},
        },
    )
    scene = urdf_scene.Scene(path)
    pieces = scene.pieces()
    assert [(piece.root, piece.links, piece.fixed) for piece in pieces] == [
        ("world", ["world", "table"], True),
        ("a", ["a"], False),
        ("b", ["b"], False),
    ]
    assert pieces[2].start[1] == pytest.approx((0.1, 0.0, 0.5))


def test_the_world_with_nothing_welded_to_it_is_no_piece(tmp_path):
    """SAPIEN loads a lone 'world' link as a body of a microgram that falls; PyBullet as a base nobody needs."""
    path = write(tmp_path, [link("world", 0), link("a")], [joint("world_to_a", "floating", "world", "a", "0 0 0.01")])
    assert [(piece.root, piece.fixed) for piece in urdf_scene.Scene(path).pieces()] == [("a", False)]


def test_a_free_root_is_a_piece_at_the_origin_with_its_mechanism_in_it(tmp_path):
    """A lone assembly: PartCAD's URDF has its root body as the root link, its frame the tree's origin."""
    path = write(
        tmp_path,
        [link("base"), link("arm")],
        [joint("swing", "revolute", "base", "arm", "0 0.02 0", axis="0 0 1", limit=(-2, 2))],
    )
    (piece,) = urdf_scene.Scene(path).pieces()
    assert (piece.root, piece.links, piece.fixed, piece.start) == ("base", ["base", "arm"], False, urdf_scene.IDENTITY)


def test_a_floating_child_is_a_free_body_started_where_the_sidecar_says(tmp_path):
    """URDF holds it at its zero, against the body it was connected to; it starts 100 mm up."""
    path = write(
        tmp_path,
        [link("base"), link("block")],
        [joint("loose", "floating", "base", "block", "0 0 0.02")],
        sidecar={
            "names": {},
            "bodies": {"base": body("base"), "block": body("block", pose=((1, 0, 0, 0), (0, 0, 120)))},
            "joints": {},
        },
    )
    pieces = urdf_scene.Scene(path).pieces()
    assert [(piece.root, piece.links) for piece in pieces] == [("base", ["base"]), ("block", ["block"])]
    assert pieces[1].start[1] == pytest.approx((0.0, 0.0, 0.12))


def test_a_body_whose_frame_is_not_its_link_s_starts_its_link_where_that_puts_its_frame(tmp_path):
    frame = (urdf_scene.from_rpy(0, 0, math.pi / 2), (0.0, 0.0, -10.0))
    path = write(
        tmp_path,
        [link("world", 0), link("block")],
        [joint("world_to_block", "floating", "world", "block")],
        sidecar={
            "names": {},
            "bodies": {"block": body("block", pose=((1, 0, 0, 0), (0, 0, 50)), frame=frame)},
            "joints": {},
        },
    )
    scene = urdf_scene.Scene(path)
    (piece,) = scene.pieces()
    # Read back the way a run reads a body off its link, it is where it starts.
    q, t = scene.body_pose("block", piece.start)
    assert t == pytest.approx((0.0, 0.0, 0.05)) and q == pytest.approx((1.0, 0.0, 0.0, 0.0))


def test_a_piece_is_written_with_its_meshes_where_they_were(tmp_path):
    mesh = tmp_path / "scene_meshes" / "a.stl"
    mesh.parent.mkdir()
    mesh.write_bytes(b"\0" * 84)
    visual = '<visual><geometry><mesh filename="scene_meshes/a.stl" scale="0.001 0.001 0.001"/></geometry></visual>'
    path = write(tmp_path, [link("world", 0), link("a", extra=visual)], [joint("world_to_a", "floating", "world", "a")])
    out = tmp_path / "out"
    out.mkdir()
    (piece,) = urdf_scene.Scene(path).write_pieces(str(out))
    written = urdf_scene.Urdf(piece.path)
    assert written.root == "a" and list(written.joints) == []
    ((_origin, geometry, _color),) = written.links["a"].visuals
    assert geometry.filename == str(mesh)
    stripped = urdf_scene.Scene(path).write_pieces(str(out), strip_visuals=True)[0]
    assert urdf_scene.Urdf(stripped.path).links["a"].visuals == []


#
# Where every joint starts, and what it reads
#


def pendulum(tmp_path, value=90.0):
    mapping = kinematics.joint_map(a_joint([free("turn", (0, 0, 1), -120, 120, value=value)]), start=False)
    return write(
        tmp_path,
        [link("world", 0), link("frame"), link("bar")],
        [
            joint("world_to_frame", "fixed", "world", "frame", "0 0 0.4"),
            joint("swing", "revolute", "frame", "bar", "0 0.02 0", axis="0 0 1", limit=(-2.0944, 2.0944)),
        ],
        sidecar={
            "names": {"body": {"subject": "frame", "bar": "bar"}},
            "bodies": {"subject": body("frame"), "bar": body("bar")},
            "joints": {"swing": {"path": ["swing"], "joint": "swing", "map": mapping, "initial": [value]}},
        },
    )


def test_every_joint_starts_at_its_value_in_the_engine_s_units(tmp_path):
    scene = urdf_scene.Scene(pendulum(tmp_path, 90.0))
    assert scene.initial_positions() == {"swing": pytest.approx(math.pi / 2)}


def test_a_joint_is_read_back_under_its_partcad_name_in_degrees(tmp_path):
    scene = urdf_scene.Scene(pendulum(tmp_path))
    reading = scene.joints_reading({"swing": (math.pi / 4, -1.0)})
    assert reading["swing"]["type"] == "revolute"
    assert reading["swing"]["pos"] == pytest.approx(45.0)
    assert reading["swing"]["vel"] == pytest.approx(-math.degrees(1.0))
    assert reading["swing"]["effort"] == 0.0


def test_a_body_is_read_under_its_partcad_name_in_millimetres(tmp_path):
    scene = urdf_scene.Scene(pendulum(tmp_path))
    found = scene.bodies_reading({"world": urdf_scene.IDENTITY, "frame": ((1, 0, 0, 0), (0.0, 0.0, 0.4))})
    assert found == {"subject": {"pos": [0.0, 0.0, 400.0], "quat": [1.0, 0.0, 0.0, 0.0]}}


def test_a_urdf_with_no_sidecar_is_read_under_its_own_names(tmp_path):
    path = write(
        tmp_path,
        [link("base"), link("arm")],
        [
            joint("hinge", "continuous", "base", "arm", axis="0 1 0"),
        ],
    )
    scene = urdf_scene.Scene(path)
    assert scene.initial_positions() == {}
    assert scene.joints_reading({"hinge": (math.pi, 0.5)})["hinge"] == {
        "type": "revolute",
        "pos": pytest.approx(180.0),
        "vel": pytest.approx(math.degrees(0.5)),
        "effort": 0.0,
    }
    assert set(scene.bodies) == {"base", "arm"}


def test_what_an_engine_cannot_run_is_named_by_partcad_s_name(tmp_path):
    path = write(tmp_path, [link("base"), link("plate")], [joint("p", "planar", "base", "plate", axis="0 0 1")])
    (said,) = urdf_scene.Scene(path).refusals(
        ("fixed", "revolute", "continuous", "prismatic"), "PhysX", {"planar": "why"}
    )
    assert "'p'" in said and "'planar'" in said and "PhysX" in said and "why" in said


def test_friction_is_what_the_gazebo_block_states(tmp_path):
    path = write(
        tmp_path,
        [link("a"), link("b")],
        [joint("j", "fixed", "a", "b")],
        gazebo='<gazebo reference="a"><mu1>0.04</mu1></gazebo>',
    )
    urdf = urdf_scene.Urdf(path)
    assert urdf.links["a"].friction == 0.04 and urdf.links["b"].friction is None


#
# How long, under what, and what lifts
#


def test_a_run_asked_for_something_absurd_is_refused_naming_the_parameter():
    with pytest.raises(ValueError, match="'duration'"):
        urdf_scene.run_parameters({"duration": -1}, 0.001)
    with pytest.raises(ValueError, match="'timestep'"):
        urdf_scene.run_parameters({"timestep": 2.0}, 0.001)
    with pytest.raises(ValueError, match="'samples'"):
        urdf_scene.run_parameters({"duration": 0.01, "samples": 100}, 0.001)
    assert urdf_scene.run_parameters({"duration": 1.0}, 0.001) == (1.0, 0.001, 1000, 0)


def test_the_simulation_s_gravity_beats_the_scene_s_which_beats_the_engine_s():
    world = {"world": {"gravity": [2.539, 0, -9.476]}}
    assert urdf_scene.gravity_of(dict(world, gravity=[0, 0, -1.62]))[0] == [0.0, 0.0, -1.62]
    assert urdf_scene.gravity_of(world)[0] == [2.539, 0.0, -9.476]
    assert urdf_scene.gravity_of({})[0] == [0.0, 0.0, -9.81]


def test_a_fluid_lifts_a_body_by_the_weight_of_what_it_displaces_where_it_displaces_it(tmp_path):
    path = write(
        tmp_path,
        [link("world", 0), link("float")],
        [joint("world_to_float", "floating", "world", "float")],
        sidecar={
            "names": {},
            "bodies": {"float": body("float", displacement={"volume": 8000.0, "centerOfVolume": [0.0, 0.0, 6.0]})},
            "joints": {},
        },
    )
    scene = urdf_scene.Scene(path)
    lift = urdf_scene.Buoyancy(scene, {"density": 999.1}, (0.0, 0.0, -9.81))
    force, point = lift.of("float", ((1, 0, 0, 0), (0.0, 0.0, 0.1)))
    assert force == pytest.approx((0.0, 0.0, 999.1 * 8e-6 * 9.81))
    assert point == pytest.approx((0.0, 0.0, 0.106))
    # In a vacuum nothing is lifted, and a body PartCAD could not measure is named.
    assert not urdf_scene.Buoyancy(scene, None, (0.0, 0.0, -9.81))
    blind = urdf_scene.Scene(
        write(
            tmp_path,
            [link("world", 0), link("x")],
            [joint("w", "floating", "world", "x")],
            sidecar={"names": {}, "bodies": {"x": body("x")}, "joints": {}},
        )
    )
    assert urdf_scene.Buoyancy(blind, {"density": 999.1}, (0.0, 0.0, -9.81)).missing == ["x"]


def test_a_load_is_stated_in_partcad_s_units():
    entry = urdf_scene.load("contact", "world", (0.0, 0.0, 0.01), (0.0, 0.0, 0.2), (0.0, 0.0, 0.0), contacts=4)
    assert entry == {
        "kind": "contact",
        "from": "world",
        "at": [0.0, 0.0, 10.0],
        "force": [0.0, 0.0, 0.2],
        "torque": [0.0, 0.0, 0.0],
        "contacts": 4,
    }


def test_the_pose_arithmetic_is_urdf_s():
    """Roll, pitch, yaw are about fixed axes, applied x then y then z."""
    q = urdf_scene.from_rpy(0.0, math.pi / 2, -math.pi / 2)
    # A joint axis along its own Z, under the pendulum's swing origin, is -Y in the world.
    assert urdf_scene.rotate(q, (0.0, 0.0, 1.0)) == pytest.approx((0.0, -1.0, 0.0), abs=1e-12)
    pose = (q, (1.0, 2.0, 3.0))
    assert urdf_scene.compose(pose, urdf_scene.inverse(pose))[1] == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)


#
# The poses PartCAD draws the run from
#


def _feed_asked(tmp_path, rate=25.0):
    """What a PartCAD that draws the run itself asks: a spool, and the feed's kind and rate."""
    spool = tmp_path / "spool"
    spool.mkdir()
    return {"feed": {"spool": str(spool), "kind": "poses", "rate": rate}, "feed_spool": str(spool)}, spool


def _swinging(scene, steps, timestep):
    """A run of the pendulum, as an engine would step it: the frame held up, the bar turning a degree a step."""
    for step in range(steps + 1):
        angle = math.radians(step)
        turn = (math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2))
        poses = {"world": urdf_scene.IDENTITY, "frame": ((1, 0, 0, 0), (0.0, 0.0, 0.4)), "bar": (turn, (0, 0.02, 0.4))}
        yield step * timestep, poses, {"swing": (math.pi / 2 + angle, 1.0)}


def test_a_feed_hands_over_every_body_under_partcad_s_name_at_its_rate(tmp_path):
    feed = pytest.importorskip("feed", reason="this PartCAD has no feeds")
    asked, spool = _feed_asked(tmp_path)
    scene = urdf_scene.Scene(pendulum(tmp_path))
    poses_feed = urdf_scene.Feed(scene, asked, 0.01, (0.0, 0.0, -9.81), 0.2)
    assert poses_feed
    for simulated, poses, values in _swinging(scene, 20, 0.01):
        poses_feed.watch(simulated, poses, values)

    names = sorted(os.listdir(spool))
    # One frame every 1/25 s from nought: at 0, 0.04, ... 0.2 -- the first step at or past each instant.
    assert names == ["frame-%08d.json" % k for k in range(6)] + ["manifest.json"]
    frames = [feed.decode_frame((spool / name).read_bytes(), k) for k, name in enumerate(names[:-1])]
    assert [frame["time"] for frame in frames] == pytest.approx([0.0, 0.04, 0.08, 0.12, 0.16, 0.2])
    # What a reading says of each body, in millimetres, under PartCAD's names.
    assert frames[0]["bodies"] == scene.bodies_reading(next(_swinging(scene, 0, 0.01))[1])
    assert frames[0]["bodies"]["subject"] == {"pos": [0.0, 0.0, 400.0], "quat": [1.0, 0.0, 0.0, 0.0]}
    # And each joint's position as its reading says it: degrees, from PartCAD's zero.
    assert [frame["joints"]["swing"] for frame in frames] == pytest.approx([90.0, 94.0, 98.0, 102.0, 106.0, 110.0])
    assert poses_feed.problem is None


def test_the_manifest_says_the_ground_the_engine_added_and_what_the_run_was(tmp_path):
    feed = pytest.importorskip("feed", reason="this PartCAD has no feeds")
    asked, spool = _feed_asked(tmp_path)
    scene = urdf_scene.Scene(pendulum(tmp_path))
    urdf_scene.Feed(scene, asked, 0.0005, (0.0, 0.0, -1.62), 3.0)

    manifest = feed.decode_manifest((spool / "manifest.json").read_bytes())
    assert manifest["bodies"] == ["bar", "subject"]
    assert manifest["added"] == [
        {"kind": "plane", "origin": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "name": "ground"}
    ]
    assert manifest["timestep"] == 0.0005 and manifest["gravity"] == [0.0, 0.0, -1.62] and manifest["duration"] == 3.0
    # A run on no ground says it added none.
    (tmp_path / "bare").mkdir()
    asked, spool = _feed_asked(tmp_path / "bare")
    urdf_scene.Feed(scene, asked, 0.001, (0.0, 0.0, -9.81), 1.0, ground=False)
    assert feed.decode_manifest((spool / "manifest.json").read_bytes())["added"] == []


def test_a_run_asked_for_no_feed_writes_none(tmp_path):
    spool = tmp_path / "spool"
    spool.mkdir()
    scene = urdf_scene.Scene(pendulum(tmp_path))
    poses_feed = urdf_scene.Feed(scene, {"scene_file": "scene.urdf"}, 0.01, (0.0, 0.0, -9.81), 0.1)
    assert not poses_feed
    for simulated, poses, values in _swinging(scene, 10, 0.01):
        poses_feed.watch(simulated, poses, values)
    assert os.listdir(spool) == [] and poses_feed.problem is None


def test_a_partcad_from_before_feeds_is_answered_as_it_always_was(tmp_path, monkeypatch):
    """No 'feed' module to import: no producer, whatever the request holds."""
    import builtins

    real = builtins.__import__

    def without_feed(name, *args, **kwargs):
        if name == "feed":
            raise ImportError("no feed here")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_feed)
    asked, spool = _feed_asked(tmp_path)
    assert urdf_scene.feed_producer(asked) is None
    assert not urdf_scene.Feed(urdf_scene.Scene(pendulum(tmp_path)), asked, 0.01, (0, 0, -9.81), 0.1)
    assert os.listdir(spool) == []


def test_a_joint_that_cannot_be_read_is_said_once_and_the_frames_go_on(tmp_path, monkeypatch):
    feed = pytest.importorskip("feed", reason="this PartCAD has no feeds")
    asked, spool = _feed_asked(tmp_path)
    scene = urdf_scene.Scene(pendulum(tmp_path))
    calls = []

    def broken(*args, **kwargs):
        calls.append(args)
        raise ValueError("no such map")

    monkeypatch.setattr(scene, "joints_reading", broken)
    poses_feed = urdf_scene.Feed(scene, asked, 0.01, (0.0, 0.0, -9.81), 0.1)
    for simulated, poses, values in _swinging(scene, 10, 0.01):
        poses_feed.watch(simulated, poses, values)

    frames = [feed.decode_frame((spool / n).read_bytes()) for n in sorted(os.listdir(spool)) if n.startswith("frame")]
    assert len(frames) == 3 and all("joints" not in frame for frame in frames) and len(calls) == 1
    assert poses_feed.problem == "the feed's frames say no joints: ValueError: no such map"


def test_a_spool_that_cannot_be_written_stops_the_feed_and_says_why(tmp_path):
    pytest.importorskip("feed", reason="this PartCAD has no feeds")
    asked, spool = _feed_asked(tmp_path)
    scene = urdf_scene.Scene(pendulum(tmp_path))
    poses_feed = urdf_scene.Feed(scene, asked, 0.01, (0.0, 0.0, -9.81), 0.1)
    spool.rename(tmp_path / "gone")
    for simulated, poses, values in _swinging(scene, 10, 0.01):
        poses_feed.watch(simulated, poses, values)
    assert "the feed stopped at frame 0" in poses_feed.problem


def test_a_position_is_a_number_or_one_per_parameter():
    reading = {
        "swing": {"type": "revolute", "pos": 30.0, "vel": 1.0},
        "slide": {"type": "free", "pos": {"moveZ": 2.0, "moveX": 1.0}},
        "ball": {"type": "ball", "quat": [1, 0, 0, 0]},
    }
    assert urdf_scene.frame_joints(reading) == {"swing": 30.0, "slide": [1.0, 2.0]}


#
# What a run keeps
#


def _a_run(directory, meshes="scene_meshes"):
    """A run's directory as PartCAD and a plugin leave it: the scene, its meshes and names, its pieces, pictures."""
    (directory / meshes).mkdir(parents=True)
    (directory / meshes / "frame.stl").write_bytes(b"solid frame\nendsolid frame\n")
    (directory / meshes / "bar.stl").write_bytes(b"solid bar\nendsolid bar\n")
    mesh = '<visual><geometry><mesh filename="%s/%s.stl" scale="0.001 0.001 0.001"/></geometry></visual>'
    scene = write(
        directory,
        [
            link("world", 0),
            link("frame", extra=mesh % (meshes, "frame")),
            link("bar", extra=(mesh % (meshes, "bar")) * 2),
        ],
        [joint("world_to_frame", "fixed", "world", "frame"), joint("swing", "revolute", "frame", "bar", axis="0 0 1")],
        sidecar={"names": {}, "bodies": {}, "joints": {}},
    )
    (directory / "scene_piece_0.urdf").write_text("<robot/>")
    (directory / "snapshot-before.png").write_bytes(b"\x89PNG")
    (directory / "isaac.log").write_text("started\n")
    return scene


def _kept(directory):
    return json.loads((directory / "record.json").read_text())["kept"]


def test_a_run_keeps_its_scene_its_meshes_and_its_names_and_nothing_else(tmp_path):
    pytest.importorskip("record", reason="this PartCAD has no record writer")
    scene = _a_run(tmp_path)
    warnings = []

    assert urdf_scene.keep({"record": str(tmp_path)}, scene, warnings) == ["urdf"]

    # Listed where they are: the run's directory is the record, and nothing is copied.
    assert _kept(tmp_path) == {
        "urdf": ["scene.urdf", "scene_meshes/frame.stl", "scene_meshes/bar.stl", "scene.urdf.names.json"]
    }
    assert sorted(os.listdir(tmp_path)) == sorted(
        ["scene.urdf", "scene_meshes", "scene.urdf.names.json", "scene_piece_0.urdf", "snapshot-before.png"]
        + ["isaac.log", "record.json"]
    )
    assert warnings == []


def test_the_meshes_are_kept_where_the_export_put_them(tmp_path):
    pytest.importorskip("record", reason="this PartCAD has no record writer")
    scene = _a_run(tmp_path, meshes="assets/parts")
    urdf_scene.keep({"record": str(tmp_path)}, scene, [])
    assert _kept(tmp_path)["urdf"][1:3] == ["assets/parts/frame.stl", "assets/parts/bar.stl"]


def test_a_plugin_keeps_what_else_it_wrote_beside_the_scene(tmp_path):
    pytest.importorskip("record", reason="this PartCAD has no record writer")
    scene = _a_run(tmp_path)
    kept = urdf_scene.keep({"record": str(tmp_path)}, scene, [], log=[str(tmp_path / "isaac.log")])
    assert kept == ["log", "urdf"] and _kept(tmp_path)["log"] == ["isaac.log"]


def test_a_mesh_reached_through_a_link_is_not_kept_and_is_said(tmp_path):
    pytest.importorskip("record", reason="this PartCAD has no record writer")
    elsewhere = tmp_path / "elsewhere"
    run = tmp_path / "run"
    run.mkdir()
    scene = _a_run(elsewhere)
    os.rename(scene, run / "scene.urdf")
    os.rename(elsewhere / "scene.urdf.names.json", run / "scene.urdf.names.json")
    os.symlink(elsewhere / "scene_meshes", run / "scene_meshes")
    warnings = []

    urdf_scene.keep({"record": str(run)}, str(run / "scene.urdf"), warnings)

    assert _kept(run) == {"urdf": ["scene.urdf", "scene.urdf.names.json"]}
    assert warnings == [
        "'scene_meshes/%s.stl' is not kept for 'pc qual sim export': scene_meshes is a link, which a record does not"
        " keep" % name
        for name in ("frame", "bar")
    ]


def test_a_run_asked_for_no_record_keeps_nothing(tmp_path):
    scene = _a_run(tmp_path)
    assert urdf_scene.keep({"scene_file": scene}, scene, []) == []
    assert not (tmp_path / "record.json").exists()


def test_what_cannot_be_kept_is_said_and_costs_the_run_nothing(tmp_path):
    pytest.importorskip("record", reason="this PartCAD has no record writer")
    (tmp_path / "scene.urdf").write_text("<robot")
    warnings = []
    assert urdf_scene.keep({"record": str(tmp_path)}, str(tmp_path / "scene.urdf"), warnings) == []
    assert len(warnings) == 1 and warnings[0].startswith("what the run used could not be kept")


def test_what_a_scene_refers_to_is_read_from_it(tmp_path):
    """Each mesh and texture beside the URDF, by its own path, once, in order; no URL, nothing outside its directory."""
    scene = tmp_path / "scene.urdf"
    scene.write_text(
        '<robot><link name="a"><visual><geometry><mesh filename="m/one.stl"/></geometry>'
        '<material name="x"><texture filename="t/wood.png"/></material></visual>'
        '<collision><geometry><mesh filename="m/one.stl"/></geometry></collision></link>'
        '<link name="b"><visual><geometry><mesh filename="./m/../m/two.stl"/></geometry></visual>'
        '<visual><geometry><mesh filename="package://robot/three.stl"/></geometry></visual>'
        '<visual><geometry><mesh filename="file:///abs/four.stl"/></geometry></visual>'
        '<visual><geometry><mesh filename="/abs/five.stl"/></geometry></visual>'
        '<visual><geometry><mesh filename="../outside.stl"/></geometry></visual></link></robot>'
    )
    assert urdf_scene.referenced(str(scene)) == [
        os.path.join("m", "one.stl"),
        os.path.join("t", "wood.png"),
        os.path.join("m", "two.stl"),
    ]


def test_every_copy_of_this_file_is_this_file():
    """Kept identical in every plugin that carries it, as 'snapshot_raster.py' is (see 'copy.sh')."""
    here = os.path.dirname(os.path.abspath(__file__))
    shared = os.path.join(here, os.pardir, "_shared", "urdf_scene.py")
    if not os.path.isfile(shared):
        pytest.skip("no shared copy beside this checkout to compare with")
    with open(shared, "rb") as a, open(os.path.join(here, "urdf_scene.py"), "rb") as b:
        assert a.read() == b.read(), "urdf_scene.py differs from _shared/urdf_scene.py: run _shared/copy.sh"
