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


def test_every_copy_of_this_file_is_this_file():
    """Kept identical in every plugin that carries it, as 'snapshot_raster.py' is (see 'copy.sh')."""
    here = os.path.dirname(os.path.abspath(__file__))
    shared = os.path.join(here, os.pardir, "_shared", "urdf_scene.py")
    if not os.path.isfile(shared):
        pytest.skip("no shared copy beside this checkout to compare with")
    with open(shared, "rb") as a, open(os.path.join(here, "urdf_scene.py"), "rb") as b:
        assert a.read() == b.read(), "urdf_scene.py differs from _shared/urdf_scene.py: run _shared/copy.sh"
