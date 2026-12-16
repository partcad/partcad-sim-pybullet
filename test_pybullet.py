#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""What a run in Bullet says (see 'simulate_pybullet.py').

The scenes in 'tests/fixtures' are what PartCAD's URDF exporter wrote for a
simulation -- the URDF, its meshes and the names sidecar beside it -- for the
pendulum of PartCAD's 'examples/feature_simulate_joints' welded down in a world
of 9.81 m/s^2, the PTFE stack of 'examples/feature_simulate', and the float of
its tank. What is checked is physics with a known answer: a pendulum released
level passes the bottom at the speed its fall gives it, a quarter period later
than the small-angle formula says; a block on the floor is held up by its
weight; the loads on a moving body add up to its mass times its acceleration; a
float rises at (rho V - m) g / m. None of that is true in the wrong units or
from the wrong start.

PyBullet is needed for all of it, and the whole file is skipped without one; CI
installs it.
"""

import json
import math
import os
import shutil

import pytest

pybullet = pytest.importorskip("pybullet")
pytest.importorskip("kinematics", reason="PartCAD's sandbox helpers ('wrappers') are not installed")

import simulate_pybullet  # noqa: E402
import urdf_scene  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "tests", "fixtures")
G = 9.81

# The pendulum's bar: 300 x 20 x 10 mm about its end. I/m and the distance from
# the axle to its centre of mass.
I_PER_M = 0.3**2 / 3 + 0.01**2 / 12
D = 0.15
BOTTOM_SPEED = math.degrees(math.sqrt(2 * G * D / I_PER_M))  # 567.41 deg/s
BOTTOM_TIME = 1.854075 * math.sqrt(I_PER_M / (G * D))  # 0.26477 s


def run(tmp_path, fixture, **request):
    """Run the plugin on a copy of one fixture, as PartCAD runs it: the scene in the run's own directory."""
    directory = tmp_path / fixture
    shutil.copytree(os.path.join(FIXTURES, fixture), directory)
    request.setdefault("scene_file", str(directory / "scene.urdf"))
    return simulate_pybullet.process(str(directory), request)


def loads_of(reading, body, kind=None, source=None):
    return [
        entry
        for entry in reading["bodies"][body]["loads"]
        if (kind is None or entry["kind"] == kind) and (source is None or entry["from"] == source)
    ]


def total(loads, key="force"):
    return [sum(entry[key][axis] for entry in loads) for axis in range(3)]


EARTH = {"gravity": [0.0, 0.0, -9.81]}


def test_a_pendulum_released_level_passes_the_bottom_at_the_speed_and_the_time_its_fall_gives_it(tmp_path):
    result = run(tmp_path, "pendulum", world=EARTH, duration=0.6, samples=599, timestep=0.0005)
    swing = result["before"]["joints"]["swing"]
    # It starts where the assembly shows it, from the sidecar: a URDF holds it
    # at PartCAD's zero. Bullet keeps its state in double precision, so it
    # reads back exactly.
    assert swing["type"] == "revolute" and swing["pos"] == pytest.approx(90.0, abs=1e-9) and swing["vel"] == 0.0
    samples = result["samples"]
    assert max(abs(s["joints"]["swing"]["vel"]) for s in samples) == pytest.approx(BOTTOM_SPEED, rel=0.001)
    crossing = min(
        a["time"]
        + (b["time"] - a["time"])
        * a["joints"]["swing"]["pos"]
        / (a["joints"]["swing"]["pos"] - b["joints"]["swing"]["pos"])
        for a, b in zip(samples, samples[1:])
        if a["joints"]["swing"]["pos"] > 0 >= b["joints"]["swing"]["pos"]
    )
    assert crossing == pytest.approx(BOTTOM_TIME, rel=0.005)
    # Under PartCAD's names, in PartCAD's units, as a validation reads them.
    assert set(result["before"]["bodies"]) == {"subject", "bar"}
    assert result["before"]["bodies"]["subject"]["pos"] == pytest.approx([0.0, 0.0, 400.0], abs=1e-3)
    assert result["simulator"] == "pybullet" and result["units"] == "mm"


def test_the_joint_carries_the_bar_and_the_weld_carries_everything(tmp_path):
    """At the bottom the axle pulls the bar up by m (g + w^2 r); the frame's weld holds that and the frame's weight."""
    result = run(tmp_path, "pendulum", world=EARTH, duration=0.6, samples=599, timestep=0.0005)
    bottom = max(result["samples"], key=lambda s: abs(s["joints"]["swing"]["vel"]))
    bar = bottom["bodies"]["bar"]
    (held,) = loads_of(bottom, "bar", "joint", "subject")
    assert held["joint"] == "swing"
    omega = math.radians(bottom["joints"]["swing"]["vel"])
    assert held["force"][2] == pytest.approx(bar["mass"] * (G + omega**2 * D), rel=0.01)
    frame = bottom["bodies"]["subject"]
    (weld,) = loads_of(bottom, "subject", "fixed", "world")
    assert weld["force"][2] == pytest.approx(frame["mass"] * G + held["force"][2], rel=0.01)
    # The frame feels the joint the other way.
    (pulled,) = loads_of(bottom, "subject", "joint", "bar")
    assert pulled["force"] == pytest.approx([-v for v in held["force"]])


def test_the_loads_on_a_moving_body_add_up_to_its_mass_times_its_acceleration(tmp_path):
    result = run(tmp_path, "pendulum", world=EARTH, duration=0.6, samples=59, timestep=0.0005)
    for reading in result["samples"][5::10]:
        bar = reading["bodies"]["bar"]
        force = total(bar["loads"])
        expected = [bar["mass"] * a for a in bar["acc"]]
        scale = bar["mass"] * G
        assert all(abs(f - e) < 0.02 * scale for f, e in zip(force, expected)), (reading["time"], force, expected)


def test_a_block_on_the_floor_is_held_up_by_its_weight_and_stays_where_it_was_put(tmp_path):
    result = run(tmp_path, "slippery", world=EARTH, duration=1.0)
    for name in ("bottom", "top"):
        assert result["after"]["bodies"][name]["pos"][2] == pytest.approx(
            result["before"]["bodies"][name]["pos"][2], abs=0.5
        )
    after = result["after"]
    top = after["bodies"]["top"]
    (under_top,) = loads_of(after, "top", "contact", "bottom")
    assert under_top["force"][2] == pytest.approx(top["mass"] * G, rel=0.01)
    (under_bottom,) = loads_of(after, "bottom", "contact", "world")
    assert under_bottom["force"][2] == pytest.approx(2 * top["mass"] * G, rel=0.01)
    assert under_bottom["contacts"] >= 3


def test_in_a_world_tilted_15_degrees_ptfe_slides_off_ptfe(tmp_path):
    """mu 0.04 < tan 15 deg: the top block slides off and falls."""
    result = run(tmp_path, "slippery", world={"gravity": [2.539, 0.0, -9.476]}, duration=1.0)
    before, after = result["before"]["bodies"], result["after"]["bodies"]
    assert before["top"]["pos"][2] - after["top"]["pos"][2] > 5.0


def test_bullet_multiplies_the_two_sides_of_a_contact(tmp_path):
    """A PTFE block alone on the floor (1.0) meets it at 0.04 x 1.0, under tan 15 deg: it slides at g (sin - 0.04 cos).

    Under MuJoCo, which takes the larger of the two, it would meet the floor at
    1.0 and stay; under PhysX, at their mean, 0.52, and stay too.
    """
    directory = tmp_path / "alone"
    shutil.copytree(os.path.join(FIXTURES, "slippery"), directory)
    import re

    urdf = directory / "scene.urdf"
    text = urdf.read_text()
    text = re.sub(r'<link name="top">.*?</link>', "", text, flags=re.S)
    text = re.sub(r'<joint name="world_to_top".*?</joint>', "", text, flags=re.S)
    text = re.sub(r'<gazebo reference="top">.*?</gazebo>', "", text, flags=re.S)
    urdf.write_text(text)
    sidecar = directory / "scene.urdf.names.json"
    data = json.loads(sidecar.read_text())
    data["bodies"].pop("top")
    sidecar.write_text(json.dumps(data))
    t = 0.5
    result = simulate_pybullet.process(
        str(directory), {"scene_file": str(urdf), "world": {"gravity": [2.539, 0.0, -9.476]}, "duration": t}
    )
    slid = (result["after"]["bodies"]["bottom"]["pos"][0] - result["before"]["bodies"]["bottom"]["pos"][0]) / 1000.0
    theta = math.radians(15)
    assert slid == pytest.approx(0.5 * 9.81 * (math.sin(theta) - 0.04 * math.cos(theta)) * t**2, rel=0.01)


def test_the_simulation_s_gravity_beats_the_scene_s(tmp_path):
    result = run(tmp_path, "slippery", world=EARTH, gravity=[0.0, 0.0, -1.62], duration=0.1)
    assert result["gravity"] == [0.0, 0.0, -1.62]
    top = result["after"]["bodies"]["top"]
    (weight,) = loads_of(result["after"], "top", "gravity")
    assert weight["force"][2] == pytest.approx(-1.62 * top["mass"])


def test_a_float_rises_at_the_rate_its_lift_and_its_weight_give_it_and_the_drag_is_said_to_be_missing(tmp_path):
    water = {"gravity": [0.0, 0.0, -9.81], "medium": {"material": "water", "density": 999.1, "viscosity": 0.001138}}
    result = run(tmp_path, "float", world=water, duration=0.2)
    body = result["after"]["bodies"]["subject"]
    assert body["acc"][2] == pytest.approx((999.1 * 8e-6 - 0.003) * G / 0.003, rel=0.01)
    (lift,) = loads_of(result["after"], "subject", "buoyancy")
    assert lift["force"][2] == pytest.approx(999.1 * 8e-6 * G, rel=1e-6)
    assert lift["at"] == pytest.approx(body["com"], abs=1e-3)
    assert any("drag is not modelled" in warning for warning in result["warnings"])
    assert result["medium"]["density"] == 999.1


def test_a_run_that_asks_for_no_loads_reports_poses_alone(tmp_path):
    result = run(tmp_path, "slippery", world=EARTH, duration=0.01, loads=False)
    assert set(result["after"]["bodies"]["top"]) == {"pos", "quat"}


def test_a_run_says_which_body_each_part_is_in(tmp_path):
    result = run(tmp_path, "slippery", world=EARTH, duration=0.01)
    assert {entry["body"] for entry in result["parts"].values()} == {"bottom", "top"}


def test_a_run_asked_for_something_absurd_is_refused_before_anything_is_stepped(tmp_path):
    with pytest.raises(ValueError, match="'duration'"):
        run(tmp_path, "slippery", world=EARTH, duration=-1.0)


def test_a_joint_physx_has_no_joint_for_is_refused_naming_it_and_the_ways_on(tmp_path):
    directory = tmp_path / "planar"
    shutil.copytree(os.path.join(FIXTURES, "pendulum"), directory)
    path = directory / "scene.urdf"
    path.write_text(path.read_text().replace('type="revolute"', 'type="planar"'))
    with pytest.raises(urdf_scene.Refused, match=r"'swing'.*'planar'.*in-plane axes.*MuJoCo"):
        simulate_pybullet.process(str(directory), {"scene_file": str(path), "world": EARTH, "duration": 0.1})


def test_a_run_out_of_time_says_how_far_it_got(tmp_path):
    with pytest.raises(urdf_scene.OutOfTime, match="reached"):
        run(tmp_path, "slippery", world=EARTH, duration=100.0, timeout=0.5)


def test_the_pictures_and_the_video_are_drawn_from_the_scene_s_own_meshes(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    look = {"viewport_origin": [100, -100, 100], "viewport_up": [0, 0, 1]}
    snapshot = dict(look, format="png", files={"before": "before.png", "after": "after.png"}, width=64, height=64)
    video = dict(look, format="webm", file="video.webm", fps=25, width=64, height=48)
    result = run(tmp_path, "slippery", world=EARTH, duration=0.2, snapshot=snapshot, video=video)
    assert result["snapshots"] == {"before": "before.png", "after": "after.png"}
    assert result["video"] == "video.webm"
    directory = tmp_path / "slippery"
    for name in ("before.png", "after.png", "video.webm"):
        assert (directory / name).stat().st_size > 0


def test_asked_what_it_can_do_it_says_friction_one_coefficient_a_part(tmp_path):
    assert simulate_pybullet.process(str(tmp_path), {"api": "caps"}) == {
        "success": True,
        "caps": {"friction": ["part"]},
    }
