#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""The PyBullet simulation plugin: a PartCAD scene run in Bullet (see 'partcad.yaml' beside this file).

Runs a scene under gravity for a while and says where everything ended up,
what every joint read and what acted on every body -- the same reading the
MuJoCo, Gazebo and SAPIEN plugins report, so that one ``validation:`` reads the
same against each.

The scene arrives as **URDF**, written by PartCAD's own exporter, with the
names sidecar beside it (``formatOptions: {names_file: true}``) that says what
a URDF cannot; the scene's gravity and the fluid it is filled with arrive in the
request as ``world``. Everything about the URDF and the sidecar that is not
Bullet is 'urdf_scene.py', the same file in every PartCAD plugin whose engine
reads URDF. What is here is Bullet's side of it, through PyBullet, in a
physics server of its own with no window (``DIRECT``), so that two runs on one
machine never share one.

**What Bullet is told, and why.** PyBullet gives a model Bullet's defaults
where the URDF states nothing, and several of them are physics nobody asked
for; each is set to what PartCAD's model says instead:

* every joint's motor is off. PyBullet holds every joint still with a velocity
  motor until told otherwise, so a pendulum loaded as it is never swings;
* a joint's ``<dynamics friction>`` -- a constant N*m or N -- is a velocity
  motor that aims for nought with no more than that much to give, which is
  Bullet's own way of stating a dry friction; its ``<dynamics damping>`` is
  Bullet's joint damping, N*m*s/rad or N*s/m;
* every link's linear and angular damping is nought, where Bullet's is 0.04;
* inertia is the URDF's, where PyBullet would otherwise work it out from the
  collision shape (``URDF_USE_INERTIA_FROM_FILE``): a pendulum loaded without it
  swings at 564 deg/s through the bottom, not 567.41;
* every body's friction is the coefficient PartCAD wrote for it (URDF's
  ``<gazebo><mu1>``), and 1.0 where it states none -- MuJoCo's default.
  **Bullet multiplies the two sides of a contact**, where MuJoCo takes the
  larger, Gazebo's DART the smaller and PhysX their mean: so a body on the
  ground (1.0) meets it at its own coefficient, and two bodies of one material
  at that coefficient squared -- PTFE on PTFE (0.04) at 0.0016, aluminium on
  aluminium (1.05) at 1.1;
* the collision margin is nought, where Bullet's is a millimetre: a mesh
  collides as its convex hull grown by the margin, so a 20 mm block set down on
  the floor rested a millimetre above it;
* nothing sleeps: a body Bullet deactivates stops being simulated until
  something wakes it.

Each mesh collides as its convex hull, which is what Bullet collides a mesh of
a moving body as.

**What the run reads.** ``bodies``, ``joints`` and, unless ``loads: false``,
what acts on each body: its weight, every contact (Bullet's contact points,
each one's normal force and its two friction forces), the force and moment each
joint passes it, a weld to the world, and a fluid's lift. A joint's load is
Bullet's reaction -- which PyBullet states in the child link's frame, its
moment about the child's centre of mass, and which is the constraint alone --
with what the joint applies along its own freedom added: its friction motor and
its damping. Those add up to the body's mass times its acceleration, read as
the change of its velocity over the step that ended at the reading.

**A fluid** is lift and nothing else, as in the SAPIEN plugin: Archimedes at
every body's centre of buoyancy, from what PartCAD says it displaces, and a
warning that the drag is not modelled.

**What PyBullet cannot run is refused before anything is stepped**: URDF's
``planar`` joint, which Bullet builds with in-plane axes and an order of its own
that PartCAD's joint map does not say how to read back, and a ``mimic``.
PartCAD's own exporter already refuses a cylindrical, screw, universal, ball or
composite joint. MuJoCo runs all of them.

**A run is bounded** as the MuJoCo plugin bounds one: refused before it starts
when what it asks for is absurd, stopped a little before the wall-clock budget,
saying how far it got, and stopped at once when Bullet's state stops being a
number.
"""

import os
import sys
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import urdf_scene  # noqa: E402

ENGINE = "PyBullet (Bullet)"

# The step Bullet takes when the run states none, in seconds: a millisecond,
# where PyBullet's own is 1/240 s.
DEFAULT_TIMESTEP = 0.001

# The collision margin every shape is given, in metres: nought, where Bullet's
# is a millimetre that every convex hull is grown by.
DEFAULT_COLLISION_MARGIN = 0.0

SUPPORTED = ("fixed", "revolute", "continuous", "prismatic")
UNSUPPORTED_WHY = {
    "planar": "Bullet builds it with in-plane axes and an order of its own, which PartCAD's joint map does not say how"
    " to read back",
}
WAYS_ON = (
    "Simulate it in MuJoCo (sim-mujoco), which runs every joint PartCAD has, or model the body the joint abstracts"
    " and join it by revolute and prismatic joints"
)


# What this plugin says it can do, when PartCAD asks ('"api": "caps"', see
# 'wrappers/wrapper_simulate.py' in PartCAD): friction one coefficient a part,
# which is all a URDF states of it -- Bullet could take one a face, and a URDF
# collides each part as one shape with one material.
CAPS = {"friction": ["part"]}


def process(path, request):
    if request.get("api") == "caps":
        return {"success": True, "caps": CAPS}
    started = time.monotonic()
    import pybullet

    return run(pybullet, path, request, started)


def _xyzw(q):
    return (q[1], q[2], q[3], q[0])


def _wxyz(q):
    return (float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def _pose(position, orientation):
    return (_wxyz(orientation), tuple(float(v) for v in position))


class Model:
    """The scene as Bullet holds it: every link's body and index, every joint's."""

    def __init__(self, p, client, world, pieces, warnings, margin):
        self.p = p
        self.client = client
        self.world = world
        # Link name -> (Bullet body, link index: -1 for a body's base).
        self.links = {}
        # URDF joint name -> (Bullet body, joint index, joint type, axis in its link's frame).
        self.joints = {}
        # Link name -> the URDF joint name it hangs from, inside one Bullet body.
        self.parent_joint = {}
        # Bullet body -> the PartCAD link of its base, for the contact report.
        self.bodies = {}
        # URDF joint -> its friction, N*m or N (what its motor may give) and damping.
        self.friction = {}
        self.damping = {}
        initial = world.initial_positions()
        flags = p.URDF_USE_INERTIA_FROM_FILE
        for piece in pieces:
            position, orientation = piece.start[1], _xyzw(piece.start[0])
            body = p.loadURDF(
                piece.path,
                basePosition=list(position),
                baseOrientation=list(orientation),
                useFixedBase=piece.fixed,
                flags=flags,
                physicsClientId=client,
            )
            base = p.getBodyInfo(body, physicsClientId=client)[0].decode()
            self.links[base] = (body, -1)
            self.bodies[body] = base
            p.changeDynamics(body, -1, activationState=p.ACTIVATION_STATE_DISABLE_SLEEPING, physicsClientId=client)
            for index in range(p.getNumJoints(body, physicsClientId=client)):
                info = p.getJointInfo(body, index, physicsClientId=client)
                name, kind, child = info[1].decode(), info[2], info[12].decode()
                self.links[child] = (body, index)
                self.parent_joint[child] = name
                self.joints[name] = (body, index, kind, tuple(float(v) for v in info[13]))
                stated = world.urdf.joints.get(name)
                friction = float(stated.friction or 0.0) if stated is not None else 0.0
                damping = float(stated.damping or 0.0) if stated is not None else 0.0
                self.friction[name] = friction
                self.damping[name] = damping
                p.enableJointForceTorqueSensor(body, index, True, physicsClientId=client)
                if kind in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
                    p.setJointMotorControl2(
                        body, index, p.VELOCITY_CONTROL, targetVelocity=0.0, force=friction, physicsClientId=client
                    )
                    p.changeDynamics(body, index, jointDamping=damping, physicsClientId=client)
                    if name in initial:
                        p.resetJointState(body, index, float(initial[name]), 0.0, physicsClientId=client)
        for name, (body, index) in self.links.items():
            link = world.urdf.links.get(name)
            friction = link.friction if link is not None and link.friction is not None else urdf_scene.DEFAULT_FRICTION
            p.changeDynamics(
                body,
                index,
                lateralFriction=float(friction),
                rollingFriction=0.0,
                spinningFriction=0.0,
                restitution=0.0,
                linearDamping=0.0,
                angularDamping=0.0,
                collisionMargin=margin,
                physicsClientId=client,
            )
        self.previous = {}

    # Where everything is

    def state(self, name):
        """(link frame pose, centre of mass, linear velocity of it, angular velocity), metres and seconds, world."""
        p, client = self.p, self.client
        body, index = self.links[name]
        if index < 0:
            com, orientation = p.getBasePositionAndOrientation(body, physicsClientId=client)
            info = p.getDynamicsInfo(body, -1, physicsClientId=client)
            inertial = _pose(info[3], info[4])
            frame = urdf_scene.compose(_pose(com, orientation), urdf_scene.inverse(inertial))
            linear, angular = p.getBaseVelocity(body, physicsClientId=client)
        else:
            found = p.getLinkState(
                body, index, computeLinkVelocity=1, computeForwardKinematics=1, physicsClientId=client
            )
            com = found[0]
            frame = _pose(found[4], found[5])
            linear, angular = found[6], found[7]
        return (
            frame,
            tuple(float(v) for v in com),
            tuple(float(v) for v in linear),
            tuple(float(v) for v in angular),
        )

    def link_poses(self):
        poses = {urdf_scene.WORLD: urdf_scene.IDENTITY}
        for name in self.links:
            poses[name] = self.state(name)[0]
        return poses

    def mass(self, name):
        body, index = self.links[name]
        return float(self.p.getDynamicsInfo(body, index, physicsClientId=self.client)[0])

    def frame_twist(self, name):
        frame, com, v, w = self.state(name)
        origin = self.world.body_pose(name, frame)[1]
        arm = (origin[0] - com[0], origin[1] - com[1], origin[2] - com[2])
        spin = urdf_scene.cross(w, arm)
        return ((v[0] + spin[0], v[1] + spin[1], v[2] + spin[2]), w)

    def joint_values(self):
        values = {}
        for name, (body, index, kind, _axis) in self.joints.items():
            if kind not in (self.p.JOINT_REVOLUTE, self.p.JOINT_PRISMATIC):
                continue
            position, velocity = self.p.getJointState(body, index, physicsClientId=self.client)[0:2]
            values[name] = (float(position), float(velocity))
        return values

    def finite(self):
        for name in self.links:
            frame, com, v, w = self.state(name)
            if not all(urdf_scene.finite(values) for values in (frame[0], frame[1], com, v, w)):
                return name
        return None


def snapshot(model, simulated, timestep, gravity, buoyancy, applied, loads):
    """One reading: 'time', 'bodies', 'joints', and with 'loads' what acts on every body."""
    world = model.world
    poses = model.link_poses()
    body_poses, body_twists = {}, {}
    for link, pose in poses.items():
        if link in world.body_of_link and link in model.links:
            body_poses[world.body(link)] = world.body_pose(link, pose)
            body_twists[world.body(link)] = model.frame_twist(link)
    reading = {
        "time": float(simulated),
        "bodies": world.bodies_reading(poses),
        "joints": world.joints_reading(model.joint_values(), body_poses, body_twists),
    }
    if loads:
        for body, said in body_loads(model, poses, timestep, gravity, buoyancy, applied).items():
            if body in reading["bodies"]:
                reading["bodies"][body].update(said)
    return reading


def body_loads(model, poses, timestep, gravity, buoyancy, applied):
    """PartCAD body -> its mass, centre of mass, accelerations and loads, from Bullet's state after the last step."""
    import numpy

    p, client, world = model.p, model.client, model.world
    loads = {body: [] for body in world.bodies}
    found = {}

    # What each joint passes from the body above to the body below.
    for link, joint_name in model.parent_joint.items():
        stated = world.urdf.joints.get(joint_name)
        if stated is None or link not in world.body_of_link or stated.type == "floating":
            continue
        body, index, kind, axis = model.joints[joint_name]
        position, velocity, reaction, motor = p.getJointState(body, index, physicsClientId=client)
        frame, com, _v, _w = model.state(link)
        rotation = frame[0]
        force = urdf_scene.rotate(rotation, reaction[0:3])
        # PyBullet states the constraint's moment about the child's centre of
        # mass; restated about the joint's anchor, the child link's frame.
        torque = urdf_scene.moved(urdf_scene.rotate(rotation, reaction[3:6]), force, com, frame[1])
        if kind in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
            # What the joint applies along its own freedom, which the reaction
            # leaves out: its friction motor, and its damping.
            along = float(motor) - model.damping[joint_name] * float(velocity)
            direction = urdf_scene.rotate(rotation, axis)
            if kind == p.JOINT_REVOLUTE:
                torque = tuple(t + along * d for t, d in zip(torque, direction))
            else:
                force = tuple(f + along * d for f, d in zip(force, direction))
        child = world.body(link)
        parent = world.body(stated.parent)
        if stated.type == "fixed":
            at = world.body_pose(link, frame)[1]
            torque = urdf_scene.moved(torque, force, frame[1], at)
            entry_kind, extra = "fixed", {}
        else:
            at = frame[1]
            entry_kind = "joint"
            extra = {"joint": world.mapped.get(joint_name, (joint_name, joint_name))[1]}
        loads[child].append(urdf_scene.load(entry_kind, parent, at, force, torque, **extra))
        if parent in loads:
            loads[parent].append(
                urdf_scene.load(entry_kind, child, at, tuple(-v for v in force), tuple(-v for v in torque), **extra)
            )

    # Every contact, as Bullet stores it: the force on its first body is the
    # normal force along the normal and the two friction forces along their
    # directions, and its second body feels the reverse. Asked one body at a
    # time, PyBullet turns the normal round for whichever is second and not the
    # friction, so they are asked for all at once.
    names = {}
    for name, (body, index) in model.links.items():
        names[(body, index)] = world.body(name)
    pairs = {}
    for point in p.getContactPoints(physicsClientId=client):
        first = names.get((point[1], point[3]), urdf_scene.WORLD)
        second = names.get((point[2], point[4]), urdf_scene.WORLD)
        force = (
            point[9] * numpy.array(point[7], dtype=float)
            + point[10] * numpy.array(point[11], dtype=float)
            + point[12] * numpy.array(point[13], dtype=float)
        )
        if not force.any():
            continue
        where = numpy.array(point[5], dtype=float)
        for body, other, sign in ((first, second, 1.0), (second, first, -1.0)):
            if body not in loads:
                continue
            entry = pairs.setdefault((body, other), [numpy.zeros(3), numpy.zeros(3), numpy.zeros(3), 0.0, 0])
            entry[0] += sign * force
            entry[1] += sign * numpy.cross(where, force)
            magnitude = float(numpy.linalg.norm(force))
            entry[2] += magnitude * where
            entry[3] += magnitude
            entry[4] += 1
    for (body, other), (force, moment, weighted, weight, count) in sorted(pairs.items()):
        at = weighted / weight
        loads[body].append(
            urdf_scene.load("contact", other, at, force, moment - numpy.cross(at, force), contacts=count)
        )

    for body, entry in world.bodies.items():
        link = entry["link"]
        if link not in model.links:
            continue
        frame, com, v, w = model.state(link)
        mass = model.mass(link)
        loads[body].append(urdf_scene.load("gravity", body, com, tuple(mass * g for g in gravity), (0.0, 0.0, 0.0)))
        if body in applied:
            force, _where_it_was = applied[body]
            lifted = buoyancy.of(body, world.body_pose(link, frame))
            point = lifted[1] if lifted is not None else _where_it_was
            loads[body].append(urdf_scene.load("buoyancy", body, point, force, (0.0, 0.0, 0.0)))
        before = model.previous.get(link, (v, w))
        acc = tuple((a - b) / timestep for a, b in zip(v, before[0]))
        angacc = tuple((a - b) / timestep for a, b in zip(w, before[1]))
        stated = world.urdf.parent_joint.get(link)
        if stated is not None and stated.parent == urdf_scene.WORLD and stated.type == "fixed":
            acc = angacc = (0.0, 0.0, 0.0)
        found[body] = urdf_scene.body_reading(mass, com, acc, w, angacc, loads[body])
    return found


def remember_velocities(model):
    model.previous = {}
    for name in model.links:
        _frame, _com, v, w = model.state(name)
        model.previous[name] = (v, w)


def _margin(request):
    value = request.get("collision_margin")
    if value is None:
        return DEFAULT_COLLISION_MARGIN
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 0.1:
        raise ValueError("'collision_margin' is %r: Bullet takes a margin from 0 to 0.1 m" % (value,))
    return float(value)


def run(p, path, request, started):
    scene_file = request["scene_file"]
    world = urdf_scene.Scene(scene_file)
    refused = world.refusals(SUPPORTED, ENGINE, UNSUPPORTED_WHY)
    for name, joint in world.urdf.joints.items():
        if joint.mimic is not None:
            refused.append("the joint '%s' mimics another, which this plugin does not run" % name)
    children = {joint.child for joint in world.urdf.joints.values()}
    for name, link in world.urdf.links.items():
        if name != urdf_scene.WORLD and not link.mass and name in children:
            refused.append("the link '%s' has no <inertial>, which only a URDF written for its kinematics has" % name)
    if refused:
        raise urdf_scene.Refused("%s cannot run this scene: %s. %s" % (ENGINE, "; ".join(refused), WAYS_ON))

    duration, timestep, planned, samples = urdf_scene.run_parameters(request, DEFAULT_TIMESTEP)
    gravity, gravity_from = urdf_scene.gravity_of(request)
    medium = urdf_scene.medium_of(request)
    margin = _margin(request)
    warnings, notes = [], []

    # A physics server of this run's own, with no window: two runs on one
    # machine never share one.
    client = p.connect(p.DIRECT)
    try:
        p.setGravity(*gravity, physicsClientId=client)
        p.setTimeStep(timestep, physicsClientId=client)
        if request.get("ground", True) is not False:
            plane = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=client)
            ground = p.createMultiBody(0, plane, physicsClientId=client)
            p.changeDynamics(
                ground,
                -1,
                lateralFriction=urdf_scene.DEFAULT_FRICTION,
                restitution=0.0,
                collisionMargin=margin,
                physicsClientId=client,
            )
        pieces = world.write_pieces(path or os.path.dirname(scene_file))
        model = Model(p, client, world, pieces, warnings, margin)
        for name, friction in model.friction.items():
            if friction and model.joints[name][2] not in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
                warnings.append("the joint '%s' states a friction, and is no joint Bullet drives: not modelled" % name)

        buoyancy = urdf_scene.Buoyancy(world, medium, gravity)
        if medium:
            warnings.append(
                "Bullet models no fluid: the fluid's lift on each body is applied at its centre of buoyancy, and its"
                " drag is not modelled, so nothing damps a body moving in it"
            )
            if buoyancy.missing:
                warnings.append(
                    "PartCAD could not say what %s displaces, so the fluid lifts none of it"
                    % ", ".join(sorted(buoyancy.missing))
                )

        def lift():
            applied = {}
            if not buoyancy:
                return applied
            for body, entry in world.bodies.items():
                link = entry["link"]
                if link not in model.links:
                    continue
                frame = model.state(link)[0]
                found = buoyancy.of(body, world.body_pose(link, frame))
                if found is None:
                    continue
                force, point = found
                bullet_body, index = model.links[link]
                p.applyExternalForce(
                    bullet_body, index, list(force), list(point), p.WORLD_FRAME, physicsClientId=client
                )
                applied[body] = found
            return applied

        loads = request.get("loads", True) is not False
        simulated = 0.0
        remember_velocities(model)
        applied = lift()
        # Where everything is before anything moves. What acts on it then is
        # what the first step finds -- Bullet works contacts and reactions out
        # only by taking one -- and is added once that step is taken.
        before = snapshot(model, simulated, timestep, gravity, buoyancy, applied, False)
        before_loads = None
        pictures = request.get("snapshot")
        looks = {}
        look = None
        if pictures or request.get("video"):
            try:
                look = urdf_scene.Look(world)
            except Exception as e:  # pylint: disable=broad-except
                warnings.append("the scene could not be read for the pictures: %s: %s" % (type(e).__name__, e))
        if pictures:
            looks["before"] = urdf_scene.look(world, model.link_poses(), warnings, look)
        film = urdf_scene.Film(world, request["video"], duration, warnings) if request.get("video") else None
        if film is not None:
            film.watch(simulated, model.link_poses)
        # The poses a PartCAD that draws the run itself asks for instead of
        # pictures, frame by frame as Bullet steps ('urdf_scene.Feed').
        grounded = request.get("ground", True) is not False
        poses_feed = urdf_scene.Feed(world, request, timestep, gravity, duration, grounded)
        poses_feed.watch(simulated, model.link_poses, model.joint_values)

        trace = []
        interval = duration / (samples + 1) if samples > 0 else None
        next_sample = interval
        guard = urdf_scene.Guard(request, planned, ENGINE, started)
        steps = 0
        while steps < planned:
            if steps:
                applied = lift()
            remember_velocities(model)
            p.stepSimulation(physicsClientId=client)
            steps += 1
            simulated = steps * timestep
            if loads and before_loads is None:
                before_loads = body_loads(model, model.link_poses(), timestep, gravity, buoyancy, applied)
            broken = model.finite()
            if broken is not None:
                raise urdf_scene.Diverged(
                    "%s's simulation diverged at t = %g s: the state of '%s' is not a finite number. A smaller"
                    " 'timestep' and a mass or an inertia that is not near zero are the usual remedies"
                    % (ENGINE, simulated - timestep, world.body(broken))
                )
            guard.check(steps, simulated, duration)
            if film is not None:
                film.watch(simulated, model.link_poses)
            poses_feed.watch(simulated, model.link_poses, model.joint_values)
            if next_sample is not None and simulated >= next_sample - urdf_scene.FRAME_SLACK and len(trace) < samples:
                trace.append(snapshot(model, simulated, timestep, gravity, buoyancy, applied, loads))
                next_sample += interval

        if loads and before_loads:
            for body, said in before_loads.items():
                if body in before["bodies"]:
                    before["bodies"][body].update(said)
        after = snapshot(model, simulated, timestep, gravity, buoyancy, applied, loads)
        if pictures:
            looks["after"] = urdf_scene.look(world, model.link_poses(), warnings, look)

        result = {
            "success": True,
            "before": before,
            "after": after,
            "simulator": "pybullet",
            "engine": "bullet",
            "version": _version(p),
            "duration": duration,
            "timestep": timestep,
            "steps": steps,
            "gravity": [float(v) for v in gravity],
            "units": "mm",
            "collision_margin": margin,
        }
        notes.append("gravity %s m/s^2, from %s" % ([round(v, 6) for v in gravity], gravity_from))
        if medium:
            result["medium"] = {key: medium.get(key) for key in ("material", "density", "viscosity") if key in medium}
        if trace:
            result["samples"] = trace
        if loads and world.parts:
            result["parts"] = world.parts
        drawn = urdf_scene.take_snapshots(path, pictures, looks, warnings)
        if drawn:
            result["snapshots"] = drawn
        if film is not None:
            recorded = film.record(path, guard.deadline, warnings)
            if recorded:
                result["video"] = recorded
        if poses_feed.problem:
            warnings.append(poses_feed.problem)
        # The scene Bullet was started with, kept for 'pc qual sim export -t urdf'.
        urdf_scene.keep(request, scene_file, warnings)
        if warnings:
            result["warnings"] = warnings
        if notes:
            result["notes"] = notes
        return result
    finally:
        p.disconnect(physicsClientId=client)


def _version(p):
    try:
        from importlib import metadata

        return metadata.version("pybullet")
    except Exception:  # pylint: disable=broad-except
        return getattr(p, "__version__", None)
