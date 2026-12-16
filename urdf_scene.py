#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""What a run of an engine that reads PartCAD's URDF needs, other than the engine.

A simulation plugin whose engine reads URDF declares ``format: urdf`` and
``formatOptions: {names_file: true}``: PartCAD's own URDF exporter writes the
scene, and beside it the names sidecar ('naming' in PartCAD's wrappers), which
says what a URDF cannot -- PartCAD's name for every link and joint, each joint's
map back to PartCAD's units ('kinematics.joint_map()'), the value every joint
starts at ('initial'), where every body starts and where its frame is in its
link ('pose', 'frame'), and what it displaces ('displacement'). The scene's
gravity and the fluid it is filled with, which a URDF cannot hold either, are
in the request ('world'). This module is everything such a plugin does with
those that is not a call into its engine:

* reading the URDF and the sidecar ('Scene'), and splitting the scene into the
  pieces an engine loads one at a time ('Scene.pieces'): the world with what is
  welded to it, and every free body with what hangs off it. A URDF has one
  root, so PartCAD writes every free body of a scene hung off 'world' by a
  'floating' joint, and a floating joint's child off the body it was connected
  to; no engine reads either as a free body -- PyBullet welds it, SAPIEN loads
  'world' itself as a body that falls -- so each is handed over as a URDF of
  its own, started where the sidecar says;
* where every joint starts ('Scene.initial_positions'), which the file holds at
  PartCAD's zero;
* the run's bounds ('run_parameters', 'Guard'), as the MuJoCo plugin bounds a
  run, and the gravity it runs under ('gravity_of');
* the readings, in the vocabulary the plugins PartCAD maintains share (section
  4.2 of PartCAD's docs/design/simulation.md): every body's pose under its
  PartCAD name, every joint read back through its map by PartCAD's own
  'kinematics.reading()', and the loads on every body ('load', 'body_reading');
* a fluid's lift on every body it fills ('Buoyancy'), from the sidecar's
  displacement and the request's medium;
* what the scene looks like, for the pictures and the video ('Look', 'Film'),
  drawn by 'snapshot_raster.py' from the URDF's own meshes.

It is the same file in every plugin that uses it -- the SAPIEN, PyBullet and
Isaac Sim ones -- and is kept identical rather than shared, as
'snapshot_raster.py' is: a plugin is a package of its own and does not reach
into another. Units are the engines' inside (metres, radians, seconds, SI) and
PartCAD's at the boundary (millimetres and degrees), converted here and nowhere
else.
"""

import math
import os
import time
from xml.etree import ElementTree

# Millimetres per metre, degrees per radian: an engine works in metres and
# radians, PartCAD states a length in millimetres and an angle in degrees.
MM_PER_M = 1000.0
DEG_PER_RAD = 180.0 / math.pi

# The link a URDF of several roots hangs them off, and what a load from it --
# a weld, the ground -- names as where it is from.
WORLD = "world"

# What a run is when nothing says otherwise, in seconds of simulated time.
DEFAULT_DURATION = 10.0

# The most steps one run may take, and the most readings it may report: what a
# typo in 'duration', 'timestep' or 'samples' turns into. Refused before
# anything is stepped, as the MuJoCo plugin refuses them.
MAX_STEPS = 50_000_000
MAX_SAMPLES = 10_000

# The longest step taken: a step of more than a second is a typo for one of a
# millisecond.
MAX_TIMESTEP = 1.0

# How much of the wall-clock budget PartCAD hands the run ('timeout') is left
# unused, so that the run stops itself and says how far it got before PartCAD
# stops it and can say only that it did not finish: a tenth, at least one second
# and at most thirty.
BUDGET_MARGIN = 0.1
BUDGET_MARGIN_MIN = 1.0
BUDGET_MARGIN_MAX = 30.0

# The friction a body gets that states none, on both sides of every contact:
# MuJoCo's default, which the MuJoCo plugin documents as what a part that
# states no material gets. A plausible number for metal on metal, and a number
# nobody chose; it is the same in every plugin so that one validation reads the
# same against each.
DEFAULT_FRICTION = 1.0

# How far short of a frame's instant the simulated clock may be and still be
# taken to have reached it: the clock is a sum of steps.
FRAME_SLACK = 1e-9

IDENTITY = ((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


class OutOfTime(Exception):
    """The run used up the time it was allowed, in steps or in wall-clock seconds."""


class Diverged(Exception):
    """The engine's state stopped being a number, so nothing after that instant is a reading."""


class Refused(Exception):
    """The scene holds something this engine cannot run, and nothing was stepped."""


#
# How long, how finely, and under what
#


def _number(name, value):
    if isinstance(value, bool):
        raise ValueError("'%s' is %r, which is not a number" % (name, value))
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError("'%s' is %r, which is not a number" % (name, value))
    if not math.isfinite(value):
        raise ValueError("'%s' is %r, which is not a finite number" % (name, value))
    return value


def run_parameters(request, default_timestep):
    """The run's duration, timestep, number of steps and number of samples, or a ValueError saying which is absurd.

    Refused rather than clamped: a run asked for something it cannot do says
    so, and one that quietly did something else would be validated against a
    run nobody asked for. 'default_timestep' is the plugin's, in seconds.
    """
    duration = request.get("duration")
    duration = DEFAULT_DURATION if duration is None else _number("duration", duration)
    if duration <= 0:
        raise ValueError(
            "'duration' is %g s: a run has to last for some time, or 'before' and 'after' are one reading" % duration
        )
    timestep = request.get("timestep")
    timestep = float(default_timestep) if timestep is None else _number("timestep", timestep)
    if timestep <= 0 or timestep > MAX_TIMESTEP:
        raise ValueError(
            "'timestep' is %g s: it has to be more than nought and at most %g s" % (timestep, MAX_TIMESTEP)
        )
    steps = int(math.ceil(duration / timestep - 1e-9))
    if steps > MAX_STEPS:
        raise ValueError(
            "'duration' of %g s at a 'timestep' of %g s is %d steps, more than the %d a run may take."
            " Shorten the duration or lengthen the step" % (duration, timestep, steps, MAX_STEPS)
        )
    samples = request.get("samples")
    samples = 0 if samples is None else _number("samples", samples)
    if samples != int(samples) or samples < 0:
        raise ValueError("'samples' is %g: it is a number of readings, a whole number from nought up" % samples)
    samples = int(samples)
    if samples > min(MAX_SAMPLES, steps):
        raise ValueError(
            "'samples' is %d, more than the %d readings a run of %d steps can report"
            % (samples, min(MAX_SAMPLES, steps), steps)
        )
    return duration, timestep, steps, samples


def budget_of(request):
    """The wall-clock seconds PartCAD gives the run ('timeout'), or None for no budget."""
    value = request.get("timeout")
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


class Guard:
    """What stops a run that will not end: a count of steps and a wall-clock deadline.

    The deadline is the budget PartCAD gave the run, less 'BUDGET_MARGIN', from
    when the script started. PartCAD stops the run itself at the budget; this is
    the second line, and the one that can say how far the run got.
    """

    def __init__(self, request, steps, engine, started=None):
        started = time.monotonic() if started is None else started
        budget = budget_of(request)
        if budget is None:
            self.budget = self.deadline = None
        else:
            margin = min(BUDGET_MARGIN_MAX, max(BUDGET_MARGIN_MIN, BUDGET_MARGIN * budget))
            self.budget = budget
            self.deadline = started + (budget - margin if budget > margin else budget / 2.0)
        self.engine = engine
        self.started = started
        self.planned = steps
        self.limit = 2 * steps + 10

    def check(self, steps, simulated, duration):
        """Raise 'OutOfTime' when the run has taken too many steps or too long."""
        if steps > self.limit:
            raise OutOfTime(
                "%s took %d steps without reaching %g s (the duration takes %d); it reached %g s"
                % (self.engine, steps, duration, self.planned, simulated)
            )
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise OutOfTime(
                "%s reached %g s of the %g s asked for in %.1f s of wall-clock time, and the run's budget is %g s:"
                " it was stopped so that it could say so. Give it longer with 'timeout' in the simulation's"
                " 'params:', or shorten 'duration'"
                % (self.engine, simulated, duration, time.monotonic() - self.started, self.budget)
            )


def gravity_of(request, default=(0.0, 0.0, -9.81)):
    """The gravity to run under, m/s^2, and what said so.

    In order: a 'gravity' among the request's parameters, which only the
    'qual: sim:' entry's 'params' can put there (no plugin declares a default,
    since one would override every scene); the scene's own, which PartCAD hands
    the run as 'world' because a URDF cannot state one; and the engine's
    default, Earth's 9.81 straight down -- MuJoCo's, so a scene that states no
    gravity falls the same here as there.
    """
    stated = request.get("gravity")
    if stated:
        return [float(v) for v in stated], "the simulation's 'params'"
    world = request.get("world") or {}
    if world.get("gravity"):
        return [float(v) for v in world["gravity"]], "the scene"
    return [float(v) for v in default], "the engine's default"


def medium_of(request):
    """The fluid the scene is filled with, as the request's 'world' states it, or None.

    {'material', 'density', 'viscosity'}: the material it names, kg/m^3 and Pa*s.
    """
    world = request.get("world") or {}
    medium = world.get("medium")
    return medium if isinstance(medium, dict) else None


#
# Poses: ((w, x, y, z), (x, y, z)), metres
#


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_conj(q):
    return (q[0], -q[1], -q[2], -q[3])


def rotate(q, v):
    """A vector turned by the quaternion 'q'."""
    w, x, y, z = q
    vx, vy, vz = v
    # t = 2 q_v x v; v' = v + w t + q_v x t
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def compose(a, b):
    """'b' applied within the frame of 'a'."""
    moved = rotate(a[0], b[1])
    return (quat_mul(a[0], b[0]), (a[1][0] + moved[0], a[1][1] + moved[1], a[1][2] + moved[2]))


def inverse(pose):
    q = quat_conj(pose[0])
    moved = rotate(q, pose[1])
    return (q, (-moved[0], -moved[1], -moved[2]))


def transform_point(pose, point):
    moved = rotate(pose[0], point)
    return (pose[1][0] + moved[0], pose[1][1] + moved[1], pose[1][2] + moved[2])


def from_rpy(roll, pitch, yaw):
    """URDF's fixed-axis roll, pitch and yaw as a quaternion: Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def matrix(q):
    """The rotation matrix of 'q', as three rows."""
    w, x, y, z = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def pose_from_data(data):
    """A sidecar's '[[w, x, y, z], [x, y, z]]' in millimetres, as a pose in metres."""
    return (tuple(float(v) for v in data[0]), tuple(float(v) / MM_PER_M for v in data[1]))


def finite(values):
    return all(math.isfinite(float(v)) for v in values)


#
# The URDF
#


def _floats(text, count, default=0.0):
    if not text:
        return tuple([default] * count)
    values = tuple(float(v) for v in text.split())
    if len(values) != count:
        raise ValueError("expected %d numbers, found %r" % (count, text))
    return values


def _origin(element):
    origin = element.find("origin") if element is not None else None
    if origin is None:
        return IDENTITY
    return (from_rpy(*_floats(origin.get("rpy"), 3)), _floats(origin.get("xyz"), 3))


class Geometry:
    """One '<geometry>': a mesh file (an absolute path, with its scale), a box, a cylinder or a sphere, in metres."""

    def __init__(self, element, directory):
        self.kind = None
        self.filename = None
        self.scale = (1.0, 1.0, 1.0)
        self.size = None
        if element is None:
            return
        for kind in ("mesh", "box", "cylinder", "sphere"):
            found = element.find(kind)
            if found is None:
                continue
            self.kind = kind
            if kind == "mesh":
                name = found.get("filename") or ""
                for prefix in ("file://",):
                    if name.startswith(prefix):
                        name = name[len(prefix) :]
                self.filename = name if os.path.isabs(name) else os.path.join(directory, name)
                self.scale = _floats(found.get("scale"), 3, 1.0)
            elif kind == "box":
                self.size = _floats(found.get("size"), 3)
            elif kind == "cylinder":
                self.size = (float(found.get("radius")), float(found.get("length")))
            else:
                self.size = (float(found.get("radius")),)
            return


class Link:
    """One '<link>': its inertial, its collisions and visuals, and the friction its '<gazebo>' block states."""

    def __init__(self, element, directory):
        self.element = element
        self.name = element.get("name")
        inertial = element.find("inertial")
        self.mass = None
        self.com = IDENTITY
        self.inertia = None
        if inertial is not None:
            mass = inertial.find("mass")
            self.mass = float(mass.get("value")) if mass is not None else None
            self.com = _origin(inertial)
            inertia = inertial.find("inertia")
            if inertia is not None:
                self.inertia = {key: float(inertia.get(key, 0.0)) for key in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
        self.collisions = [(_origin(c), Geometry(c.find("geometry"), directory)) for c in element.findall("collision")]
        self.visuals = []
        for visual in element.findall("visual"):
            color = None
            material = visual.find("material")
            if material is not None and material.find("color") is not None:
                color = _floats(material.find("color").get("rgba"), 4, 1.0)
            self.visuals.append((_origin(visual), Geometry(visual.find("geometry"), directory), color))
        # Set from the URDF's '<gazebo reference=...>' blocks, which is where
        # PartCAD's exporter writes a body's friction ('mu1', 'mu2').
        self.friction = None
        self.friction2 = None


class Joint:
    """One '<joint>', in the URDF's units: metres and radians."""

    def __init__(self, element):
        self.element = element
        self.name = element.get("name")
        self.type = element.get("type")
        self.parent = element.find("parent").get("link")
        self.child = element.find("child").get("link")
        self.origin = _origin(element)
        axis = element.find("axis")
        self.axis = _floats(axis.get("xyz") if axis is not None else None, 3) if axis is not None else (1.0, 0.0, 0.0)
        limit = element.find("limit")
        self.lower = self.upper = self.effort = self.velocity = None
        if limit is not None:
            for key in ("lower", "upper", "effort", "velocity"):
                if limit.get(key) is not None:
                    setattr(self, key, float(limit.get(key)))
        dynamics = element.find("dynamics")
        self.damping = float(dynamics.get("damping", 0.0)) if dynamics is not None else 0.0
        self.friction = float(dynamics.get("friction", 0.0)) if dynamics is not None else 0.0
        mimic = element.find("mimic")
        self.mimic = None
        if mimic is not None:
            self.mimic = (mimic.get("joint"), float(mimic.get("multiplier", 1.0)), float(mimic.get("offset", 0.0)))


class Urdf:
    """A URDF file as its links and joints, which a piece of it can be written back out of."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.directory = os.path.dirname(self.path)
        self.tree = ElementTree.parse(self.path)
        root = self.tree.getroot()
        if root.tag != "robot":
            raise ValueError("%s is not a URDF: its root element is <%s>, not <robot>" % (path, root.tag))
        self.name = root.get("name") or "robot"
        self.links = {}
        for element in root.findall("link"):
            link = Link(element, self.directory)
            self.links[link.name] = link
        self.joints = {}
        for element in root.findall("joint"):
            joint = Joint(element)
            self.joints[joint.name] = joint
        self.gazebo = {}
        for element in root.findall("gazebo"):
            reference = element.get("reference")
            if reference in self.links:
                self.gazebo.setdefault(reference, []).append(element)
                link = self.links[reference]
                for tag, attribute in (("mu1", "friction"), ("mu2", "friction2")):
                    found = element.find(tag)
                    if found is not None and found.text:
                        setattr(link, attribute, float(found.text))
        self.parent_joint = {joint.child: joint for joint in self.joints.values()}
        self.child_joints = {}
        for joint in self.joints.values():
            self.child_joints.setdefault(joint.parent, []).append(joint)
        roots = [name for name in self.links if name not in self.parent_joint]
        if len(roots) != 1:
            raise ValueError("%s has %d root links (%s); a URDF has one" % (path, len(roots), ", ".join(roots)))
        self.root = roots[0]

    def descendants(self, link, stop=lambda joint: False):
        """'link' and every link below it, parents first, not past a joint 'stop' says is a boundary."""
        found = [link]
        for joint in self.child_joints.get(link, []):
            if not stop(joint):
                found.extend(self.descendants(joint.child, stop))
        return found

    def write(self, path, links, strip_visuals=False):
        """Write the links 'links' (the first the root) and the joints between them as a URDF of their own."""
        names = set(links)
        robot = ElementTree.Element("robot", {"name": self.name})
        for name in links:
            element = _copy(self.links[name].element)
            if strip_visuals:
                for visual in element.findall("visual"):
                    element.remove(visual)
            _absolute_meshes(element, self.directory)
            robot.append(element)
        for joint in self.joints.values():
            if joint.parent in names and joint.child in names:
                robot.append(_copy(joint.element))
        for name in links:
            for element in self.gazebo.get(name, []):
                robot.append(_copy(element))
        ElementTree.ElementTree(robot).write(path, encoding="unicode", xml_declaration=True)
        return path


def _copy(element):
    return ElementTree.fromstring(ElementTree.tostring(element))


def _absolute_meshes(element, directory):
    """Every mesh a link names made absolute, so that a piece written anywhere reads the same files."""
    for mesh in element.iter("mesh"):
        name = mesh.get("filename") or ""
        if name and not os.path.isabs(name) and "://" not in name:
            mesh.set("filename", os.path.join(directory, name))


class Piece:
    """What an engine loads in one go: a root link and every link that hangs off it, not past a floating joint.

    'fixed' is whether its root is the world (so it is welded where it is), and
    'start' where its root link starts, in the world: the world's frame for the
    world, and for a free body where the sidecar says it starts. 'path' is the
    URDF it was written to ('Scene.pieces').
    """

    def __init__(self, root, links, fixed, start):
        self.root = root
        self.links = links
        self.fixed = fixed
        self.start = start
        self.path = None

    def __repr__(self):
        return "<Piece %s%s: %s>" % (self.root, " (fixed)" if self.fixed else "", ", ".join(self.links))


#
# The scene: the URDF and what its sidecar says about it
#


def read_sidecar(scene_file):
    """The sidecar beside 'scene_file', through PartCAD's own 'naming', or None where there is none."""
    try:
        import naming
    except ImportError:
        return None
    return naming.read_sidecar(scene_file)


class Scene:
    """A URDF PartCAD exported for a simulation, and its sidecar: what is a body, what starts where, and its name.

    A URDF with no sidecar -- one somebody wrote by hand -- is read under its
    own names, every joint at its zero and every free body where the file
    places it, as the MuJoCo plugin reads an MJCF it did not write.
    """

    def __init__(self, scene_file, sidecar=None):
        self.urdf = Urdf(scene_file)
        self.sidecar = sidecar if sidecar is not None else read_sidecar(scene_file)
        side = self.sidecar or {}
        # PartCAD body -> its entry; link -> PartCAD body.
        self.bodies = {}
        self.body_of_link = {}
        for body, entry in (side.get("bodies") or {}).items():
            path = entry.get("path") if isinstance(entry, dict) else None
            if not (isinstance(path, list) and path and path[-1] in self.urdf.links):
                continue
            link = path[-1]
            displacement = entry.get("displacement") if isinstance(entry.get("displacement"), dict) else None
            self.bodies[body] = {
                "link": link,
                "frame": pose_from_data(entry["frame"]) if entry.get("frame") else IDENTITY,
                "pose": pose_from_data(entry["pose"]) if entry.get("pose") else None,
                "displacement": displacement,
            }
            self.body_of_link[link] = body
        if not self.bodies:
            # No sidecar: every link that holds something is a body, under its own name.
            for name, link in self.urdf.links.items():
                if name != WORLD and (link.mass or link.collisions):
                    self.bodies[name] = {"link": name, "frame": IDENTITY, "pose": None, "displacement": None}
                    self.body_of_link[name] = name
        # URDF joint -> (the name a run reports it under, the PartCAD joint, its map, its initial values).
        self.mapped = {}
        for reported, entry in (side.get("joints") or {}).items():
            path = entry.get("path") if isinstance(entry, dict) else None
            mapping = entry.get("map") if isinstance(entry, dict) else None
            if isinstance(path, list) and path and path[-1] in self.urdf.joints and isinstance(mapping, dict):
                initial = entry.get("initial")
                self.mapped[path[-1]] = (
                    reported,
                    str(entry.get("joint") or mapping.get("joint") or reported),
                    mapping,
                    [float(v) for v in initial] if isinstance(initial, list) else None,
                )
        try:
            import naming

            self.parts = naming.parts_of(side)
        except (ImportError, AttributeError):
            self.parts = {}

    # Names

    def body(self, link):
        """PartCAD's name for the body 'link' is, 'world' for the world, or the link's own where it is no body."""
        if link == WORLD:
            return WORLD
        return self.body_of_link.get(link, link)

    def link(self, body):
        return self.bodies[body]["link"] if body in self.bodies else body

    def body_pose(self, link, link_pose):
        """The pose of the body 'link' is, from the link's: the link's frame times where the body's frame is in it."""
        body = self.body_of_link.get(link)
        frame = self.bodies[body]["frame"] if body is not None else IDENTITY
        return compose(link_pose, frame)

    # What is free and what starts where

    def is_free_root(self, link):
        """Whether 'link' is a body nothing holds: the root, unless it is the world, or a floating joint's child."""
        if link == self.urdf.root:
            return link != WORLD
        joint = self.urdf.parent_joint.get(link)
        return joint is not None and joint.type == "floating"

    def start_of(self, link):
        """Where 'link' starts, in the world.

        A body the sidecar places is where it says; anything else is where the
        URDF puts it with every joint at its zero.
        """
        body = self.body_of_link.get(link)
        if body is not None and self.bodies[body]["pose"] is not None:
            return compose(self.bodies[body]["pose"], inverse(self.bodies[body]["frame"]))
        joint = self.urdf.parent_joint.get(link)
        if joint is None:
            return IDENTITY
        return compose(self.start_of(joint.parent), joint.origin)

    def pieces(self):
        """The scene as the pieces an engine loads one at a time (see 'Piece'), the welded one first.

        Every floating joint is a boundary: its child is a free body, loaded
        on its own at its start. What hangs off the world by anything else -- a
        fixed joint, for a body a scene welds down -- is the welded piece,
        loaded with its root fixed where it is.
        """
        boundary = lambda joint: joint.type == "floating"  # noqa: E731
        roots = [self.urdf.root] + [joint.child for joint in self.urdf.joints.values() if joint.type == "floating"]
        found = []
        for root in roots:
            links = self.urdf.descendants(root, boundary)
            fixed = root == WORLD
            if fixed and len(links) == 1:
                # The world on its own, every free body hung off it: nothing to load.
                continue
            found.append(Piece(root, links, fixed, IDENTITY if fixed else self.start_of(root)))
        return found

    def write_pieces(self, directory, strip_visuals=False):
        """Write every piece as a URDF of its own in 'directory', and return them with their 'path' set.

        Named '<scene>_piece_<n>.urdf': with no dots but the extension's, since
        an importer that names what it makes after the file (Isaac Sim's) warns
        of a dot in a USD prim's name.
        """
        found = self.pieces()
        stem = os.path.splitext(os.path.basename(self.urdf.path))[0]
        for index, piece in enumerate(found):
            piece.path = self.urdf.write(
                os.path.join(directory, "%s_piece_%d.urdf" % (stem, index)), piece.links, strip_visuals
            )
        return found

    def initial_positions(self):
        """URDF joint -> the engine's value it starts at, in radians or metres: what the file holds at PartCAD's zero.

        A joint's map says what PartCAD value an engine value is ('factor',
        and the 'start' added after it, nought for a URDF, which keeps
        PartCAD's zero); 'initial' is the PartCAD value each coordinate starts
        at. A joint of several coordinates -- a URDF 'planar' -- is a list.
        """
        found = {}
        for joint, (_reported, _partcad, mapping, initial) in self.mapped.items():
            coordinates = mapping.get("coordinates") or []
            if not initial or not coordinates or len(initial) != len(coordinates):
                continue
            values = [
                (float(value) - float(coordinate.get("start") or 0.0)) / float(coordinate.get("factor") or 1.0)
                for value, coordinate in zip(initial, coordinates)
            ]
            found[joint] = values if len(values) > 1 else values[0]
        return found

    def refusals(self, types, engine, why=None):
        """What in the URDF this engine has no construct for, as sentences: a joint whose type it cannot run.

        'types' are the URDF joint types it can. A refusal names the joint, as
        PartCAD named it, its type, the engine, and the ways on.
        """
        said = []
        for joint in self.urdf.joints.values():
            if joint.type in types or joint.type == "floating":
                continue
            reported = self.mapped.get(joint.name, (joint.name, joint.name))[1]
            said.append(
                "the joint '%s' is URDF's '%s', which %s cannot run%s"
                % (reported, joint.type, engine, (" (%s)" % why[joint.type]) if why and joint.type in why else "")
            )
        return said

    # Readings

    def bodies_reading(self, link_poses):
        """'bodies': every body's pose, mm and 'w x y z', under its PartCAD name, from its link's pose in metres."""
        found = {}
        for link, pose in link_poses.items():
            if link == WORLD or link not in self.body_of_link:
                continue
            q, t = self.body_pose(link, pose)
            found[self.body(link)] = {"pos": [float(v) * MM_PER_M for v in t], "quat": [float(v) for v in q]}
        return found

    def joints_reading(self, values, body_poses=None, body_twists=None, efforts=None):
        """'joints': every PartCAD joint read back through its map, or every URDF joint as it is where there is none.

        'values' is URDF joint -> (position, velocity), radians or metres (a
        list of each for a joint of several coordinates); 'body_poses' and
        'body_twists' are PartCAD body -> its frame's pose in the world, and its
        frame origin's linear and angular velocity, ((vx, vy, vz), (wx, wy,
        wz)) in m/s and rad/s -- what a floating joint is read from, the
        child's against the body it was connected to. 'efforts' is URDF joint
        -> what drives it, N*m or N; a joint nothing drives exerts nought.
        """
        import kinematics

        body_poses = body_poses or {}
        body_twists = body_twists or {}
        efforts = efforts or {}
        groups = {}
        order = []
        for name, joint in self.urdf.joints.items():
            if joint.type == "fixed":
                continue
            mapped = self.mapped.get(name)
            if mapped is None:
                if joint.type == "floating":
                    continue
                order.append((name, None))
                continue
            key = (mapped[1], True)
            if key not in groups:
                order.append(key)
                groups[key] = []
            groups[key].append((name, mapped))
        reading = {}
        for key in order:
            if key[1] is None:
                name = key[0]
                if name not in values:
                    continue
                position, velocity = values[name]
                joint = self.urdf.joints[name]
                factor = DEG_PER_RAD if joint.type in ("revolute", "continuous") else MM_PER_M
                reading[name] = {
                    "type": "revolute" if joint.type in ("revolute", "continuous") else joint.type,
                    "pos": float(position) * factor,
                    "vel": float(velocity) * factor,
                    "effort": float(efforts.get(name, 0.0)),
                }
                continue
            maps, positions, velocities, effort = [], [], [], {}
            complete = True
            for name, (_reported, _partcad, mapping, _initial) in groups[key]:
                maps.append(mapping)
                if mapping.get("kind") == "floating":
                    child = self.body(self.urdf.joints[name].child)
                    parent = mapping.get("parent")
                    if child not in body_poses or parent not in body_poses:
                        complete = False
                        break
                    positions.append((body_poses[child], body_poses[parent]))
                    velocities.append(
                        (
                            body_twists.get(child, ((0.0,) * 3, (0.0,) * 3)),
                            body_twists.get(parent, ((0.0,) * 3, (0.0,) * 3)),
                        )
                    )
                    continue
                if name not in values:
                    complete = False
                    break
                position, velocity = values[name]
                coordinates = mapping.get("coordinates") or []
                if len(coordinates) > 1:
                    positions.extend(float(v) for v in position)
                    velocities.extend(float(v) for v in velocity)
                    maps[-1:] = [mapping] * 1
                else:
                    positions.append(float(position))
                    velocities.append(float(velocity))
                for coordinate in coordinates:
                    effort[coordinate["parameter"]] = float(efforts.get(name, 0.0))
            if not complete:
                continue
            result = kinematics.reading(maps, positions, velocities)
            if effort and maps[0].get("kind") != "floating":
                one = maps[0].get("freedoms") == 1 and len(effort) == 1
                result["effort"] = next(iter(effort.values())) if one else effort
            reading[key[0]] = result
        return reading


#
# Loads
#


def load(kind, source, at, force, torque, **extra):
    """One entry of a body's 'loads', in PartCAD's units: 'at' in metres in, millimetres out; N and N*m about 'at'."""
    entry = {
        "kind": kind,
        "from": source,
        "at": [float(v) * MM_PER_M for v in at],
        "force": [float(v) for v in force],
        "torque": [float(v) for v in torque],
    }
    entry.update(extra)
    return entry


def moved(torque, force, from_point, to_point):
    """A moment about 'from_point' restated about 'to_point', for the force 'force'."""
    arm = (from_point[0] - to_point[0], from_point[1] - to_point[1], from_point[2] - to_point[2])
    extra = cross(arm, force)
    return (torque[0] + extra[0], torque[1] + extra[1], torque[2] + extra[2])


def body_reading(mass, com, acc, angvel, angacc, loads):
    """What a body says beside its pose when a run reads its loads: section 4.2.1 of PartCAD's simulation design record.

    'com' in metres in the world's frame; 'acc' the centre of mass's
    acceleration in m/s^2 (gravity in it, not taken off as an accelerometer
    does); 'angvel' and 'angacc' in rad/s and rad/s^2 about the world's axes.
    """
    return {
        "mass": float(mass),
        "com": [float(v) * MM_PER_M for v in com],
        "acc": [float(v) for v in acc],
        "angvel": [float(v) * DEG_PER_RAD for v in angvel],
        "angacc": [float(v) * DEG_PER_RAD for v in angacc],
        "loads": loads,
    }


class Buoyancy:
    """A fluid's lift on every body it fills: Archimedes, at the centre of buoyancy, with no surface.

    The fluid fills the world, as it does in every PartCAD plugin: a body
    lighter than it rises for as long as the run lasts. The lift is the weight
    of what the body displaces, opposite to gravity, and acts at the centroid of
    what it displaces -- not its centre of mass -- which is what rights a body
    whose ballast is low down. What a body displaces is the sidecar's
    'displacement', which PartCAD works out from the solid
    ('mass_properties.displacement_of()'); a body PartCAD could not measure is
    named in 'missing' and gets no lift. The arithmetic is Archimedes' and
    nothing else: the volume and its centroid are PartCAD's.
    """

    def __init__(self, scene, medium, gravity):
        self.density = float((medium or {}).get("density") or 0.0)
        self.gravity = tuple(float(v) for v in gravity)
        self.lift = {}
        self.missing = []
        if self.density <= 0:
            return
        for body, entry in scene.bodies.items():
            displacement = entry["displacement"]
            volume = (displacement or {}).get("volume")
            centre = (displacement or {}).get("centerOfVolume")
            if not volume or not centre:
                self.missing.append(body)
                continue
            volume = float(volume) / MM_PER_M**3
            weight = self.density * volume
            force = tuple(-weight * g for g in self.gravity)
            self.lift[body] = (force, tuple(float(v) / MM_PER_M for v in centre))

    def __bool__(self):
        return bool(self.lift)

    def of(self, body, body_pose):
        """(force, the point it acts at), both in the world, metres; or None for a body the fluid does not lift."""
        found = self.lift.get(body)
        if found is None:
            return None
        force, centre = found
        return force, transform_point(body_pose, centre)


#
# What the scene looks like
#


class Look:
    """What the scene looks like: every link's shapes in its own frame, and the ground.

    The URDF's own visuals -- the meshes PartCAD wrote and each one's place in
    its link -- or its collisions for a link that has none. 'at' places them
    where the links are at one instant, in the terms 'snapshot_raster' draws.
    """

    def __init__(self, scene, ground=True):
        import numpy
        import snapshot_raster

        self.solids = []
        cache = {}
        for name, link in scene.urdf.links.items():
            shapes = [(origin, geometry, color) for origin, geometry, color in link.visuals] or [
                (origin, geometry, None) for origin, geometry in link.collisions
            ]
            for origin, geometry, color in shapes:
                local = _triangles(geometry, cache, snapshot_raster)
                if local is None or not len(local):
                    continue
                rotation = numpy.array(matrix(origin[0]), dtype=float)
                local = snapshot_raster.place(local, rotation, numpy.array(origin[1], dtype=float))
                local, closed = snapshot_raster.outward(local)
                color = list(color[:3]) if color else list(snapshot_raster.DEFAULT_COLOR)
                self.solids.append((name, local, closed, color))
        self.links = sorted({solid[0] for solid in self.solids})
        self.ground = ground

    def at(self, link_poses):
        import numpy
        import snapshot_raster

        ids = {name: index + 1 for index, name in enumerate(self.links)}
        solids = []
        for name, local, closed, color in self.solids:
            pose = link_poses.get(name)
            if pose is None:
                continue
            solids.append(
                {
                    "triangles": snapshot_raster.place(
                        local, numpy.array(matrix(pose[0]), dtype=float), numpy.array(pose[1], dtype=float)
                    ),
                    "closed": closed,
                    "color": color,
                    "id": ids[name],
                }
            )
        planes = []
        if self.ground:
            planes.append(
                {"origin": numpy.zeros(3), "axes": numpy.eye(3), "color": list(snapshot_raster.DEFAULT_GROUND)}
            )
        return {"solids": solids, "planes": planes}


def _triangles(geometry, cache, snapshot_raster):
    """A geometry's triangles in its own frame, in metres, or None for one there is no picture of."""
    import numpy

    if geometry.kind == "mesh":
        key = (geometry.filename, geometry.scale)
        if key not in cache:
            try:
                triangles = numpy.asarray(snapshot_raster.read_stl(geometry.filename), dtype=float)
            except Exception:  # pylint: disable=broad-except
                triangles = None
            if triangles is not None:
                triangles = triangles * numpy.array(geometry.scale, dtype=float)
            cache[key] = triangles
        return cache[key]
    if geometry.kind == "box":
        return snapshot_raster.box([v / 2.0 for v in geometry.size])
    if geometry.kind == "cylinder":
        return snapshot_raster.cylinder(geometry.size[0], geometry.size[1] / 2.0)
    if geometry.kind == "sphere":
        r = geometry.size[0]
        return snapshot_raster.ellipsoid(r, r, r)
    return None


def look(scene, link_poses, warnings, cached=None):
    """What the scene looks like with its links at 'link_poses', or None and a warning: it must not cost the run."""
    try:
        found = cached if cached is not None else Look(scene)
        return found.at(link_poses)
    except Exception as e:  # pylint: disable=broad-except
        warnings.append("the scene could not be read for the snapshots: %s: %s" % (type(e).__name__, e))
        return None


def take_snapshots(path, snapshot, scenes, warnings):
    """Draw the pictures PartCAD asked for, and say which were drawn; never a reason for the run to fail."""
    if not snapshot or not path or any(scene is None for scene in scenes.values()):
        return {}
    try:
        import snapshot_raster

        return snapshot_raster.take(path, snapshot, scenes)
    except Exception as e:  # pylint: disable=broad-except
        warnings.append("the snapshots could not be drawn: %s: %s" % (type(e).__name__, e))
        return {}


class Film:
    """The video PartCAD asked for, as the run goes: where every link was at each frame's instant.

    A frame is due every 1/fps seconds of simulated time, from the start of the
    run to its end, so the video plays the run in real time. Only the links'
    poses are kept while the run goes on, and the pictures are drawn from them
    once it is over, by 'record'. Nothing here can fail the run.
    """

    def __init__(self, scene, video, duration, warnings):
        import snapshot_raster

        self.video = video
        self.times = snapshot_raster.frame_times(duration, video.get("fps") or snapshot_raster.DEFAULT_FPS)
        self.poses = []
        self.look = None
        try:
            self.look = Look(scene)
        except Exception as e:  # pylint: disable=broad-except
            warnings.append("the scene could not be read for the video: %s: %s" % (type(e).__name__, e))

    def due(self, simulated):
        return (
            self.look is not None
            and len(self.poses) < len(self.times)
            and simulated >= self.times[len(self.poses)] - FRAME_SLACK
        )

    def watch(self, simulated, link_poses):
        """Keep where everything is, for every frame due by now.

        'link_poses' may be a callable, asked only when a frame is due.
        """
        while self.due(simulated):
            self.poses.append(dict(link_poses() if callable(link_poses) else link_poses))

    def record(self, path, deadline, warnings):
        """Draw and encode the video, and return its file relative to 'path' -- or None, and a warning."""
        if self.look is None or not self.poses or not path:
            return None
        try:
            import snapshot_raster

            return snapshot_raster.record(
                path, self.video, len(self.poses), lambda index: self.look.at(self.poses[index]), deadline
            )
        except Exception as e:  # pylint: disable=broad-except
            warnings.append("the video could not be recorded: %s: %s" % (type(e).__name__, e))
            return None
