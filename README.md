# PartCAD plugin: PyBullet (Bullet)

A [PartCAD](https://github.com/partcad/partcad) simulation plugin that runs a
PartCAD part, assembly or scene in [Bullet](https://github.com/bulletphysics/bullet3),
through [PyBullet](https://pybullet.org/), in a physics server of its own with
no window.

`pc qual test --simulation` runs a `qual: sim:` entry that names it, and the run
reports in the vocabulary PartCAD's MuJoCo, Gazebo and SAPIEN plugins report in,
so a `validation:` reads the same against each.

```yaml
dependencies:
  sim-pybullet:
    type: git
    url: https://github.com/partcad/partcad-sim-pybullet.git

parts:
  block:
    type: basic
    cuboid: [20, 20, 20]
    qual:
      sim:
        rests:
          path: sim-pybullet:pybullet
          offset: [[0, 0, 10], [0, 0, 1], 0]
          validation: |
            abs(after["bodies"]["subject"]["pos"][2] - before["bodies"]["subject"]["pos"][2]) < 0.5
```

## How a scene reaches Bullet

The scene goes in as **URDF**, written by PartCAD's own exporter
(`format: urdf`), so this package carries no exporter. What a URDF cannot say,
PartCAD writes beside it when the simulation asks (`formatOptions:
{names_file: true}`): PartCAD's name for every link and joint, each joint's map
back to PartCAD's units, the value every joint starts at, where every body
starts, and what it displaces. The scene's gravity and fluid PartCAD hands the
run in its request (`world`). This needs a PartCAD with partcad/partcad#1066.

PartCAD hangs every free body of a scene off a `world` link by a `floating`
joint, since a URDF has one root, and **PyBullet welds a floating joint**
("joint unsupported, creating a fixed joint instead"). So the run splits the
scene into the welded piece and one URDF per free body, loads each with its base
fixed or free, and starts each where the sidecar says ('urdf_scene.py', the same
file in every PartCAD plugin whose engine reads URDF).

## What a run reports

The same as every PartCAD plugin's: `time`; `bodies.<name>.pos` (mm) and
`quat` (`w x y z`); `joints.<name>` (`type`, `pos`, `vel` in degrees or mm,
`effort`), read back through each joint's map by PartCAD's
`kinematics.reading()`; each body's `mass`, `com`, `acc`, `angvel`, `angacc` and
`loads`; `samples`, `parts`, `warnings` and `notes`.

### Loads

| `kind` | From Bullet |
| --- | --- |
| `gravity` | `m g` at the centre of mass |
| `joint` | Bullet's joint reaction, which PyBullet states in the child link's frame with its moment about the child's centre of mass, restated about the joint's anchor; plus what the joint applies along its own freedom, which the reaction leaves out -- its friction motor and its damping |
| `fixed` | the same, for a body welded to the world, at its frame |
| `contact` | Bullet's contact points: each one's normal force along its normal and its two friction forces along their directions, added up per pair of bodies |
| `buoyancy` | the lift this plugin applies |

They add up to the body's mass times its acceleration, read as the change of
its velocity over the step that ended at the reading. The loads `before` holds
are the first step's: Bullet works contacts and reactions out only by taking
one.

One detail worth knowing if you read Bullet's contacts yourself: asked for one
body's contacts at a time, PyBullet turns the normal round for whichever body
it stored second, and not the friction. This plugin asks for every contact at
once, as Bullet stored it.

## What Bullet is told, and why

| | Bullet's or PyBullet's own | This plugin |
| --- | --- | --- |
| joint motors | on, holding every joint still | off |
| joint friction | read from the URDF and not applied | a velocity motor aiming for nought with that much to give: Bullet's own dry friction |
| joint damping | -- | URDF's `<dynamics damping>` |
| inertia | from the collision shape | the URDF's (`URDF_USE_INERTIA_FROM_FILE`), which is PartCAD's. Without it the pendulum passes the bottom at 564 deg/s, not 567.41 |
| a body's friction | 0.5 | its material's `mu` (URDF `<gazebo><mu1>`); 1.0 where none is stated, MuJoCo's default |
| how two sides combine | **their product** | Bullet's own (below) |
| restitution, rolling, spinning friction | nought | nought |
| link damping | 0.04 | nought |
| collision margin | 1 mm | **nought** (`collision_margin`): every convex hull is grown by the margin, so a 20 mm block set down on the floor rested a millimetre above it |
| sleeping | after a while at rest | never |
| step | 1/240 s | 1 ms (`timestep`) |
| ground | -- | a plane at z = 0, friction 1.0 (`ground: false` leaves it out) |

**Friction.** Bullet multiplies the two sides of a contact, where MuJoCo takes
the larger, Gazebo's DART the smaller and PhysX the mean. So a body on the
ground (1.0) meets it at its own coefficient, and two bodies of one material at
that coefficient squared: PTFE (0.04) on PTFE at 0.0016, aluminium (1.05) on
aluminium at 1.1. A PTFE block alone on the floor of a world tilted 15 degrees
slides at g (sin 15 - 0.04 cos 15), which `test_pybullet.py` holds it to; under
MuJoCo and PhysX it stays. A claim about friction has to hold under the rule of
the engine it is run in.

A moving mesh collides as its **convex hull**, as Bullet collides one.

## A fluid

Bullet models no fluid. A scene's `medium:` is Archimedes' lift on every body,
at its centre of buoyancy, from what PartCAD measured the body to displace, and
the run warns that the fluid's **drag is not modelled**: a float rises faster
than in water, and a body the lift turns overshoots rather than settling.

## What this plugin does not run

Refused before anything is stepped, naming the joint and the ways on:

- URDF's `planar` joint. Bullet builds one, with in-plane axes it chooses and
  its moves and turn in an order of its own, which PartCAD's joint map does not
  say how to read back; a reading that is a guess is not reported.
- a `mimic`, and a link with no `<inertial>`: only a URDF written for its
  kinematics has either.

PartCAD's URDF export already refuses a cylindrical, screw, universal, ball or
composite joint. MuJoCo runs every one of them.

## Precision

Bullet keeps its state in double precision: a joint started at 90 degrees reads
90 back exactly, so the validations PartCAD's examples hold MuJoCo to hold here
as written. A base's pose goes through single precision on its way out of
PyBullet: a body placed 400 mm up reads 6e-6 mm off it.

## Installing Bullet

Upstream PyBullet 3.2.7 has wheels for CPython 3.6 to 3.11 on Linux x86_64 only;
elsewhere pip builds it from source, which needs a C++ compiler and a few
minutes, once per sandbox. The plugin asks for a 3.11 sandbox. A fork published
as `pybullet-arm64` has wheels for more platforms and is not used: it is not
the Bullet project's.

## The poses PartCAD draws the run from

A PartCAD that draws a run itself (0.10.129 on, reading `feed: poses` on this
package's declaration) asks for no picture and no video. It asks instead for
the run's *poses*: where every body is, at 25 frames a second of simulated
time, and each joint's position - written as Bullet steps, frame by frame
into the spool its request names, so that PartCAD takes each frame while the
run is still going, and draws the run from any viewpoint, at any size, over any
stretch of it, afterwards and without running it again (`urdf_scene.Feed`). A
frame is the first step at or past its instant, as a video's frame is; a body's
pose is the one the run's readings report, under PartCAD's name, in
millimetres; a joint's position is its reading's, in degrees or millimetres
from PartCAD's zero. Before the first frame, the feed's manifest names the
bodies, says what this plugin added to the scene PartCAD wrote - the ground, a
plane through the origin facing up - and the step, the gravity and the length
of the run, so that what PartCAD draws is what Bullet saw.

With it, `pc qual sim render` draws the run from any `--view`, writes it as an
animated glTF (`-t glb`), and `pc qual sim export -t csv` writes its
trajectory. A PartCAD from before asks for the pictures and the video, which
this package still draws (see below).

## What a run keeps

A run also keeps the scene Bullet was started with, for the next tool, in
PartCAD's record of the run - the directory the scene was exported into
(`urdf_scene.keep`):

| type | what it is |
| --- | --- |
| `urdf` | the URDF PartCAD wrote, the meshes it refers to (`<scene>_meshes/` unless a package's export put them elsewhere: read from the URDF, not assumed) and the sidecar of PartCAD's names (`<scene>.urdf.names.json`) |

```shell
pc qual sim export -t urdf :block       # block.<simulation>.urdf/: the scene, its meshes, its names
```

It is handed out as PartCAD wrote it, so the `urdf` directory opens in any
tool that reads URDF as it is - not the pieces Bullet is handed one free
body at a time (see "How a scene reaches Bullet"), which name their meshes
where they are on the machine that ran. A URDF has nowhere to say the step and
the gravity a run used; the record's states and `pc qual sim export -t yaml`
do. A file reached through a link is not kept, and the run says so in a
warning. `keeps:` on the `simulation:` declaration says the same, so any other
type is refused before anything runs. The record is cached with the run, so
exporting a run that has not changed runs nothing.

## Bounds, pictures and video

As in PartCAD's other plugins: a run that asks for something absurd is refused
before it starts, one that would outlast its budget stops itself and says how
far it got, and one whose state stops being a number stops at once. The
snapshots and the video a PartCAD from before 0.10.129 asks for are drawn on
the CPU by `snapshot_raster.py` from the URDF's own meshes.

## Development

```shell
pip install pytest pyyaml "pybullet>=3.2.6,<4" numpy imageio-ffmpeg "partcad @ git+https://github.com/partcad/partcad@devel"
pytest -v
```

`test_urdf_scene.py` needs no engine; `test_pybullet.py` runs Bullet on scenes
PartCAD exported (`tests/fixtures`), and `test_feed.py` the poses those runs
hand over and the scene they keep; `test_simulations.py` runs every claim the
package in `tests/data` declares through PartCAD, closed forms all, and one run
drawn from its poses with its scene in its record.

`urdf_scene.py`, `snapshot_raster.py`, `test_urdf_scene.py` and `conftest.py` are
copies of files shared with PartCAD's other URDF plugins: edit them there and
copy them over.
