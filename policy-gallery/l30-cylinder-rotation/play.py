"""Rotate a cylinder in the L30 left hand (gallery entry ``l30-cylinder-rotation``).

``linker-sim-mujoco gallery run l30-cylinder-rotation`` opens linker-sim-assets' L30 left bench
in the viewer: the L30 left hand lying palm up on the centre of LW-v0's table, its fingers
towards the arm-base column, under LW-v0's top camera. Pick a cylinder size in the panel and press
**Start**: the cylinder is placed in the hand in one of the policy's stored grasps, and the
policy turns it about the vertical until it drops (it leaves a 4 cm height window or tilts
more than 45°) or **Reset** is pressed. After 20 s an episode with a mean rotation speed of at
least 0.35 rad/s counts as a success under the training criterion; it keeps turning.

The policy is the teacher of an in-hand rotation policy trained in simulation (HORA). Besides
the hand's own state it reads privileged information from the simulator: where the cylinder
has moved since the start, its friction, mass and size. It needs the simulator; the hardware
policy is a student distilled from it, which this entry does not run.

The episode is the one the policy was trained with. Change it and the policy no longer sees or
does what it learned.

- Timing: physics 240 Hz (the assembly's ``<option>``), one decision every 12 steps (20 Hz).
  The viewer ticks at 60 Hz, 4 physics steps a tick, and the policy decides every 3rd tick.
- Action (16 values, clipped to [-1, 1]): each finger joint's target moves by action / 24 rad,
  clipped to 0.9 × its range. The wrist drive holds the wrist at 0; the four DIP joints of
  the fingers follow their PIP.
- Observation (111 values): the last 3 frames, oldest first, each the 16 joint positions
  normalized over their ranges, the 16 targets, and the 5 fingertip signals (each fingertip's
  contact force with the cylinder in the decision's last physics step, magnitude clipped to
  4 N, averaged with the previous decision's), clipped to ±5; at the start every frame is the
  start frame with no touch.
- Privileged input (9 values): the cylinder's displacement since the start, in the training
  frame; friction scale 1, mass 0.05 kg, centre-of-mass offset 0, the size.

The bench holds the hand in the orientation it was trained in, but elsewhere (on the table, not
0.15 m above it; the moving links stay at least 12 mm clear of the table): the stored grasps
are moved onto the bench by the rigid motion that takes the training hand base onto the
bench's (from the compiled assembly and ``policy.npz``; here a translation), and the
displacement is turned back. Gravity, the rotation about the vertical and the terminations do
not change under it.

The cylinder is the trained one (radius 2 cm × size, height 4 cm × size, 50 g at every size)
with a striped visual for seeing it turn: 8 sectors, light and dark blue, one orange-red. The
stripes have no mass and no contacts.

All six cylinders are bodies of the one model, so a size change rebuilds nothing. The ones not
in the hand wait 2 m down, 0.6 m apart, below the floor (which is only drawn: nothing collides
with it); they are put back in place every decision. linker-sim-isaac parks them 20 m down;
here that would raise MuJoCo's model extent, and the viewers scale their near clipping plane
and default view with it.

This entry is linker-sim-isaac's of the same name on MuJoCo: the episode, the policy, the
placement and the cylinders are the same code (``tools/check_copies.py``); the engine hooks
(``RotationScene``'s reads and writes, the physics, the parking) are MuJoCo's own and do what
the training repository's reference runner does.
"""

from __future__ import annotations

import math
import shutil
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from linker_sim_mujoco import assets, gallery, objects, workstation
from linker_sim_mujoco import viewer as viewers
from linker_sim_mujoco.viewer import Panel

NAME = "l30-cylinder-rotation"
PHYSICS_HZ = 240
DECIMATION = 12
"""Physics steps per decision (20 Hz decisions)."""
ACTION_SCALE = 1 / 24
TARGET_LIMIT_SCALE = 0.9
OBS_CLIP = 5.0
TACTILE_CLIP = 4.0
TACTILE_SMOOTH = 0.5
HEIGHT_WINDOW = 0.02
MAX_TILT = math.radians(45)
MIN_ROT_SPEED = 0.35
SUCCESS_DECISIONS = 400
"""20 s: the training episode, after which the training criterion is reported."""
SIZES = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3)

ASSEMBLY = "assemblies/l30_left_bench/l30_left_bench.xml"
HAND = "left/hand_"
"""The prefix of the hand's names in the assembly (unit ``left``, part prefix ``hand_``)."""
COUPLED_FINGERS = ("index", "middle", "ring", "pinky")
"""Fingers whose DIP joint follows its PIP 1:1."""

STRIPES = 8
STRIPE_COLOURS = ("#E4572E", "#1F4E9C", "#F2F2F2")
"""Sector 0 (the turn marker), then dark and light alternating."""
ARC_SEGMENTS = 6

PARKING = {"origin": (-1.5, -1.5, -2.0), "spacing": 0.6, "columns": 3}
"""Where the cylinders not in the hand wait [m], bench frame: a grid below the floor (its top at
``workstation.FLOOR_TOP``, -1.267 m), as ycb-grasp's objects."""
TICK_STEPS = 4
"""Physics steps per viewer tick (60 Hz); a decision every DECIMATION // TICK_STEPS ticks."""
CAMERA = {"eye": (0.1, -0.24, -0.2), "lookat": (0.3, 0.0, -0.42)}
"""Initial viewer camera [m], bench frame: above the table, looking into the open palm."""


# ---------------------------------------------------------------------------- artifacts


def extract_assembly(archive: Path, dest: Path) -> Path:
    """Unpack the archive into ``dest`` once; the scene file. Each caller unpacks into its own
    temporary sibling and renames it into place, so ``dest`` only ever appears complete. If
    another process got there first, the rename fails and its copy is used; ``dest`` is never
    removed."""
    target = dest / ASSEMBLY
    if target.is_file():
        return target
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=f".{dest.name}-"))
    try:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        if not (tmp / ASSEMBLY).is_file():
            raise RuntimeError(f"{archive.name} has no {ASSEMBLY}")
        try:
            tmp.rename(dest)
        except OSError:  # unpacked meanwhile by another process
            if not target.is_file():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return target


class Actor(nn.Module):
    """The teacher's mean action: the privileged encoder (ELU after each layer, then tanh) on
    the raw privileged input, the trunk (ELU) on [normalized observation, latent], the linear
    mean head. Not clipped here."""

    def __init__(self, eps: float):
        super().__init__()
        self.eps = eps
        self.register_buffer("obs_mean", torch.zeros(111))
        self.register_buffer("obs_std", torch.ones(111))
        self.encoder = nn.Sequential(
            nn.Linear(9, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 9), nn.ELU()
        )
        self.trunk = nn.Sequential(
            nn.Linear(120, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU()
        )
        self.head = nn.Linear(128, 16)

    @torch.no_grad()
    def forward(self, actor: np.ndarray, priv: np.ndarray) -> np.ndarray:
        a = torch.as_tensor(actor, dtype=torch.float32)[None]
        z = torch.tanh(self.encoder(torch.as_tensor(priv, dtype=torch.float32)[None]))
        x = torch.cat(((a - self.obs_mean) / (self.obs_std + self.eps), z), -1)
        return self.head(self.trunk(x))[0].double().numpy()


def load_policy(path) -> tuple[Actor, dict]:
    """The actor and the metadata (``meta/…``: joints in action order, fingertips in observation
    order, the training hand base pose, the cylinder, the source checkpoint)."""
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    meta = {k[5:]: v.item() if v.ndim == 0 else v for k, v in arrays.items() if k[:5] == "meta/"}
    weights = {
        k: torch.from_numpy(v) for k, v in arrays.items() if k[:5] != "meta/" and k != "obs_eps"
    }
    actor = Actor(float(arrays["obs_eps"]))
    actor.load_state_dict(weights)
    return actor.eval(), meta


def load_grasps(path) -> dict[float, dict]:
    """Per size: ``q`` (N, 16), ``object_pos`` (N, 3) and ``object_quat_xyzw`` (N, 4) in the
    training frame, ``source_row`` (N,)."""
    with np.load(path, allow_pickle=False) as f:
        keys = ("q", "object_pos", "object_quat_xyzw", "source_row")
        return {float(s): {k: f[f"{s:.1f}/{k}"] for k in keys} for s in f["scales"]}


# ---------------------------------------------------------------------------- the placement


def quat_mul(a, b):  # (w, x, y, z), as every quaternion here but the stored grasps'
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])  # fmt: skip


def quat_conj(q):
    return np.asarray(q, float) * np.array([1, -1, -1, -1])


def quat_matrix(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def rotvec(q):
    """The rotation vector of a quaternion, the shorter way round."""
    q = -q if q[0] < 0 else q
    n = np.linalg.norm(q[1:])
    return q[1:] * (2 * math.atan2(n, q[0]) / n) if n > 1e-12 else 2 * q[1:]


def z_axis(q):
    w, x, y, z = q
    return np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])


class Placement:
    """The rigid motion from the training frame to the bench's: it takes the training hand base
    pose (``policy.npz``) onto the hand base in the compiled assembly."""

    def __init__(self, bench_pos, bench_quat, train_pos, train_quat):
        self.quat = quat_mul(bench_quat, quat_conj(train_quat))
        self.quat /= np.linalg.norm(self.quat)
        self.rot = quat_matrix(self.quat)
        self.bench_pos, self.train_pos = np.asarray(bench_pos, float), np.asarray(train_pos, float)
        if not np.allclose(self.rot[:, 2], (0, 0, 1), atol=1e-9):
            # the episode reads ω_z, heights and gravity in the bench frame as in training
            raise ValueError("the bench turns the hand about other than the vertical")

    @classmethod
    def of(cls, model, meta: dict) -> Placement:
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        base = model.body(HAND + "lh_hand_base_link").id
        return cls(data.xpos[base], data.xquat[base], meta["hand_pos"], meta["hand_quat_wxyz"])

    def point(self, p):
        return self.bench_pos + self.rot @ (np.asarray(p, float) - self.train_pos)

    def orientation(self, q_wxyz):
        return quat_mul(self.quat, q_wxyz)

    def offset_back(self, d):
        """A displacement in the bench frame, in the training frame."""
        return self.rot.T @ d


# ---------------------------------------------------------------------------- the cylinders


def _numbers(values) -> str:
    return " ".join(repr(float(v)) for v in np.atleast_1d(values))


def _rgba(hex_colour: str) -> str:
    return _numbers([int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)] + [1.0])


def wedge(radius: float, half_height: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Sector ``k`` of :data:`STRIPES` as a prism (vertices, outward triangles). Caps, arc and
    the two radial faces have their own vertices, so the renderer's vertex normals keep the
    edges sharp and the arc round."""
    a = 2 * math.pi * (k + np.arange(ARC_SEGMENTS + 1) / ARC_SEGMENTS) / STRIPES
    ring = np.stack((radius * np.cos(a), radius * np.sin(a)), -1)
    n = len(ring)
    verts: list = []
    faces: list = []

    def add(points, triangles):
        faces.extend(np.asarray(triangles) + len(verts))
        verts.extend(points)

    def at(z):
        return np.column_stack((ring, np.full(n, z)))

    top, bottom = at(half_height), at(-half_height)
    add([(0, 0, half_height), *top], [(0, i + 1, i + 2) for i in range(n - 1)])
    add([(0, 0, -half_height), *bottom], [(0, i + 2, i + 1) for i in range(n - 1)])
    add([*top, *bottom], [t for i in range(n - 1)
                          for t in ((i, n + i, n + i + 1), (i, n + i + 1, i + 1))])  # fmt: skip
    for edge, order in ((0, (0, 1, 2, 0, 2, 3)), (n - 1, (0, 2, 1, 0, 3, 2))):
        quad = [(0, 0, half_height), (0, 0, -half_height), bottom[edge], top[edge]]
        add(quad, [order[:3], order[3:]])
    return np.array(verts, float), np.array(faces)


def cylinder_name(scale: float) -> str:
    """``cylinder_10`` for size 1.0: the body's and the collision geom's name (an engine's
    contact sensor tells the cylinders apart by it)."""
    return f"cylinder_{round(scale * 10):02d}"


def _write(path: Path, text: str) -> None:
    """Write ``text`` unless the file already holds it; atomically (a temporary sibling
    renamed over it), so a concurrent reader sees the old or the new file, never a part."""
    if path.is_file() and path.read_text() == text:
        return
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    with open(fd, "w") as f:
        f.write(text)
    Path(tmp).replace(path)


def cylinder_files(folder: Path, scale: float) -> list[Path]:
    """The files :func:`write_cylinder` writes for a size: its MJCF and its wedge meshes."""
    name = cylinder_name(scale)
    return [folder / f"{name}.xml", *(folder / f"{name}_stripe_{k}.obj" for k in range(STRIPES))]


def write_cylinder(folder: Path, meta: dict, scale: float) -> Path:
    """The cylinder of a size as an MJCF file in ``folder``, with its wedge meshes (OBJ): the
    trained collision cylinder (hidden, group 3) and :data:`STRIPES` visual wedges without
    mass or contacts, on a free joint. Rewritten only when its text changes."""
    folder.mkdir(parents=True, exist_ok=True)
    name = cylinder_name(scale)
    r, h = meta["cylinder_radius"] * scale, meta["cylinder_half_height"] * scale
    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "compiler", angle="radian")
    asset = ET.SubElement(root, "asset")
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name=name)
    ET.SubElement(body, "freejoint", name=f"{name}_joint")
    ET.SubElement(
        body, "geom", name=name, type="cylinder", size=_numbers([r, h]),
        mass=_numbers(meta["cylinder_mass"]), condim=str(int(meta["cylinder_condim"])),
        friction=_numbers(meta["cylinder_friction"]), solref=_numbers(meta["cylinder_solref"]),
        solimp=_numbers(meta["cylinder_solimp"]), group="3", contype="1", conaffinity="1",
    )  # fmt: skip
    for k in range(STRIPES):
        verts, faces = wedge(r, h, k)
        mesh = f"{name}_stripe_{k}"
        obj = "".join(f"v {_numbers(v)}\n" for v in verts)
        obj += "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)
        _write(folder / f"{mesh}.obj", obj)
        ET.SubElement(asset, "mesh", name=mesh, file=f"{mesh}.obj")
        colour = STRIPE_COLOURS[0] if k == 0 else STRIPE_COLOURS[1 + k % 2]
        ET.SubElement(body, "geom", name=mesh, type="mesh", mesh=mesh, mass="0", contype="0",
                      conaffinity="0", group="1", rgba=_rgba(colour))  # fmt: skip
    ET.indent(root)
    path = folder / f"{name}.xml"
    _write(path, ET.tostring(root, encoding="unicode") + "\n")
    return path


def parking(i: int) -> tuple[float, float, float]:
    x, y, z = PARKING["origin"]
    row, column = divmod(i, PARKING["columns"])
    return (x + PARKING["spacing"] * column, y + PARKING["spacing"] * row, z)


# ---------------------------------------------------------------------------- scene building


CYLINDERS = "cylinders/"
"""The prefix of the cylinders' names in the compiled scene."""


def scene_files(artifacts: dict, meta: dict) -> dict:
    """The assembly unpacked and the cylinders written, in the entry's cache (the assembly keyed
    by the archive's sha256): ``assembly`` (its scene file), ``cylinders`` (size -> MJCF file)."""
    archive = Path(artifacts["l30_left_bench.tar.gz"])
    root = gallery.cache_dir() / NAME / "scene"
    assembly = extract_assembly(archive, root / assets.sha256(archive)[:16])
    cylinders = {s: write_cylinder(root / "cylinders", meta, s) for s in SIZES}
    return {"assembly": assembly, "cylinders": cylinders}


def bench_model(files: dict) -> mujoco.MjModel:
    """The assembly, LW-v0's floor drawn but colliding with nothing, and the six cylinders, each
    attached at its parking place (its ``qpos0``)."""
    spec = mujoco.MjSpec.from_file(str(files["assembly"]))
    objects._add_to_spec(spec, "floor", workstation.floor_cfg())
    for geom in spec.body("floor").geoms:  # a plane or box here would catch parked cylinders
        geom.contype, geom.conaffinity = 0, 0
    for i, s in enumerate(SIZES):
        cylinder = mujoco.MjSpec.from_file(str(files["cylinders"][s]))
        frame = spec.worldbody.add_frame(pos=list(parking(i)), quat=[1.0, 0.0, 0.0, 0.0])
        frame.attach_body(cylinder.body(cylinder_name(s)), CYLINDERS, "")
    return spec.compile()


# ---------------------------------------------------------------------------- scene


class RotationScene:
    """The interactive episode. :meth:`press` takes the panel's buttons (``"start"`` with a size
    index, and optionally a stored grasp row; ``"reset"``); :meth:`step` advances one decision:
    :meth:`_begin` (the button, the policy), :meth:`_physics`, :meth:`_end` (the episode's
    bookkeeping). :meth:`tick` is the viewer's 60 Hz step: the same decision split over
    ``DECIMATION // TICK_STEPS`` ticks.

    States: ``empty`` -> Start -> ``rotating`` -> (the cylinder drops) ``dropped``; Start or
    Reset from any state. Reset takes the cylinder out and returns the hand to its zero pose.

    ``model`` and ``data`` are the scene's MuJoCo model and data (what the viewers draw)."""

    def __init__(self, model: mujoco.MjModel, actor: Actor, meta: dict, grasps: dict, placement):
        self.actor, self.meta, self.grasps = actor, meta, grasps
        self.placement = placement
        self.model, self.data = model, mujoco.MjData(model)
        m = model
        joints = [HAND + str(j) for j in meta["joints"]]
        self.qadr = np.array([m.joint(j).qposadr[0] for j in joints])
        hand = [j for j in range(m.njnt) if m.joint(j).name.startswith(HAND)]
        self.hand_qadr, self.hand_dof = m.jnt_qposadr[hand], m.jnt_dofadr[hand]
        self.follow = [
            (m.joint(f"{HAND}lh_{f}_dip").qposadr[0], m.joint(f"{HAND}lh_{f}_pip").qposadr[0])
            for f in COUPLED_FINGERS
        ]
        act = {m.joint(m.actuator_trnid[a, 0]).name: a for a in range(m.nu)}
        self.act = np.array([act[j] for j in joints])
        limits = np.array([m.joint(j).range for j in joints], dtype=np.float64)
        bodies = [m.body(CYLINDERS + cylinder_name(s)).id for s in SIZES]
        self.obj = [int(m.jnt_qposadr[m.body_jntadr[b]]) for b in bodies]
        self.obj_dof = [int(m.jnt_dofadr[m.body_jntadr[b]]) for b in bodies]
        self.obj_geom = [m.geom(CYLINDERS + cylinder_name(s)).id for s in SIZES]
        tips = [m.body(HAND + str(b)).id for b in meta["fingertips"]]
        self.tip_of_body = {b: k for k, b in enumerate(tips)}
        mass = meta["cylinder_mass"]
        for s, b in zip(SIZES, bodies):  # what the engine holds is the trained cylinder
            r, h = meta["cylinder_radius"] * s, 2 * meta["cylinder_half_height"] * s
            inertia = [mass * (3 * r * r + h * h) / 12] * 2 + [mass * r * r / 2]
            if abs(m.body_mass[b] - mass) > 1e-6 * mass or not np.allclose(
                m.body_inertia[b], inertia, rtol=1e-5, atol=1e-12
            ):
                raise RuntimeError(f"{cylinder_name(s)} does not have the trained mass and inertia")
        self.f6 = np.zeros(6)
        self.choice = SIZES.index(1.0)  # the panel's size
        self.ticks = 0  # ticks into the current decision
        self.sent = np.zeros(len(joints))  # the targets held
        self._init_episode(limits)
        self._write_rest()  # every cylinder parked, the hand at its zero pose

    # -- shared with linker-sim-isaac

    def _init_episode(self, limits):
        self.lo, self.hi = limits[:, 0], limits[:, 1]
        self.target_lo, self.target_hi = self.lo * TARGET_LIMIT_SCALE, self.hi * TARGET_LIMIT_SCALE
        self.rng = np.random.default_rng()
        self.speed = 0.0  # simulated seconds per wall-clock second (set by the viewer loop)
        self.size = None  # index into SIZES of the cylinder in the hand
        self.state, self.pending = "empty", None
        self.message = self.status()

    def press(self, button: str, size: int | None = None, row: int | None = None):
        """Queue a button press; it takes effect at the next :meth:`step`."""
        self.pending = (button, size, row)

    def _start(self, size: int, row: int | None):
        """The chosen size's cylinder in a stored grasp (random unless ``row`` is given)."""
        self._clear()
        g = self.grasps[SIZES[size]]
        row = int(self.rng.integers(len(g["q"]))) if row is None else row
        q0 = g["q"][row].astype(np.float64)
        x, y, z, w = g["object_quat_xyzw"][row].astype(np.float64)
        pos = self.placement.point(g["object_pos"][row])
        quat = self.placement.orientation((w, x, y, z))
        self.size, self.row = size, row
        self._write_start(q0, pos, quat)
        self.targets = q0.copy()
        self.anchor, self.pos, self.prev_quat, self.axis0 = pos, pos, quat, z_axis(quat)
        self.prev_raw = np.zeros(5)
        self.frames = [self._frame(q0, self.targets, np.zeros(5))] * 3
        self.priv_static = np.array([1.0, self.meta["cylinder_mass"], 0, 0, 0, SIZES[size]])
        self.decisions, self.rot, self.omega, self.verdict = 0, 0.0, 0.0, None
        self.state, self.reason = "rotating", ""
        self.message = self.status()

    def _reset(self):
        self._clear()
        self._write_rest()
        self.size, self.state = None, "empty"
        self.message = self.status()

    def _frame(self, q, targets, tactile) -> np.ndarray:
        dof_norm = (2 * q - self.hi - self.lo) / (self.hi - self.lo + 1e-8)
        return np.clip(np.concatenate((dof_norm, targets, tactile)), -OBS_CLIP, OBS_CLIP)

    def _decide(self) -> np.ndarray:
        """The new targets from the policy's mean action."""
        offset = self.placement.offset_back(self.pos - self.anchor)
        priv = np.clip(np.concatenate((offset, self.priv_static)), -OBS_CLIP, OBS_CLIP)
        self.action = np.clip(self.actor(np.concatenate(self.frames), priv), -1.0, 1.0)
        self.targets = np.clip(self.targets + ACTION_SCALE * self.action, self.target_lo, self.target_hi)
        return self.targets

    def _after(self, q, pos, quat, forces):
        """After a decision's physics: the fingertip signal, ω_z, the terminations."""
        dt = DECIMATION / PHYSICS_HZ
        self.omega = float(rotvec(quat_mul(quat, quat_conj(self.prev_quat)))[2] / dt)
        self.pos, self.prev_quat = pos, quat
        raw = np.minimum(forces, TACTILE_CLIP)
        tactile = TACTILE_SMOOTH * raw + (1 - TACTILE_SMOOTH) * self.prev_raw
        self.prev_raw = raw
        self.decisions += 1
        self.rot += self.omega
        # The training criterion is judged before the terminations, on purpose: the training
        # evaluation counts an episode that reaches its time limit as held even if it ends
        # there, as the research reference runner does (held at decision 400, then checked).
        # A drop at decision 400 is still a success; at 401 it keeps the verdict.
        if self.decisions == SUCCESS_DECISIONS:
            self.verdict = self.rot / self.decisions >= MIN_ROT_SPEED
        if abs(pos[2] - self.anchor[2]) > HEIGHT_WINDOW:
            self.state, self.reason = "dropped", "it left the 4 cm height window"
        elif float(np.clip(z_axis(quat) @ self.axis0, -1, 1)) < math.cos(MAX_TILT):
            self.state, self.reason = "dropped", "it tilted more than 45°"
        self.frames = [*self.frames[1:], self._frame(q, self.targets, tactile)]
        self.message = self.status()

    def status(self) -> str:
        if self.state == "empty":
            return "Pick a size and press Start."
        t = self.decisions * DECIMATION / PHYSICS_HZ
        mean = self.rot / max(self.decisions, 1)
        turns = self.rot * DECIMATION / PHYSICS_HZ / (2 * math.pi)
        text = (f"{SIZES[self.size]:.1f}× cylinder, {t:.1f} s: {turns:.2f} turns, "
                f"mean {mean:.2f} rad/s, now {self.omega:.2f} rad/s")  # fmt: skip
        if self.verdict is not None:
            text += f". At 20 s: {'success' if self.verdict else 'too slow'} (training criterion)"
        if self.state == "dropped":
            text += f". Dropped: {self.reason}"
        return text + "."

    def _begin(self):
        """The pending button; the new targets while rotating (else None: hold)."""
        if self.pending is not None:
            (button, size, row), self.pending = self.pending, None
            if button == "reset":
                self._reset()
            elif button == "start":
                self._start(size, row)
        return self._decide() if self.state == "rotating" else None

    def _end(self, viewer_reset: bool):
        """After the decision's physics: the viewer's own Reset, or the episode's bookkeeping."""
        if viewer_reset:
            self._reset()
        elif self.state == "rotating":
            self._after(*self._read())

    def step(self):
        """One decision."""
        self._end(self._physics(self._begin()))

    def tick(self):
        """One viewer tick (1/60 s): the decision's first half on its first tick, then
        :data:`TICK_STEPS` physics steps, the decision's bookkeeping on its last tick."""
        if self.ticks == 0:
            self._prepare(self._begin())
        self._steps(TICK_STEPS)
        mujoco.mj_kinematics(self.model, self.data)  # the poses the viewers draw
        self.ticks = (self.ticks + 1) % (DECIMATION // TICK_STEPS)
        if self.ticks == 0:
            self._end(False)

    # -- the engine

    def _read(self):
        """Joint positions (16), the cylinder's position and orientation (w, x, y, z) in the
        bench frame, the fingertips' contact force magnitudes with it (5). Read from ``qpos``
        and the last step's contacts, as the step left them (no ``mj_forward``: it would
        recompute the contact forces)."""
        d, a = self.data, self.obj[self.size]
        return d.qpos[self.qadr].copy(), d.qpos[a : a + 3].copy(), d.qpos[a + 3 : a + 7].copy(), self._tips()

    def _tips(self) -> np.ndarray:
        """Each fingertip's contact force with the active cylinder: the sum over its constrained
        contacts of the full contact force (normal and friction), in the world frame, on the
        cylinder; its magnitude."""
        m, d = self.model, self.data
        cylinder = self.obj_geom[self.size]
        out = np.zeros((5, 3))
        for i in range(d.ncon):
            c = d.contact[i]
            if c.efc_address < 0 or cylinder not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == cylinder else c.geom1
            k = self.tip_of_body.get(int(m.geom_bodyid[other]))
            if k is None:
                continue
            mujoco.mj_contactForce(m, d, i, self.f6)
            force = c.frame.reshape(3, 3).T @ self.f6[:3]  # world frame, geom1 -> geom2
            out[k] += force if c.geom2 == cylinder else -force  # every contact seen from one side
        return np.linalg.norm(out, axis=-1)

    def _write_hand(self, q: np.ndarray):
        """The hand's joints at its zero pose with the 16 policy joints at ``q`` (each DIP at its
        PIP), at rest, with their targets there (the wrist's at 0)."""
        m, d = self.model, self.data
        d.qpos[self.hand_qadr] = m.qpos0[self.hand_qadr]
        d.qpos[self.qadr] = q
        for follower, leader in self.follow:
            d.qpos[follower] = d.qpos[leader]
        d.qvel[self.hand_dof] = 0.0
        d.ctrl[:] = 0.0
        d.ctrl[self.act] = q
        self.sent = np.array(q, dtype=np.float64)

    def _write_start(self, q0, pos, quat):
        """The episode's start, as the reference runner's: everything reset (every cylinder at
        its parking place, at rest, no warm start), the hand in the grasp, the cylinder in it."""
        m, d, a = self.model, self.data, self.obj[self.size]
        mujoco.mj_resetData(m, d)
        self._write_hand(q0)
        d.qpos[a : a + 3], d.qpos[a + 3 : a + 7] = pos, quat
        mujoco.mj_forward(m, d)
        self.ticks = 0

    def _write_rest(self):
        """Everything reset: the hand back in its zero pose, at rest; every cylinder parked."""
        mujoco.mj_resetData(self.model, self.data)
        self._write_hand(np.zeros(len(self.act)))
        mujoco.mj_forward(self.model, self.data)
        self.ticks = 0

    def _prepare(self, targets):
        """Before a decision's physics: the waiting cylinders back in place (they fall freely,
        0.6 m apart with nothing below), a dropped cylinder that fell through the floor too (it
        collides with nothing; the parking places are below it, so a parked cylinder stays
        parked), and the targets (None: hold the last ones)."""
        for i in range(len(SIZES)):
            if i != self.size:
                self._park(i)
        if self.state == "dropped":
            if self.data.qpos[self.obj[self.size] + 2] < workstation.FLOOR_TOP:
                self._park(self.size)
        if targets is not None:
            self.sent = np.array(targets, dtype=np.float64)
        self.data.ctrl[self.act] = self.sent

    def _steps(self, n: int):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def _physics(self, targets) -> bool:
        """One decision of physics towards ``targets`` (None: hold the last ones); whether the
        viewer reset the scene (never: the viewers here have no reset of their own)."""
        self._prepare(targets)
        self._steps(DECIMATION)
        return False

    def _park(self, i: int):
        m, d = self.model, self.data
        a, v = self.obj[i], self.obj_dof[i]
        d.qpos[a : a + 7] = m.qpos0[a : a + 7]
        d.qvel[v : v + 6] = 0.0
        d.qacc_warmstart[v : v + 6] = 0.0

    def _clear(self):
        """Every cylinder parked."""
        for i in range(len(SIZES)):
            self._park(i)


# ---------------------------------------------------------------------------- panel


def make_panel(scene: RotationScene) -> Panel:
    """The panel: the size, Start and Reset, the status (the viewer adds the speed line)."""
    panel = Panel(NAME)
    labels = [f"{s:.1f}× ({40 * s:.0f} mm)" for s in SIZES]
    panel.select("Size", labels, lambda i: setattr(scene, "choice", i), index=scene.choice)
    panel.button("Start", lambda: scene.press("start", scene.choice))
    panel.button("Reset", lambda: scene.press("reset"))
    panel.text(lambda: scene.message)
    return panel


# ---------------------------------------------------------------------------- entry point


def scene(artifacts: dict) -> RotationScene:
    """The scene with the policy, from the entry's artifacts (file name -> path)."""
    actor, meta = load_policy(artifacts["policy.npz"])
    grasps = load_grasps(artifacts["grasps.npz"])
    model = bench_model(scene_files(artifacts, meta))
    return RotationScene(model, actor, meta, grasps, Placement.of(model, meta))


def run(artifacts: dict, viewer: str = "studio", port: int = 0) -> viewers.Stats:
    """Open the scene in ``viewer`` (``"studio"`` or ``"viser"``); returns when stopped
    (Ctrl+C)."""
    s = scene(artifacts)
    camera = (CAMERA["eye"], CAMERA["lookat"])
    return viewers.run(s, make_panel(s), step=s.tick, viewer=viewer, port=port, camera=camera)
