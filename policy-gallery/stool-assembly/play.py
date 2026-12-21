"""Assemble the Fabrica stool (gallery entry ``stool-assembly``).

``linker-sim-mujoco gallery run stool-assembly`` opens one LW-v0 workstation in the viewer with
the nine parts of a stool on the table: a seat (face down), four legs and four feet, scaled
2.5x. Both arms and O6 hands put it together: each leg into its socket in the seat, then a
foot onto the end of each leg. The stool is the ``stool_circular`` model of the Fabrica
project by Yunsheng Tian et al. (MIT licence, github.com/yunshengtian/Fabrica).

The controller is scripted, not learned (``controller.py``): every tick it reads the
ground truth of the simulator (the parts' and palms' poses, the contacts) and corrects the
arm's path from it. It runs on one fixed layout (``default``). It is fabrica-stool-gt's
controller, retuned for linker-sim-isaac 2.0; this entry is linker-sim-isaac 2.1.0's of the same
name on MuJoCo, with the same ``controller.py`` (``tools/check_copies.py``).

Modes (the panel):

- **Whole stool, replay** (opens playing): a recorded run of the controller on
  linker-sim-isaac's physics (linker-lw-v0 2.0.0, 365 s), shown by posing the robot and parts
  frame by frame, without stepping physics. **Speed** cycles 1x / 2x / 4x / 8x.
- **Whole stool, live**: the controller assembles the stool on this product's physics, in
  about 404 s of simulated time. The run is deterministic on the CPU: every run is the same,
  and it ends with all eight parts in place.
- **One leg, live** (about 43 s) and **Feet, live** (the four legs placed in their sockets,
  then the four feet; about 212 s): deterministic too, and they succeed.

The live modes run as fast as one CPU core allows (about 2-3x real time on the development
machine). **Start** runs a live mode from the reset scene; **Pause / Play** holds it (and
the replay); **Reset** puts every part back. The panel shows what the controller is doing,
how many legs and feet are in place, the simulated time and the speed.

Robot: LW-v0 as shipped, both arms taking joint targets (``ArmAction``) and both hands
taking shaft targets (``HandAction``), at 60 Hz. Contacts are read from MuJoCo as the
controller was developed with: each contact's bodies, geoms and normal force (none if it
makes no constraint). Body names carry a leading ``/`` (``/leg_1``, ``/left/hand_...``):
the controller tells a part's body by its name ending in ``/<part>`` or ``_<part>``, as
linker-sim-isaac names them.

The viewer's loop is this entry's own, not ``viewer.run``: a live run is one call into the
controller, which steps the station tick by tick; each tick serves the panel and every
``RENDER_EVERY``-th one draws.
"""

from __future__ import annotations

import importlib.util
import io
import sys
import tarfile
import time
from pathlib import Path

import mujoco
import numpy as np

from linker_sim_mujoco import objects, workstation
from linker_sim_mujoco import viewer as viewers
from linker_sim_mujoco.viewer import Panel
from linker_sim_mujoco.viewer.panel import _Text

ARCHIVE = "fabrica_stool.tar.gz"
CAMERA = {"eye": (1.15, -0.75, 0.05), "lookat": (0.36, 0.0, -0.42)}
"""Initial viewer camera [m], environment frame: in front of the table, right of the seat."""
RENDER_EVERY = 2  # live modes: render every 2nd control tick (30 frames per simulated second)
REPLAY_SPEEDS = (1, 2, 4, 8)
REPLAY_SPEED = 4  # the replay opens playing at this speed
FRAME_TIME = 1 / 60  # wall-clock seconds per viewer frame when no physics runs
MODES = {
    "replay": "Whole stool, replay",
    "whole": "Whole stool, live",
    "one-leg": "One leg, live",
    "feet": "Feet, live",
}


def _controller():
    """``controller.py`` from this folder, registered before it runs (dataclasses)."""
    name = f"{__name__}_controller"
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("controller.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


controller = _controller()


# ---------------------------------------------------------------------------- artifacts


def load_archive(path) -> dict[str, bytes]:
    """The files of ``fabrica_stool.tar.gz`` by name."""
    with tarfile.open(path, "r:gz") as archive:
        files = {
            Path(member.name).name: archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        }
    expected = {f"{i}.obj.gz" for i in range(9)} | {"collisions.npz", "whole_replay.npz"}
    if missing := expected - set(files):
        raise RuntimeError(f"{ARCHIVE} lacks {', '.join(sorted(missing))}")
    return files


def load_parts(files):
    """Each part's collision pieces, visual mesh and mass, at 2.5x."""
    with np.load(io.BytesIO(files["collisions.npz"])) as archive:
        parts = {name: controller.collision_parts(archive, name) for name in controller.NAMES}
    visuals = {
        name: controller.visual_part(files[f"{controller.NUMBERS[name]}.obj.gz"], name)
        for name in controller.NAMES
    }
    masses = {name: controller.mass(parts[name]) for name in controller.NAMES}
    return parts, visuals, masses


def load_replay(files) -> dict:
    with np.load(io.BytesIO(files["whole_replay.npz"])) as d:
        return {k: d[k] for k in d.files}




# ---------------------------------------------------------------------------- environment

STOOL_SOLVER = {"integrator": "implicitfast", "impratio": 10.0}
"""The stool scene's solver options: linker-lw-v0 2.0.0's, not LW-v0's own (the discrete integrator
and impratio 1000 from 2.3.0 on). The controller was tuned on them, while a held foot still slipped
in the hand; under LW-v0's options the feet are held firmly and the controller does not fit them
yet. The other gallery entries use LW-v0's options."""


def station(layout, visuals, masses) -> workstation.Station:
    """One LW-v0 station, its default actions (both arms and hands), the nine parts at their
    places on the table, with :data:`STOOL_SOLVER`."""
    parts = {}
    for name in controller.NAMES:
        position, (w, x, y, z) = layout.place(name)
        parts[name] = objects.object_cfg(
            layout.parts[name], masses[name], pos=tuple(position), rot=(x, y, z, w), visual=visuals[name]
        )
    result = workstation.Station(parts)
    result.model.opt.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + STOOL_SOLVER["integrator"].upper())
    result.model.opt.impratio = STOOL_SOLVER["impratio"]
    return result


def count_due(previous: int | None, k: int, last: int) -> bool:
    """Whether the replay's parts-in-place count is due when entry ``k`` is shown after
    ``previous``: about once a second of replay (every 15 entries) and at the last entry. At
    speed a frame skips entries, so it is due when ``k`` enters a new group of 15, not when it
    is a multiple of 15."""
    return previous is None or k // 15 != previous // 15 or k == last


class Interrupted(Exception):
    """The panel asked for another mode, a reset, or the window closed: the run stops."""


class LiveSim:
    """``controller.Sim`` on the live station. ``act`` steps the physics, draws every
    ``RENDER_EVERY``-th tick and serves the panel; a reset, a mode change or closing the
    viewer raises :class:`Interrupted` there, which unwinds the controller."""

    def __init__(self, scene: StoolScene):
        self.scene = scene
        self.station = station = scene.env
        m = station.model
        self.bodies = {name: m.body(name).id for name in controller.NAMES}
        self.free = {name: int(m.jnt_dofadr[m.body_jntadr[b]]) for name, b in self.bodies.items()}
        # The controller's names: a body's with a leading "/" (it tells a part by a name
        # ending in "/<part>"), a geom's as compiled.
        self.body_names = ["/" + m.body(i).name for i in range(m.nbody)]
        self.geom_names = [m.geom(i).name or f"geom{i}" for i in range(m.ngeom)]
        self.joints = {
            side: {m.joint(j).name.removeprefix(f"{side}/"): int(m.jnt_qposadr[j])
                   for j in range(m.njnt) if m.joint(j).name.startswith(f"{side}/")}
            for side in workstation.SIDES
        }  # fmt: skip
        self._force = np.zeros(6)

    # -- controller.Sim

    def state(self) -> dict:
        m, d = self.station.model, self.station.data
        objects_ = {}
        velocity = np.zeros(6)
        for name, b in self.bodies.items():
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, velocity, 0)
            dof = self.free[name]
            objects_[name] = {
                "position": d.xpos[b].tolist(),
                "orientation_wxyz": d.xquat[b].tolist(),
                "linear_velocity": d.qvel[dof : dof + 3].tolist(),  # the body origin's, world
                "angular_velocity": velocity[:3].tolist(),
            }
        palms, robots = {}, {}
        for side in workstation.SIDES:
            position, (x, y, z, w) = self.station.palm_pose(side)
            palms[f"{side}_arm"] = {"palm": {"position": position.tolist(), "orientation_wxyz": [w, x, y, z]}}
            actions = self.station.actions
            robots[f"{side}_arm"] = {
                "commands": {
                    "arm": actions[f"arm_{side}"].raw_actions[0].tolist(),
                    "hand": actions[f"hand_{side}"].processed_actions[0].tolist(),
                }
            }
        return {"objects": objects_, "end_effectors": palms, "robots": robots}

    def contacts(self, bodies=None, limit=2000) -> dict:
        return {**controller.select_contacts(self._contacts(), bodies, limit), "overflow": []}

    def hands_clear(self) -> bool:
        return controller.hands_clear(self._contacts())

    def act(self, joint_targets: dict, steps: int) -> None:
        left, right = joint_targets["left_arm"], joint_targets["right_arm"]
        if len(left) != 13 or len(right) != 13:
            raise ValueError("joint targets need seven arm and six hand commands per side")
        for _ in range(steps):
            self.scene.serve()
            self.station.step(arm_left=left[:7], arm_right=right[:7], hand_left=left[7:], hand_right=right[7:])
            self.scene.ticked()
            if self.scene._tick % RENDER_EVERY == 0:
                self.scene._render()

    def status(self, text: str) -> None:
        self.scene.doing = text

    # -- the station

    def reset(self, mode: str) -> None:
        """The case: every part at its place (as the research's ``load_case``), the legs
        seated for Feet, the robot at home."""
        self.station.reset()
        layout = self.scene.layout
        for name in controller.NAMES:
            self.place(name, *layout.place(name))
        if mode == "feet":
            seat = self.state()["objects"][controller.SEAT]["position"]
            for leg, slot, _ in controller.ORDER[0]:
                self.place(leg, layout.seated(seat, slot), [1.0, 0.0, 0.0, 0.0])
        mujoco.mj_forward(self.station.model, self.station.data)

    def place(self, name, position, quat_wxyz) -> None:
        w, x, y, z = quat_wxyz
        self.station.objects[name].set_pose(position, (x, y, z, w))

    def pose_frame(self, replay: dict, k: int) -> None:
        """Show entry ``k`` of the replay: joints and part poses, no physics step."""
        d = self.station.data
        for side, joints in self.joints.items():
            names = [str(n) for n in replay[f"joint_names_{side}_arm"]]
            for name, q in zip(names, replay[f"q_{side}_arm"][k].tolist(), strict=True):
                d.qpos[joints[name]] = q
        for i, name in enumerate(str(n) for n in replay["part_names"]):
            w, x, y, z = replay["part_q_wxyz"][k, i].tolist()
            self.station.objects[name].set_pose(replay["part_p"][k, i].tolist(), (x, y, z, w))
        mujoco.mj_kinematics(self.station.model, d)

    def _contacts(self) -> list[dict]:
        """The contacts of the last physics step: bodies, geoms, normal force (None for a
        contact that makes no constraint)."""
        m, d = self.station.model, self.station.data
        found = []
        for i in range(d.ncon):
            c = d.contact[i]
            geoms = (int(c.geom1), int(c.geom2))
            force = None
            if c.efc_address >= 0:
                mujoco.mj_contactForce(m, d, i, self._force)
                force = float(self._force[0])
            found.append({
                "bodies": [self.body_names[m.geom_bodyid[g]] for g in geoms],
                "geoms": [self.geom_names[g] for g in geoms],
                "normal_force": force,
            })  # fmt: skip
        return found


# ---------------------------------------------------------------------------- scene


class StoolScene:
    """The interactive scene. The panel calls :meth:`press`; :meth:`step` runs one viewer
    frame: a replay frame, or a whole live run (the controller), during which
    :meth:`serve` keeps the viewer and panel going."""

    def __init__(self, env, viz, layout, replay, hook=None, sim=None):
        self.env, self.viz, self.layout, self.replay = env, viz, layout, replay
        self.hook, self.closed = hook, False  # hook(scene, viz) -> False closes the scene
        self.sim = LiveSim(self) if sim is None else sim  # a stand-in in the CPU tests
        self.kinematics = controller.arms()  # the arms' IK, built once for every run
        self.mode = "replay"
        self.speed_index = REPLAY_SPEEDS.index(REPLAY_SPEED)
        self.pending: list[tuple[str, str | None]] = []
        self.paused = False
        self.state = "ready"  # ready, running, done
        self.doing, self.message = "", ""
        self.outcome = None
        self.seated = (0, 0)
        self.sim_time = 0.0
        self.speed = 0.0  # simulated seconds per wall-clock second
        self._clock = (time.perf_counter(), 0.0)
        self._tick = 0
        self.fps, self._frames = 0.0, (time.perf_counter(), 0)  # replay frames per second
        self._select("replay")

    # -- panel

    def press(self, button: str, value: str | None = None) -> None:
        self.pending.append((button, value))

    @property
    def replay_speed(self) -> int:
        return REPLAY_SPEEDS[self.speed_index]

    # -- one viewer frame

    def step(self) -> None:
        self._handle()
        if self.mode == "replay":
            self._replay_frame()
        elif self.state == "running":
            self._run()
        else:
            self._render()
            time.sleep(FRAME_TIME)

    def serve(self) -> None:
        """Between two live ticks: the panel's requests, Pause, a closed window."""
        if self.hook is not None and self.hook(self, self.viz) is False:
            self.closed = True
        if not self._open() or self._interrupting():
            raise Interrupted
        self._handle()
        if not self.paused:
            return
        while self.paused:
            self._render()
            time.sleep(FRAME_TIME)
            if self.hook is not None and self.hook(self, self.viz) is False:
                self.closed = True
            if not self._open() or self._interrupting():
                raise Interrupted
            self._handle()
        self._clock = (time.perf_counter(), self.sim_time)  # the pause is not running time

    def _interrupting(self) -> bool:
        """A pending Reset, or another mode: either ends the live run (choosing the mode
        already shown changes nothing)."""
        return any(b == "reset" or (b == "mode" and v != self.mode) for b, v in self.pending)

    def ticked(self) -> None:
        self._tick += 1
        self.sim_time = self._tick / 60
        if self._tick % 15 == 0:
            self.seated = controller.matches(self.sim.state())
        now = time.perf_counter()
        wall, simulated = self._clock
        if now - wall > 0.5:
            self.speed = (self.sim_time - simulated) / (now - wall)
            self._clock = (now, self.sim_time)

    # -- internals

    def _open(self) -> bool:
        return not self.closed and (self.viz is None or self.viz.is_open())

    def _render(self) -> None:
        """Draw: the station's state and the panel's lines to the viewer, and the panel's
        input that arrived back (its callbacks press the buttons)."""
        if self.viz is not None:
            self.viz.poll()
            lines = [e.line() for e in self.viz.panel._elements if isinstance(e, _Text)]
            self.viz.show(lines, [], "")

    def _handle(self) -> None:
        pending, self.pending = self.pending, []
        for button, value in pending:
            if button == "mode" and value != self.mode:
                self._select(value)
            elif button == "reset":
                self._select(self.mode)
            elif button == "start" and self.mode != "replay" and self.state == "ready":
                self.state = "running"
            elif button == "pause" and self.mode == "replay" and self.state == "done":
                self._select("replay")  # Play after the end: from the start
            elif button == "pause":
                self.paused = not self.paused
            elif button == "speed":
                self.speed_index = (self.speed_index + 1) % len(REPLAY_SPEEDS)

    def _select(self, mode: str) -> None:
        self.mode = mode
        self.paused = False
        self._shown = None
        self.sim.reset(mode)
        self._tick, self.sim_time, self.speed = 0, 0.0, 0.0
        self.seated = controller.matches(self.sim.state())
        self.doing = ""
        self.outcome = None
        if mode == "replay":
            self.state = "running"
            self.replay_time, self._last = 0.0, time.perf_counter()
            self.message = (
                "A recorded run on linker-sim-isaac's physics and linker-lw-v0 2.0.0 "
                f"({float(self.replay['t'][-1]):.0f} s)."
            )
            self._show(0)
        else:
            self.state = "ready"
            self.message = "Press Start."

    def _run(self) -> None:
        self._clock = (time.perf_counter(), 0.0)
        try:
            outcome = controller.run(self.sim, self.layout, self.mode, self.kinematics)
        except Interrupted:
            if not self.pending and self._open():
                self._select(self.mode)  # the viewer's own reset: put the parts back
            return  # otherwise the next frame selects the new mode or resets
        self.state = "done"
        self.doing = ""
        self.seated = controller.matches(self.sim.state())
        self.outcome = outcome
        self.message = (
            f"{controller.describe(outcome, self.mode)} ({self.sim_time:.0f} s simulated)"
        )

    def _replay_frame(self) -> None:
        now = time.perf_counter()
        if not self.paused and self.state == "running":
            self.replay_time += (now - self._last) * self.replay_speed
        self._last = now
        t = self.replay["t"]
        k = min(int(np.searchsorted(t, self.replay_time, side="right")) - 1, len(t) - 1)
        if self.replay_time >= t[-1]:
            self.state, self.replay_time = "done", float(t[-1])
        self._show(max(k, 0))
        self._render()
        start, frames = self._frames
        if now - start > 0.5:
            self.fps, self._frames = (frames + 1) / (now - start), (now, 0)
        else:
            self._frames = (start, frames + 1)
        time.sleep(max(0.0, FRAME_TIME - (time.perf_counter() - now)))

    def _show(self, k: int) -> None:
        if self._shown == k:
            return
        previous, self._shown = self._shown, k
        self.sim.pose_frame(self.replay, k)
        self.sim_time = float(self.replay["t"][k])
        self.speed = self.replay_speed if not self.paused and self.state == "running" else 0.0
        if count_due(previous, k, len(self.replay["t"]) - 1):
            self.seated = controller.matches(self.sim.state())

    def replay_button(self) -> str:
        """The replay's Pause/Play button: Play when paused or at the end."""
        return "Pause" if self.state == "running" and not self.paused else "Play"

    def status_lines(self) -> list[str]:
        legs, feet = self.seated
        running = self.state == "running" and not self.paused
        lines = [self.message] if self.message else []
        if self.doing and self.mode != "replay":
            lines.append(f"Now: {self.doing}")
        lines.append(f"In place: {legs} of 4 legs, {feet} of 4 feet")
        rate = (
            f"{self.speed:.2f}x real time" if running else ("paused" if self.paused else "stopped")
        )
        lines.append(f"Simulated time: {self.sim_time:.1f} s ({rate})")
        return lines




# ---------------------------------------------------------------------------- viewer


def make_panel(scene: StoolScene) -> Panel:
    """The panel on the viewers' fixed widgets: the mode, the buttons, the status lines.
    linker-sim-isaac's panel greys out a button that does not apply; here pressing it does
    nothing."""
    s = scene
    keys = list(MODES)
    panel = Panel("stool-assembly")
    panel.select("Mode", list(MODES.values()), lambda i: s.press("mode", keys[i]), index=keys.index(s.mode))
    panel.button("Start", lambda: s.press("start") if s.mode != "replay" and s.state == "ready" else None)
    panel.button(
        "Pause / Play",
        lambda: s.press("pause") if s.state == "running" or (s.mode == "replay" and s.state == "done") else None,
    )
    panel.button("Speed", lambda: s.press("speed") if s.mode == "replay" else None)
    panel.button("Reset", lambda: s.press("reset"))
    for i in range(STATUS_LINES):
        panel.text(lambda i=i: (s.status_lines() + [""] * STATUS_LINES)[i])
    panel.text(lambda: f"Replay speed: {s.replay_speed}x" if s.mode == "replay" else "")
    panel.text(lambda: "Scripted controller on the simulator's ground truth; one fixed layout, parts 2.5x.")
    return panel


STATUS_LINES = 4
"""Lines of :meth:`StoolScene.status_lines` the panel holds (the viewers draw a fixed set)."""


# ---------------------------------------------------------------------------- entry point


def scene(artifacts: dict, viz=None, hook=None) -> StoolScene:
    """The scene on its station, from the entry's artifacts (file name -> path); ``viz`` is
    the viewer's front end (None: no viewer, as in the tests)."""
    files = load_archive(artifacts[ARCHIVE])
    parts, visuals, masses = load_parts(files)
    layout = controller.Layout(parts)
    return StoolScene(station(layout, visuals, masses), viz, layout, load_replay(files), hook=hook)


def run(artifacts: dict, viewer: str = "studio", port: int = 0, script=None) -> None:
    """Open the scene in ``viewer`` (``"studio"`` or ``"viser"``); returns when stopped
    (Ctrl+C) or when ``script(scene, viz)``, called before every frame and between live
    ticks, returns False (the tests press the buttons with it)."""
    s = scene(artifacts, hook=script)
    camera = (CAMERA["eye"], CAMERA["lookat"])
    s.viz = front = viewers._front_end(viewer, make_panel(s), port=port, camera=camera)
    try:
        url = front.open(s.env)
        s._last = time.perf_counter()  # the replay's clock starts now, not before the viewer's start-up
        print(f"{viewers._NAMES[viewer]}: {url} (this computer only; Ctrl+C stops)", flush=True)
        while s._open() and (script is None or script(s, front) is not False):
            s.step()
    except KeyboardInterrupt:
        pass
    finally:
        front.close()


__all__ = ["run", "scene", "StoolScene", "LiveSim", "controller"]
