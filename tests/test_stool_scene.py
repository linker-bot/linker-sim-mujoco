"""The ``stool-assembly`` entry in its MuJoCo scene, without a browser.

The controller is linker-sim-isaac's (``tests/test_stool_gallery.py`` replays a recorded run of
it act for act). Here, the parts the engine adds:

- the contacts' names: every predicate of the controller classifies a contact with this
  station's names as it classifies the same contact with linker-sim-isaac's (from the recorded
  run's name table), so it finds the held part, the seat and the robot here as there;
- the scene, with linker-sim-isaac's acceptance checks (``tests/gpu/stool_gallery_check.py``):
  the replay's last frame has every leg and foot in place; after Reset no part moves and none
  touches the robot; One leg and Feet end with their parts in place, in the expected simulated
  time; Reset mid-run puts the scene back; a pause holds the run and it resumes to its end;
- determinism: on the CPU a live run is the same every time, bit for bit, so the entry's one
  run per mode is its result (linker-sim-isaac measures rates over 10 runs on the GPU).

The whole stool live takes about 3-4 minutes of computer time; it is marked ``slow`` and runs
before a release (``pytest -m slow``).
"""

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pytest

from linker_sim_mujoco import gallery

pytestmark = pytest.mark.gallery

NAME = "stool-assembly"
TRANSCRIPT = Path(__file__).with_name("data") / "stool_one_leg_transcript.jsonl.gz"
play = gallery.load(NAME)
controller = play.controller


@pytest.fixture(scope="module")
def scene():
    return play.scene(gallery.fetch(NAME))


def positions(scene):
    state = scene.sim.state()["objects"]
    return {name: np.asarray(state[name]["position"]) for name in controller.NAMES}


def run_mode(scene, mode):
    scene.press("mode", mode)
    scene.step()
    scene.press("reset")
    scene.step()
    scene.press("start")
    scene.step()  # runs the controller to its outcome
    d = scene.env.data
    return scene.outcome, scene.sim_time, np.concatenate((d.qpos, d.qvel))


# ---------------------------------------------------------------------------- the names


def isaac_names() -> list[str]:
    with gzip.open(TRANSCRIPT, "rt") as f:
        return json.loads(f.readline())["names"]


def classify(contact) -> tuple:
    """Everything the controller decides from one contact's names (force 1 N)."""
    found = [contact]

    class Sim:  # get_contacts reads the contacts through sim.contacts
        def contacts(self, bodies, limit):
            return {**controller.select_contacts(found, bodies, limit), "overflow": []}

    pair = contact["bodies"]
    return (  # the controller selects contacts by a part's name, or takes them all
        tuple(controller.select_contacts(found, [part])["matched"] for part in controller.NAMES),
        controller.hands_clear(found),
        tuple(tuple(sorted(controller.get_contacts(Sim(), part=p).items())) for p in controller.NAMES),
        tuple(controller.body_is(b, p) for b in pair for p in controller.NAMES),
        any("hand_" in b or "arm_AR5" in b for b in pair),  # fit_foot's robot check
    )


def test_contacts_classify_as_isaacs(scene):
    """The same contacts, named as linker-sim-isaac names them and as this station does: a hand
    link on each part, each part on the seat and on the table, a leg on a foot; every
    predicate agrees."""
    isaac = isaac_names()
    mine = scene.sim

    def isaac_body(part):
        return next(n for n in isaac if n == f"_World_envs_env_0_{part}")

    def isaac_geom(part):
        return next(n for n in isaac if n.startswith(f"/World/envs/env_0/{part}/part_"))

    hand_body = next(n for n in isaac if n.startswith("_World_envs_env_0_left") and n.endswith("hand_lh_index_distal"))
    hand_geom = next(n for n in isaac if n.startswith("/World/envs/env_0/left") and "hand_lh_index_distal/" in n)
    table_body = next(n for n in isaac if n.startswith("_World_envs_env_0_support"))
    table_geom = next(n for n in isaac if n.startswith("/World/envs/env_0/support"))
    m = scene.env.model

    def native_body(name):
        return mine.body_names[m.body(name).id]

    def native_geom(body):
        return mine.geom_names[next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(body).id)]

    native_hand = ("/left/hand_lh_index_distal", native_geom("left/hand_lh_index_distal"))
    support = next(m.body(i).name for i in range(m.nbody) if m.body(i).name.startswith("support"))
    native_table = (native_body(support), native_geom(support))
    assert native_hand[0] in mine.body_names
    cases = []
    for part in controller.NAMES:
        isaac_part = (isaac_body(part), isaac_geom(part))
        native_part = (native_body(part), native_geom(part))
        assert native_part == (f"/{part}", f"{part}/part_0")
        cases.append(((hand_body, hand_geom), isaac_part, native_hand, native_part))
        cases.append(((table_body, table_geom), isaac_part, native_table, native_part))
        if part != controller.SEAT:
            seat = controller.SEAT
            cases.append(((isaac_body(seat), isaac_geom(seat)), isaac_part,
                          (native_body(seat), native_geom(seat)), native_part))  # fmt: skip
    cases.append(((isaac_body("leg_1"), isaac_geom("leg_1")), (isaac_body("foot_1"), isaac_geom("foot_1")),
                  (native_body("leg_1"), native_geom("leg_1")), (native_body("foot_1"), native_geom("foot_1"))))  # fmt: skip
    for a, b, na, nb in cases:
        for (x, y), (nx, ny) in (((a, b), (na, nb)), ((b, a), (nb, na))):  # both orders
            theirs = {"bodies": [x[0], y[0]], "geoms": [x[1], y[1]], "normal_force": 1.0}
            ours = {"bodies": [nx[0], ny[0]], "geoms": [nx[1], ny[1]], "normal_force": 1.0}
            assert classify(theirs) == classify(ours), (theirs, ours)


# ---------------------------------------------------------------------------- the scene


def test_the_replay_starts_when_the_viewer_has_opened(monkeypatch):
    """A viewer that takes a while to open (Studio's first launch: up to a minute) does not
    skip the replay ahead: its first frame is near the recording's start."""

    class SlowFront:
        def __init__(self, panel):
            self.panel = panel

        def open(self, env):
            time.sleep(1.0)  # 4 s of replay at the default 4x
            return "about:blank"

        def is_open(self):
            return True

        def poll(self):
            pass

        def show(self, *args):
            pass

        def close(self):
            pass

    monkeypatch.setattr(play.viewers, "_front_end", lambda viewer, panel, **kw: SlowFront(panel))
    seen = []

    def script(scene, front):
        seen.append(scene.replay_time)
        return len(seen) < 2  # stop after the first frame

    play.run(gallery.fetch(NAME), script=script)
    assert seen[0] == 0.0 and seen[1] < 0.5, seen


def test_replay_ends_assembled(scene):
    scene.press("mode", "replay")
    scene.step()
    scene._show(len(scene.replay["t"]) - 1)
    assert controller.matches(scene.sim.state()) == (4, 4)


def test_after_reset_nothing_moves_and_the_robot_touches_nothing(scene):
    scene.press("mode", "one-leg")
    scene.step()
    before = positions(scene)
    touched = False
    for _ in range(60):
        scene.env.step()  # every action holds home
        touched |= not scene.sim.hands_clear()
    after = positions(scene)
    assert max(1000 * np.linalg.norm(after[n] - before[n]) for n in controller.NAMES) < 2
    assert not touched


def test_one_leg_succeeds_and_runs_the_same_every_time(scene):
    first = run_mode(scene, "one-leg")
    second = run_mode(scene, "one-leg")
    assert first[0] == "whole-seated" and 35 < first[1] < 110, first[:2]
    assert controller.matches(scene.sim.state()) == (1, 0)
    assert first[1] == second[1] and np.array_equal(first[2], second[2])  # bit for bit


@pytest.mark.timeout(600)  # about 210 s simulated: 134 s to 230 s on GitHub's runners
def test_feet_succeed(scene):
    outcome, sim_s, _ = run_mode(scene, "feet")
    assert outcome == "whole-seated" and 150 < sim_s < 300, (outcome, sim_s)
    assert controller.matches(scene.sim.state()) == (4, 4)


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_whole_stool_succeeds(scene):
    outcome, sim_s, _ = run_mode(scene, "whole")
    assert outcome == "whole-seated" and 300 < sim_s < 500, (outcome, sim_s)
    assert controller.matches(scene.sim.state()) == (4, 4)


def test_reset_mid_run_puts_the_scene_back(scene):
    scene.press("mode", "one-leg")
    scene.step()
    scene.press("reset")
    scene.step()
    reset_positions = positions(scene)
    ticked = scene.ticked

    def press_reset():
        ticked()
        if scene._tick == 300:
            scene.press("reset")

    scene.ticked = press_reset
    scene.press("start")
    try:
        scene.step()  # interrupted by the reset
    finally:
        scene.ticked = ticked
    scene.step()  # handles it
    after = positions(scene)
    assert scene.state == "ready" and scene.sim_time == 0.0
    assert max(1000 * np.linalg.norm(after[n] - reset_positions[n]) for n in controller.NAMES) == 0.0


def test_a_pause_holds_the_run_and_it_resumes_to_its_end(scene):
    scene.press("mode", "one-leg")
    scene.step()
    scene.press("reset")
    scene.step()
    calls = []

    def pause_and_resume(s, viz):
        if s._tick == 300 and not s.paused and not calls:
            s.press("pause")
        if s.paused:
            calls.append(s._tick)
            if len(calls) == 10:
                s.press("pause")  # resume
        return True

    scene.hook = pause_and_resume
    scene.press("start")
    try:
        scene.step()  # runs to the outcome, through the pause
    finally:
        scene.hook = None
    assert len(calls) == 10 and calls[0] == 300 and set(calls) == {300}
    assert scene.outcome == "whole-seated"
