"""The ``l30-cylinder-rotation`` entry in its MuJoCo scene, without a browser.

The port is checked twice. Against linker-sim-isaac: for the decisions linker-sim-isaac's scene
recorded in one episode (size 1.0, stored grasp 0; ``tests/data/l30_gallery_reference.npz``,
recorded with linker-sim-isaac's ``tests/gpu/l30_gallery_check.py --record``), the same engine
readings give the same observation, privileged input, action and targets here. And in its own
scene, with linker-sim-isaac's acceptance bars (``tests/gpu/test_gallery_gpu.py``): sizes 0.8,
1.0 and 1.3 turn for the 20 s at more than 0.35 rad/s, size 1.0 succeeds, the wrist stays
within 1 mrad, the parked cylinders touch nothing, a dropped cylinder that fell through the
floor waits parked, and Reset parks every cylinder and returns the hand to its zero pose. The
viewer's 60 Hz ticks are the same physics as the tests' steps.

The entry's artifacts are downloaded into the user cache on first use, from the release the
manifest names.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from linker_sim_mujoco import gallery

pytestmark = pytest.mark.gallery

REFERENCE = Path(__file__).with_name("data") / "l30_gallery_reference.npz"
NAME = "l30-cylinder-rotation"
play = gallery.load(NAME)


@pytest.fixture(scope="module")
def scene():
    return play.scene(gallery.fetch(NAME))


def test_decisions_equal_isaacs_on_its_readings(scene):
    """The shared episode code, fed linker-sim-isaac's engine readings decision by decision,
    decides as linker-sim-isaac did, for the whole 20 s.

    Tolerances (the plan's): observation 1e-6, action 1e-3, targets 1e-6; the privileged
    input is exact. Measured: the joint ranges are float32 in linker-sim-isaac (float64 here),
    9e-8 apart, so the observation is within 7e-8; the float32 actor on the CPU is within
    1.4e-6 of linker-sim-isaac's on the GPU, and the targets within 6e-8."""
    ref = np.load(REFERENCE)
    assert np.abs(np.stack((scene.lo, scene.hi), -1) - ref["limits"]).max() < 1e-6
    scene.press("start", play.SIZES.index(1.0), int(ref["row"]))
    targets = scene._begin()  # the start, then the first decision
    for t in range(len(ref["targets"])):
        priv = np.concatenate((scene.placement.offset_back(scene.pos - scene.anchor), scene.priv_static))
        assert np.abs(np.concatenate(scene.frames) - ref["obs"][t]).max() < 1e-6, t
        assert np.array_equal(np.clip(priv, -play.OBS_CLIP, play.OBS_CLIP), ref["priv"][t]), t
        assert np.abs(scene.action - ref["action"][t]).max() < 1e-3, t
        assert np.abs(targets - ref["targets"][t]).max() < 1e-6, t
        scene._after(ref["q"][t], ref["pos"][t], ref["quat"][t], ref["force"][t])
        if scene.state != "rotating":
            break
        targets = scene._decide()
    assert t == len(ref["targets"]) - 1
    scene.press("reset")
    scene.step()


def episode(scene, size: float, row: int = 0) -> dict:
    """One episode by decisions until the cylinder drops or 20 s pass, as linker-sim-isaac's
    check: the wrist's largest angle, the parked cylinders' contacts and lowest height."""
    m, d = scene.model, scene.data
    wrist = m.joint(play.HAND + "lh_wrist_pitch").qposadr[0]
    i = play.SIZES.index(size)
    parked = {g for k, g in enumerate(scene.obj_geom) if k != i}
    scene.press("start", i, row)
    wrist_max, parked_contacts, parked_top = 0.0, 0, -np.inf
    while True:
        scene.step()
        wrist_max = max(wrist_max, abs(float(d.qpos[wrist])))
        parked_contacts += sum(1 for c in d.contact[: d.ncon] if {c.geom1, c.geom2} & parked)
        parked_top = max(parked_top, *(d.qpos[a + 2] for k, a in enumerate(scene.obj) if k != i))
        if scene.state != "rotating" or scene.decisions >= play.SUCCESS_DECISIONS:
            break
    return {"state": scene.state, "decisions": scene.decisions, "mean_omega": scene.rot / scene.decisions,
            "success": scene.verdict is True, "wrist_max": wrist_max, "parked_contacts": parked_contacts,
            "parked_top": parked_top}  # fmt: skip


@pytest.mark.parametrize("size", [0.8, 1.0, 1.3])
def test_every_checked_size_turns_for_the_whole_episode(scene, size):
    r = episode(scene, size)
    assert r["state"] == "rotating" and r["decisions"] == play.SUCCESS_DECISIONS, r
    assert r["mean_omega"] > play.MIN_ROT_SPEED, r
    assert r["success"] == (r["mean_omega"] >= play.MIN_ROT_SPEED), r
    assert r["wrist_max"] < 1e-3, r  # the wrist drive holds the wrist
    assert r["parked_contacts"] == 0 and r["parked_top"] < play.workstation.FLOOR_TOP, r


def test_size_one_succeeds_under_the_training_criterion(scene):
    assert episode(scene, 1.0)["success"]


def test_reset_parks_every_cylinder_and_rests_the_hand(scene):
    scene.press("start", play.SIZES.index(1.3), 5)
    for _ in range(20):
        scene.step()
    scene.press("reset")
    scene.step()
    d = scene.data
    assert scene.state == "empty" and scene.message == "Pick a size and press Start."
    assert max(d.qpos[a + 2] for a in scene.obj) < play.workstation.FLOOR_TOP
    assert np.abs(d.qpos[scene.hand_qadr]).max() < 0.01  # back in its zero pose


def test_a_cylinder_dropped_through_the_floor_waits_parked(scene):
    """Below the floor a dropped cylinder is parked each decision, as the waiting ones are: it
    stays within one decision's free fall (1.2 cm) of its parking place."""
    big = play.SIZES.index(1.3)
    scene.press("start", big, 11)  # stored grasp 11 drops the 1.3x cylinder within 0.3 s
    scene.step()
    while scene.state == "rotating":
        scene.step()
    assert scene.state == "dropped"
    a = scene.obj[big]
    scene.data.qpos[a + 2] = play.workstation.FLOOR_TOP - 0.01  # as if it had fallen off the table
    heights = []
    for _ in range(20):
        scene.step()
        heights.append(scene.data.qpos[a + 2])
    assert scene.state == "dropped"
    assert max(abs(h - scene.model.qpos0[a + 2]) for h in heights) < 0.02, heights


def test_viewer_ticks_are_the_tests_decisions(scene):
    """Three 60 Hz ticks are one decision: the same state as one step, bit for bit."""
    states = []
    for advance in (lambda: scene.step(), lambda: [scene.tick() for _ in range(3)]):
        scene.press("start", play.SIZES.index(1.0), 7)
        advance()  # the start and the first decision
        for _ in range(30):
            advance()
        states.append(np.concatenate((scene.data.qpos, scene.data.qvel, [scene.rot])))
    assert np.array_equal(*states)
    assert scene.ticks == 0


def test_the_floor_is_drawn_and_collides_with_nothing(scene):
    m = scene.model
    floor = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("floor").id]
    assert floor and all(m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 for g in floor)
    assert m.stat.extent < 10  # the viewers' near plane and default view scale with it
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cylinders/cylinder_10") >= 0
