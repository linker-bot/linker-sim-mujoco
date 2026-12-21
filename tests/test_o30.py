"""The station with O30 hands (assembly ``lw_v0_o30``) against its files: the motor, the
station, the presets, the palm point.

Copied from linker-sim-isaac 26c7816:tests/test_o30.py, without its tests of Isaac
Lab's configuration and of the USD conversion; the tests of the station are linker-sim-mujoco's
own (``tools/check_copies.py``).

Skipped where the installed ``linker-lw-v0`` has no ``lw_v0_o30`` (releases before it)."""

import importlib.resources
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from linker_sim_mujoco import assets, physics

A = "lw_v0_o30"
pytestmark = pytest.mark.skipif(
    not (importlib.resources.files("linker_lw_v0") / "assemblies" / A / f"{A}.xml").is_file(),
    reason=f"the installed linker-lw-v0 has no {A}",
)
SIDES = ("left", "right")
JOINTS = (
    "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_mcp", "thumb_ip",
    *(f"{f}_{j}" for f in ("index", "middle", "ring", "pinky") for j in ("mcp_roll", "mcp_pitch", "pip", "dip")),
)
"""The O30's joints in hands/o30/motor.yaml's order."""


@pytest.fixture(scope="module")
def ws():
    from linker_sim_mujoco import workstation

    return workstation


@pytest.fixture(scope="module")
def mj():
    import mujoco

    return mujoco, mujoco.MjModel.from_xml_path(str(assets.path(f"{A}.xml", A)))


def motor_yaml() -> dict:
    import yaml

    return yaml.safe_load((importlib.resources.files("linker_lw_v0") / "hands" / "o30" / "motor.yaml").read_text())


# ---------------------------------------------------------------- motor


@pytest.mark.parametrize("side", SIDES)
def test_motor_has_20_shafts_in_motor_yaml_order(side):
    data, motor = motor_yaml(), assets.motor(side, A)
    s = side[0]
    assert motor["shafts"] == tuple(f"hand_{n.replace('{S}', s)}" for n in data["shafts"])
    assert motor["shafts"] == tuple(f"hand_{s}h_{j}" for j in JOINTS)
    assert motor["motor_stiffness"] == 600.0
    for key in ("speed_limit", "advancing_cap", "output_damping", "viscosity"):
        assert motor[key] == tuple(float(v) for v in data[key]) and len(motor[key]) == 20


@pytest.mark.parametrize("side", SIDES)
def test_passive_damping_is_the_joints_own(side, mj):
    """No couplings, and each drive's kv is the motor's output damping: a shaft sees its
    joint's damping (= the motor's viscosity, as motor.yaml says)."""
    mujoco, model = mj
    motor = assets.motor(side, A)
    assert model.neq == 0
    for i, shaft in enumerate(motor["shafts"]):
        joint = model.joint(f"{side}/{shaft}").id
        (u,) = [u for u in range(model.nu) if model.actuator_trnid[u, 0] == joint]
        assert -model.actuator_biasprm[u][2] == pytest.approx(motor["output_damping"][i], abs=1e-12)
        assert motor["passive_damping"][i] == pytest.approx(model.dof_damping[model.jnt_dofadr[joint]], abs=1e-12)
        assert motor["passive_damping"][i] == pytest.approx(motor["viscosity"][i], abs=1e-12)


def test_urdf_speeds_are_the_motor_speed_limits():
    """The URDF's velocity limits are the motor's speed limits, shaft by shaft (the MJCF has no
    velocity limit: the motor model is it)."""
    urdf = ET.parse(assets.path(f"{A}.urdf", A)).getroot()
    velocity = {j.get("name"): float(j.find("limit").get("velocity")) for j in urdf.iter("joint") if j.find("limit") is not None}
    for side in SIDES:
        motor = assets.motor(side, A)
        names = [f"{side}/{shaft}" if f"{side}/{shaft}" in velocity else shaft for shaft in motor["shafts"]]
        missing = [n for n in names if n not in velocity]
        assert not missing, f"the URDF has no velocity limit for {missing} (its joints: {sorted(velocity)[:5]}...)"
        assert tuple(velocity[n] for n in names) == pytest.approx(motor["speed_limit"], abs=1e-6)


def test_v1_motor_moves_each_shaft_at_most_at_its_own_speed_limit():
    """geared-shaft-v1 on the O30's constants (K = 20, a speed limit per shaft): unloaded, every
    shaft reaches its target, each no faster than its own speed limit and close to it (the
    viscosity leaves 25 % of the torque budget in reserve)."""
    from linker_sim_mujoco.hand import HandMotor

    motor = assets.motor("left", A)
    limits = assets.joint_limits("left", A)
    lower = torch.tensor([limits[s][0] for s in motor["shafts"]])
    upper = torch.tensor([limits[s][1] for s in motor["shafts"]])
    dt = 1 / 60
    m = HandMotor(lower[None].clone(), torch.full((20,), 500.0), lower, upper, motor, 8, dt)
    target, speed = upper[None], torch.tensor(motor["speed_limit"], dtype=torch.float64)
    fastest = torch.zeros(20, dtype=torch.float64)
    previous = m.shaft.clone()
    for _ in range(300):
        shaft = m.decide(m.shaft.float(), target)  # unloaded: the joint follows the shaft
        step = (shaft - previous)[0] / dt
        assert (step <= speed + 1e-9).all()
        fastest = torch.maximum(fastest, step)
        previous = shaft.clone()
    torch.testing.assert_close(previous, target.double(), rtol=0, atol=1e-6)
    assert (fastest > 0.99 * speed).all()  # and that fast: the speed limit, not the torque, binds


def test_v2_motor_moves_each_shaft_at_its_own_speed_limit():
    """geared-shaft-v2, what the O30 runs, through HandMotorV2 and the fused guard: unloaded (the
    joint moves with the shaft), every shaft reaches its target exactly, at most at its own speed
    limit per physics step, and spins up to it (the viscosity leaves budget in reserve)."""
    from linker_sim_mujoco.hand import HandMotorV2

    motor = assets.motor("left", A)
    if motor["model"] != "geared-shaft-v2":
        pytest.skip(f"the installed O30 motor is {motor['model']}")
    limits = assets.joint_limits("left", A)
    lower = torch.tensor([limits[s][0] for s in motor["shafts"]])
    upper = torch.tensor([limits[s][1] for s in motor["shafts"]])
    dt, kp = 1 / 480, torch.full((1, 20), 500.0)
    m = HandMotorV2(lower[None].clone(), kp[0], lower, upper, motor, dt)
    m.decide(upper[None])
    speed = torch.tensor(motor["speed_limit"], dtype=torch.float64)
    q, qd, out = torch.zeros(1, 20), torch.zeros(1, 20), torch.zeros(1, 20)
    cap, joints = torch.full((1, 20), 1e3), torch.arange(20, dtype=torch.int32)
    fastest = torch.zeros(20, dtype=torch.float64)
    for _ in range(480 * 4):
        q.copy_(m.shaft.float())
        qd.copy_(m.speed.float())
        m.step(q, qd, kp, torch.ones(1, 20), cap, joints, out)
        assert (m.speed[0] <= speed + 1e-9).all()
        fastest = torch.maximum(fastest, m.speed[0])
    torch.testing.assert_close(m.shaft, upper[None].double(), rtol=0, atol=1e-6)
    assert (fastest > 0.99 * speed).all()


def test_motor_constants_are_motor_yamls():
    data = motor_yaml()
    motor = assets.motor("left", A)
    assert motor["model"] == data["model"]
    if motor["model"] == "geared-shaft-v2":
        assert motor["shaft_inertia"] == tuple(float(v) for v in data["shaft_inertia"]) and len(motor["shaft_inertia"]) == 20


# ---------------------------------------------------------------- station


def test_physics_settings_are_lw_v0s():
    assert physics.settings(A) == physics.settings()


def test_palm_point_lies_in_front_of_the_palm(ws, mj):
    mujoco, model = mj
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_kinematics(model, data)
    offset = ws.PALM_OFFSETS[A]
    for side in SIDES:
        palm = model.body(f"{side}/{ws.PALM_BODY[side]}").id
        rotation = data.xmat[palm].reshape(3, 3)
        points = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == palm and model.geom_contype[g]:
                mesh = model.geom_dataid[g]
                v = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
                world = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                points.append((world - data.xpos[palm]) @ rotation)
        local = np.concatenate(points)
        assert local[:, 0].max() == pytest.approx(offset[0] - 0.035, abs=1e-3)  # 3.5 cm in front of the palm
        knuckles = [
            rotation.T @ (data.xpos[model.joint(f"{side}/hand_{side[0]}h_{f}_mcp_pitch").bodyid[0]] - data.xpos[palm])
            for f in ("index", "middle", "ring", "pinky")
        ]
        assert offset[2] == pytest.approx(np.mean([k[2] for k in knuckles]) / 2, abs=3e-3)  # halfway to the knuckles


# ---------------------------------------------------------------- presets


def hand_contacts(mujoco, model, data, side, q) -> list[tuple[str, str, float]]:
    """The hand's own contacts (both bodies of the hand) with its joints at ``q``."""
    for shaft, angle in zip(assets.motor(side, A)["shafts"], q):
        data.qpos[model.jnt_qposadr[model.joint(f"{side}/{shaft}").id]] = angle
    mujoco.mj_forward(model, data)
    prefix = f"{side}/hand_"
    found = []
    for c in data.contact[: data.ncon]:
        b1, b2 = (model.body(model.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
        if b1.startswith(prefix) and b2.startswith(prefix):
            found.append((b1, b2, float(c.dist)))
    return found


def test_presets_are_in_shaft_order_and_open_is_home():
    from linker_sim_mujoco import hand

    presets = hand.presets(A)
    assert set(presets) == {"open", "close"} and all(len(p) == 20 for p in presets.values())
    for side in SIDES:
        home, limits = assets.home(side, A), assets.joint_limits(side, A)
        shafts = assets.motor(side, A)["shafts"]
        assert presets["open"] == tuple(home[s] for s in shafts)
        for s, angle in zip(shafts, presets["open"]):
            assert limits[s][0] <= angle <= limits[s][1]
        for s, angle in zip(shafts, presets["close"]):
            assert limits[s][0] <= angle <= limits[s][1]
            if s.endswith("_mcp_roll"):
                assert angle == 0.0  # the side rolls touch the neighbours beyond 2-3 degrees
    assert dict(zip(JOINTS, presets["close"])) == hand.O30_CLOSE
    assert hand.presets() is hand.PRESETS
    with pytest.raises(ValueError):
        hand.presets("other")


@pytest.mark.parametrize("side", SIDES)
def test_close_touches_nothing_also_on_the_way(side, mj):
    """In "close" no two parts of the hand touch, nor at any point of the way from "open" and
    back with every shaft at its speed limit."""
    from linker_sim_mujoco import hand

    mujoco, model = mj
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    presets = hand.presets(A)
    start, end = np.array(presets["open"]), np.array(presets["close"])
    speed = np.array(assets.motor(side, A)["speed_limit"])
    for a, b in ((start, end), (end, start)):
        for t in np.arange(0, 1.0, 1 / 120):
            q = a + np.clip(b - a, -speed * t, speed * t)
            assert not [c for c in hand_contacts(mujoco, model, data, side, q) if c[2] < 0], f"{t:.3f} s"
    assert hand_contacts(mujoco, model, data, side, end) == []


def test_a_side_roll_beyond_a_few_degrees_touches_the_neighbour(mj):
    """Why "close" keeps the side rolls at 0: 3.5 degrees of the ring or pinky roll is a contact."""
    from linker_sim_mujoco import hand

    mujoco, model = mj
    data = mujoco.MjData(model)
    open_ = np.array(hand.presets(A)["open"])
    for joint, sign in (("ring_mcp_roll", 1), ("pinky_mcp_roll", -1)):
        q = open_.copy()
        q[JOINTS.index(joint)] = sign * np.radians(3.5)
        assert [c for c in hand_contacts(mujoco, model, data, "left", q) if c[2] < 0]


# ---------------------------------------------------------------- linker-sim-mujoco's station


def test_the_station_is_built_from_the_o30_files(ws):
    """``Station(assembly="lw_v0_o30")``: the O30 units, a hand action of 20 shafts in
    motor.yaml's order per hand with the motor the file names, the 27 driven joints of each unit
    observed, and the home pose holding, touching nothing. Each O30 hand has 9 more driven joints
    than the O6 and 20 passive joints, its rubber pads' springs."""
    from linker_sim_mujoco import hand

    station = ws.Station(assembly=A)
    assert station.assembly == A and station.model.nq == ws.Station().model.nq + 2 * (20 - 11 + 20)
    for side in SIDES:
        action = station.actions[f"hand_{side}"]
        assert action.action_dim == 20 and tuple(action.cfg.joint_names) == assets.motor(side, A)["shafts"]
        assert isinstance(action._motor, hand.HandMotorV2 if assets.motor(side, A)["model"] == "geared-shaft-v2" else hand.HandMotor)
    assert station.observe().shape == (2 * 2 * 27,)
    home = station.data.qpos.copy()
    for _ in range(60):
        station.step()
    assert np.abs(station.data.qpos - home).max() < 1e-4
    robot = [g for g in range(station.model.ngeom) if station.model.body(station.model.geom_bodyid[g]).name.startswith(("left/", "right/"))]
    assert not [c for c in station.data.contact[: station.data.ncon] if c.geom1 in robot or c.geom2 in robot]


def test_the_o30_closes_to_close_and_opens_again(ws):
    """Both hands through HandAction to "close" and back to "open": every hand joint within
    0.01 rad of its target within 1 s, no contact on the way (the preset touches nothing)."""
    from linker_sim_mujoco import hand

    station = ws.Station(floor=False, assembly=A)
    presets = hand.presets(A)
    for name in ("close", "open"):
        reached = None
        for k in range(120):
            station.step(hand_left=presets[name], hand_right=presets[name])
            assert station.data.ncon == 0, name
            error = max(
                np.abs(station.data.qpos[station.actions[f"hand_{s}"]._qpos] - presets[name]).max() for s in SIDES
            )
            if reached is None and error < 0.01:
                reached = (k + 1) / 60
        assert reached is not None and reached < 1.0, (name, reached)
        assert error < 1e-3, (name, error)


def test_the_station_refuses_another_assembly_and_the_o6s_hand_on_the_o30(ws):
    with pytest.raises(ValueError):
        ws.Station(assembly="lw_v9")
    with pytest.raises(ValueError):
        ws.Station(assembly=A, hand_left=ws.hand_action_cfg("left"))
