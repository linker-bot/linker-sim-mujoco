"""LW-v0's files from the package.

Copied from linker-sim-isaac v2.0.0:tests/test_assets.py (the tests that do not convert to USD;
linker-sim-mujoco does not use USD); change them there first.
"""

from pathlib import Path

import pytest

from linker_sim_mujoco import assets


def test_files_come_from_the_package():
    assert assets.root().name == "lw_v0" and assets.path("lw_v0.xml").is_file()
    assert (assets.root() / "lw_v0.urdf").is_file()
    with pytest.raises(FileNotFoundError):
        assets.path("layout.yaml")


def test_the_installed_files_are_the_pinned_release():
    """pyproject.toml installs LW-v0's files from a 3.x release tag of linker-sim-assets, and the
    installed package is that release (a stale environment fails here). Within 3.x LW-v0 stays
    the same robot (linker-sim-assets' promise), so moving to another 3.x release changes only
    pyproject.toml and uv.lock; 4.0.0 would be a product decision."""
    import importlib.metadata
    import re
    import tomllib

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    (pin,) = [d for d in project["dependencies"] if d.startswith("linker-lw-v0 ")]
    tag = re.fullmatch(r"linker-lw-v0 @ git\+https://github\.com/linker-bot/linker-sim-assets@v(3\.\d+\.\d+)", pin)
    assert tag, f"pyproject.toml pins {pin!r}, not a 3.x release tag"
    assert importlib.metadata.version("linker-lw-v0") == tag[1]


# ---------------------------------------------------------------- controller data


@pytest.mark.parametrize("side", ["left", "right"])
def test_motor_constants_and_derived_passive_damping(side):
    """motor.yaml read for one hand; the passive damping derived from the robot files gives
    the values linker-sim-isaac used before they were data (thumb flexion 4 + 0.4 × 1.86²,
    thumb yaw 24 − 20, fingers 4 + 0.4 × 0.89²), exactly."""
    motor = assets.motor(side)
    s = side[0]
    assert motor["shafts"] == tuple(
        f"hand_{s}h_{j}"
        for j in ("thumb_cmc_pitch", "thumb_cmc_yaw", "index_mcp_pitch", "middle_mcp_pitch", "ring_mcp_pitch", "pinky_mcp_pitch")
    )  # linker_sim_mujoco.hand.SHAFTS order
    assert motor["motor_stiffness"] == 600.0 and motor["speed_limit"] == 1.0
    assert motor["advancing_cap"] == (5.0, 3.0, 5.0, 5.0, 5.0, 5.0)
    assert motor["output_damping"] == (40.0, 20.0, 40.0, 40.0, 40.0, 40.0)
    assert motor["viscosity"] == (20.0, 20.0, 4.2, 4.2, 4.2, 4.2)
    assert motor["passive_damping"] == (5.38384, 4.0, 4.31684, 4.31684, 4.31684, 4.31684)


@pytest.mark.parametrize("side", ["left", "right"])
def test_arm_controller_limits(side):
    import math

    limits = assets.controller(side)
    assert limits["joints"] == tuple(f"arm_AR5_5_08{side[0].upper()}_W4C4A6_joint_{i}" for i in range(1, 8))
    assert limits["max_velocity"] == (0.39, 0.32, 0.39, 0.39, 0.49, 0.49, 0.49)
    assert limits["max_acceleration"] == (10.0,) * 7 and limits["max_jerk"] == (40.0,) * 7
    corners = ((-23, 90), (23, 90), (60, 49), (60, -49), (23, -90), (-23, -90), (-60, -49), (-60, 49))
    assert limits["wrist_region"] == tuple((math.radians(a), math.radians(b)) for a, b in corners)


@pytest.mark.parametrize("assembly", ["lw_v0", "lw_v0_o30"])
def test_the_motor_model_and_its_shaft_inertia(assembly):
    """motor.yaml names the model linker_sim_mujoco.hand runs; a geared-shaft-v2 motor has a
    shaft inertia (one value or one per shaft)."""
    if not (assets.root(assembly) / f"{assembly}.xml").is_file():
        pytest.skip(f"the installed linker-lw-v0 has no {assembly}")
    motor = assets.motor("left", assembly)
    assert motor["model"] in assets.MOTOR_MODELS
    if motor["model"] == "geared-shaft-v2":
        inertia = motor["shaft_inertia"]
        assert all(v >= 0 for v in (inertia if isinstance(inertia, tuple) else (inertia,)))
        if assembly == "lw_v0":
            assert inertia == (0.15, 0.09, 0.15, 0.15, 0.15, 0.15)


def motor_file(monkeypatch, **changes):
    """LW-v0's hand motor read from a motor.yaml with ``changes`` (None removes a key)."""
    data = dict(assets._data("hands/o6/motor.yaml"))
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    real = assets._data
    monkeypatch.setattr(assets, "_data", lambda name: data if name == "hands/o6/motor.yaml" else real(name))
    assets.motor.cache_clear()
    try:
        return assets.motor("left")
    finally:
        assets.motor.cache_clear()


def test_a_v1_motor_file_still_loads(monkeypatch):
    """Robot files from before geared-shaft-v2 run on v1: no shaft inertia, one speed limit."""
    motor = motor_file(monkeypatch, model="geared-shaft-v1", shaft_inertia=None)
    assert motor["model"] == "geared-shaft-v1" and "shaft_inertia" not in motor and motor["speed_limit"] == 1.0


def test_v2_constants_one_or_one_per_shaft(monkeypatch):
    motor = motor_file(monkeypatch, model="geared-shaft-v2", speed_limit=[1.0, 0.5, 1.0, 1.0, 1.0, 2.0], shaft_inertia=None)
    assert motor["speed_limit"] == (1.0, 0.5, 1.0, 1.0, 1.0, 2.0) and motor["shaft_inertia"] == 0.0
    assert motor_file(monkeypatch, model="geared-shaft-v2", shaft_inertia=0.1)["shaft_inertia"] == 0.1


V2 = {"model": "geared-shaft-v2"}


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"model": "geared-shaft-v3"}, "implements"),
        ({**V2, "shaft_inertia": [0.1, 0.1]}, "2 values of shaft_inertia for 6 shafts"),
        ({**V2, "shaft_inertia": -0.1}, "shaft_inertia negative or not finite"),
        ({**V2, "shaft_inertia": float("inf")}, "shaft_inertia negative or not finite"),
        ({**V2, "viscosity": [20.0, 20.0, -4.2, 4.2, 4.2, 4.2]}, "viscosity negative"),
        ({**V2, "viscosity": [20.0, 20.0, float("nan"), 4.2, 4.2, 4.2]}, "viscosity negative or not finite"),
        ({**V2, "speed_limit": -1.0}, "speed_limit negative"),
        ({**V2, "speed_limit": float("nan")}, "speed_limit negative or not finite"),
        ({**V2, "advancing_cap": float("inf")}, "advancing_cap negative or not finite"),
        ({**V2, "output_damping": 100.0}, "viscosity \\+ passive damping negative"),
    ],
)
def test_motor_constants_outside_the_domain_are_refused(monkeypatch, changes, match):
    with pytest.raises(ValueError, match=match):
        motor_file(monkeypatch, **changes)


def test_scalar_output_damping_and_null_shaft_inertia(monkeypatch):
    """A constant given once for every shaft, and ``shaft_inertia: null`` (no spin-up limit)."""
    motor = motor_file(monkeypatch, **V2, output_damping=20.0, shaft_inertia=None)
    reference = motor_file(monkeypatch, **V2, output_damping=[20.0] * 6)
    assert motor["output_damping"] == 20.0 and motor["shaft_inertia"] == 0.0
    assert motor["passive_damping"] == reference["passive_damping"]
    data = dict(assets._data("hands/o6/motor.yaml"), **V2, shaft_inertia=None)
    real = assets._data
    monkeypatch.setattr(assets, "_data", lambda name: data if name == "hands/o6/motor.yaml" else real(name))
    assets.motor.cache_clear()
    try:
        assert assets.motor("left")["shaft_inertia"] == 0.0  # null, not absent
    finally:
        assets.motor.cache_clear()
