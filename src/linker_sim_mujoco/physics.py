"""The physics settings LW-v0 is simulated with.

Copied from linker-sim-isaac 3058cd2 (``feat/o30-hand``):src/linker_sim_isaac/physics.py (the values, read from
``lw_v0.xml``, and ``settings``); change them there first. linker-sim-isaac turns them into Isaac Lab's solver
configuration. linker-sim-mujoco needs no configuration: MuJoCo reads the same options from
``lw_v0.xml`` when the station loads it.

The robot's own properties (masses, joint limits, drives, collision shapes and the
contact settings of its surfaces) are in LW-v0's files (``linker_sim_mujoco.assets``); the contact
settings of objects are in ``linker_sim_mujoco.objects``. The time step and the solver settings are
read from the ``<option>`` and ``<size>`` of ``lw_v0.xml``: 480 Hz, implicit-fast, Newton
solver with 30 iterations and 50 line-search iterations, elliptic cone, impratio 10,
multi-CCD. Only the decision rate is linker-sim-mujoco's (and linker-sim-isaac's) own.
"""

from __future__ import annotations

from linker_sim_mujoco import assets

# The public API (docs/api.md); every other name may change in any release.
__all__ = ["PHYSICS_HZ", "DECISION_HZ", "DECIMATION", "SOLVER", "settings"]


def settings(assembly: str = assets.NAME) -> dict:
    """The time step [s], the solver settings and the capacity in an assembly's scene file
    (``<option>`` and ``<size>``). The station is simulated with LW-v0's (the constants below);
    ``linker_sim_mujoco.workstation`` builds another assembly only if its settings are the same."""
    scene = assets.scene(assembly)
    option, size = scene.find("option"), scene.find("size")
    flag = option.find("flag")
    return {
        "timestep": float(option.get("timestep")),
        "solver": {
            "integrator": option.get("integrator"),
            "solver": option.get("solver"),
            "iterations": int(option.get("iterations")),
            "ls_iterations": int(option.get("ls_iterations")),
            "cone": option.get("cone"),
            "impratio": float(option.get("impratio")),
            # MuJoCo runs multi-CCD unless <flag multiccd="disable"/>.
            "multiccd": flag is None or flag.get("multiccd", "enable") == "enable",
        },
        "capacity": {"nconmax": int(size.get("nconmax")), "njmax": int(size.get("njmax"))},
    }


_settings = settings()

PHYSICS_HZ = round(1 / _settings["timestep"])
"""Physics steps per second (480). Collision detection runs every step."""
if 1 / PHYSICS_HZ != _settings["timestep"]:
    raise ValueError("lw_v0.xml's timestep is not 1/N s")

DECISION_HZ = 60
"""Actions per second; each action is held for PHYSICS_HZ // DECISION_HZ physics steps."""

DECIMATION = PHYSICS_HZ // DECISION_HZ
"""Physics steps per action (8)."""

SOLVER = _settings["solver"]
"""MuJoCo-Warp solver settings (names as in MJCF ``<option>``)."""

CAPACITY = _settings["capacity"]
"""Contacts and constraint rows reserved per world. They size MuJoCo-Warp's fixed buffers
in linker-sim-isaac; native MuJoCo grows its buffers as needed, so here they limit nothing."""
