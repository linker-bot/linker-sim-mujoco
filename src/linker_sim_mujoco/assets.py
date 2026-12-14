"""LW-v0's robot files, and those of LW-v0 with O30 hands.

Copied from linker-sim-isaac 3058cd2 (``feat/o30-hand``):src/linker_sim_isaac/assets.py; change it there first
(``tools/check_copies.py`` compares them). Copied: the package and its files (``NAME``,
``ASSEMBLIES``, ``PARTS``, ``root``, ``path``, ``part_file``, ``sha256``), the facts read from the
scene (``scene``, ``part_pose``, ``home``, ``joint_limits``, ``camera``) and the controller data
(``MOTOR_MODELS``, ``motor``, ``controller``). Not copied: linker-sim-mujoco's conversion of the
parts to USD for Isaac Lab; linker-sim-mujoco loads the MJCF.

The files are linker-sim-assets' ``assemblies/lw_v0/`` and the parts it is built from (MJCF
and URDF with their meshes), installed as the data package ``linker-lw-v0`` from the release
tag named in ``pyproject.toml`` (``uv.lock`` locks its commit). The scene ``lw_v0.xml`` attaches four parts (``left``, ``right``,
``top_camera``, ``support``) at their poses and holds the solver options and the ``home``
keyframe; the parts' files hold the cameras' intrinsics. This module reads them from there.

The station can also be built from another assembly of the same layout (:data:`ASSEMBLIES`):
``lw_v0_o30``, LW-v0 with LinkerHand O30 hands (``assemblies/lw_v0_o30/``: the same arms,
cameras, support, poses and solver options, units named the same way). Every function below
takes ``assembly`` (default ``"lw_v0"``); LW-v0 is read exactly as before.

The package also holds what the robot files cannot describe, the constants of the real
controllers: the hand motor (``hands/<hand>/motor.yaml``, :func:`motor`; the O6's for LW-v0,
the O30's for ``lw_v0_o30``) and the AR5_08 arm's motion limits (``arms/ar5_08/controller.yaml``,
:func:`controller`). linker-sim-assets' documentation, "Hand motor" and "Robot controllers",
defines the models; ``linker_sim_mujoco.hand`` and ``linker_sim_mujoco.arm`` implement them.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import math
import os
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

# The public API (docs/api.md); every other name may change in any release.
__all__ = ["NAME", "ASSEMBLIES", "root", "path"]

NAME = "lw_v0"
"""The default assembly: LW-v0."""
ASSEMBLIES = {"lw_v0": "o6", "lw_v0_o30": "o30"}
"""The assemblies the station can be built from, and the hand (``hands/<hand>/``) on their arms.
Each places the same four parts (:data:`PARTS`) in a scene ``<assembly>.xml``."""
PARTS = ("left", "right", "top_camera", "support")


def _check(assembly: str) -> str:
    if assembly not in ASSEMBLIES:
        raise ValueError(f"unknown assembly {assembly!r}; one of {tuple(ASSEMBLIES)}")
    return assembly


def root(assembly: str = NAME) -> Path:
    """The installed ``assemblies/<assembly>/`` folder (``assemblies/lw_v0/`` by default)."""
    return Path(str(importlib.resources.files("linker_lw_v0") / "assemblies" / _check(assembly)))


def path(name: str, assembly: str = NAME) -> Path:
    """Path of one of the assembly's files, e.g. ``path("lw_v0.xml")`` or ``path("left.xml")``."""
    file = root(assembly) / name
    if not file.is_file():
        label = "LW-v0" if assembly == NAME else assembly
        raise FileNotFoundError(f"{label} has no file {name!r} (looked in {root(assembly)})")
    return file


@cache
def part_file(part: str, assembly: str = NAME) -> Path:
    """The MJCF of one of :data:`PARTS`, as the scene ``<assembly>.xml`` loads it (``<model
    file=...>``): the arm units and the top camera are next to the scene, the support is a part
    of its own."""
    for model in scene(assembly).find("asset").iter("model"):
        if model.get("name") == part:
            return (root(assembly) / model.get("file")).resolve()
    raise ValueError(f"{assembly}.xml loads no part {part!r}; one of {PARTS}")


# linker-sim-mujoco converts nothing: only the gallery uses this, for its parent, the project cache
# used by gallery entries (``linker_sim_mujoco.gallery.cache_dir``).
def cache_dir() -> Path:
    """Where the USD files are converted to."""
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "linker-sim-mujoco" / "usd"


def sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------------ facts in lw_v0.xml


@cache
def scene(assembly: str = NAME) -> ET.Element:
    """The assembly's scene file ``<assembly>.xml``, parsed."""
    return ET.parse(path(f"{assembly}.xml", assembly)).getroot()


@cache
def part_pose(part: str, assembly: str = NAME) -> dict:
    """The part's pose in the station frame: ``pos`` (x, y, z) [m] and ``rot`` (x, y, z, w)."""
    for frame in scene(assembly).find("worldbody").iter("frame"):
        attach = frame.find("attach")
        if attach is not None and attach.get("model") == part:
            pos = tuple(float(v) for v in frame.get("pos", "0 0 0").split())
            w, x, y, z = (float(v) for v in frame.get("quat", "1 0 0 0").split())
            return {"pos": pos, "rot": (x, y, z, w)}
    raise ValueError(f"{assembly}.xml attaches no part {part!r}")


@cache
def _model(assembly: str = NAME):
    import mujoco

    return mujoco.MjModel.from_xml_path(str(path(f"{assembly}.xml", assembly)))


@cache
def home(side: str, assembly: str = NAME) -> dict[str, float]:
    """The ``home`` keyframe of one arm unit: joint name (without the part prefix) -> angle."""
    model = _model(assembly)
    qpos = model.key("home").qpos
    prefix = f"{side}/"
    return {
        model.joint(j).name.removeprefix(prefix): float(qpos[model.jnt_qposadr[j]])
        for j in range(model.njnt)
        if model.joint(j).name.startswith(prefix)
    }


@cache
def joint_limits(side: str, assembly: str = NAME) -> dict[str, tuple[float, float]]:
    """The position limits of one arm unit's joints: joint name (without the part prefix) ->
    (lower, upper) [rad]."""
    model = _model(assembly)
    prefix = f"{side}/"
    return {
        model.joint(j).name.removeprefix(prefix): tuple(float(v) for v in model.jnt_range[j])
        for j in range(model.njnt)
        if model.joint(j).name.startswith(prefix)
    }


@cache
def camera(part: str, body: str, assembly: str = NAME) -> dict:
    """The ``<camera>`` on a body of a part: ``resolution`` (width, height) [px] and the
    pinhole ``fx, fy, cx, cy`` [px] (OpenCV convention)."""
    for element in ET.parse(part_file(part, assembly)).getroot().iter("body"):
        if element.get("name") == body and element.find("camera") is not None:
            cam = element.find("camera")
            width, height = (int(v) for v in cam.get("resolution").split())
            fx, fy = (float(v) for v in cam.get("focalpixel").split())
            if any(float(v) for v in cam.get("principalpixel", "0 0").split()):
                raise ValueError(f"{part}/{body}: principal point off the image centre")
            return {"resolution": (width, height), "fx": fx, "fy": fy, "cx": width / 2, "cy": height / 2}
    raise ValueError(f"{part_file(part, assembly).name} has no camera on body {body!r}")


# ------------------------------------------------------------------ controller data

MOTOR_MODELS = ("geared-shaft-v1", "geared-shaft-v2")
"""The hand motor models ``linker_sim_mujoco.hand`` implements (``motor.yaml``'s ``model``)."""


@cache
def _data(name: str) -> dict:
    """One of the package's YAML files (schema version 1), e.g. ``hands/o6/motor.yaml``."""
    import yaml

    file = Path(str(importlib.resources.files("linker_lw_v0") / name))
    data = yaml.safe_load(file.read_text())
    if data.get("schema_version") != 1:
        raise ValueError(f"{name}: schema_version {data.get('schema_version')!r}, linker-sim-mujoco reads 1")
    return data


def _unit_joints(side: str, part: str, names: list[str], side_letter: str, assembly: str = NAME) -> tuple[str, ...]:
    """The joint names of a file ("{S}" templates) as they are in the arm unit ``side``,
    each checked to be one of the unit's joints."""
    joints = tuple(f"{part}_{name.replace('{S}', side_letter)}" for name in names)
    model = _model(assembly)
    unit = {model.joint(j).name.removeprefix(f"{side}/") for j in range(model.njnt)}
    if missing := [j for j in joints if j not in unit]:
        label = "LW-v0" if assembly == NAME else assembly
        raise ValueError(f"{label}'s {side} unit has no joints {missing}")
    return joints


@cache
def motor(side: str, assembly: str = NAME) -> dict:
    """The motor of one hand, from ``hands/<hand>/motor.yaml`` (:data:`ASSEMBLIES`; the O6's
    for LW-v0).

    ``shafts``: the driven joints' names in the arm unit ``side`` (the O6's six, the O30's 20),
    the order of every list; ``motor_stiffness`` [N·m/rad]; ``speed_limit`` [rad/s], one value
    for every shaft (a float, as the O6's file gives it) or one per shaft (a tuple); per shaft
    ``advancing_cap`` [N·m], ``output_damping`` and ``viscosity`` [N·m·s/rad]; and
    ``passive_damping`` [N·m·s/rad], the passive damping the shaft sees, derived from the
    assembly's files (it is not stored): the joint's damping, plus the part of the drive's
    ``kv`` that is not the motor's ``output_damping``, plus each coupled joint's damping times
    its coupling ratio squared. ``model``: ``motor.yaml``'s model (:data:`MOTOR_MODELS`),
    which ``linker_sim_mujoco.hand`` runs. A ``geared-shaft-v2`` motor also has
    ``shaft_inertia`` [kg·m²] (a float or a tuple; 0, also when the file has none: no spin-up
    limit).

    The constants are checked against the model's domains (linker-sim-assets, "Hand motor"):
    every drive's ``Kp > 0`` and force limit (``actuatorfrcrange``, limited) beyond the torque
    guard's 1 N·m margin both ways; the motor's constants, ``viscosity + passive_damping`` and
    ``shaft_inertia`` finite and not negative. ``shaft_inertia`` absent or ``null``: 0.
    """
    import mujoco

    name = f"hands/{ASSEMBLIES[_check(assembly)]}/motor.yaml"
    data = _data(name)
    if data["model"] not in MOTOR_MODELS:
        raise ValueError(f"{name}: model {data['model']!r}, linker-sim-mujoco implements {MOTOR_MODELS}")
    v2 = data["model"] == "geared-shaft-v2"
    shafts = _unit_joints(side, "hand", data["shafts"], side[0], assembly)
    keys = ["speed_limit", "advancing_cap", "output_damping", "viscosity"] + (["shaft_inertia"] if v2 else [])
    data = {**data, "shaft_inertia": 0.0 if data.get("shaft_inertia") is None else data["shaft_inertia"]}
    per_shaft = [key for key in keys if isinstance(data[key], list)]
    for key in per_shaft:
        if len(data[key]) != len(shafts):
            raise ValueError(f"{name}: {len(data[key])} values of {key} for {len(shafts)} shafts")
    model = _model(assembly)
    passive, bad = [], []
    for i, shaft in enumerate(shafts):
        joint = model.joint(f"{side}/{shaft}").id
        (drive,) = [u for u in range(model.nu) if model.actuator_trnid[u, 0] == joint]
        kp, (low, high) = model.actuator_gainprm[drive][0], model.jnt_actfrcrange[joint]
        if not (kp > 0 and model.jnt_actfrclimited[joint] and high > 1 and low < -1):
            bad.append(f"{shaft}: Kp {kp}, force limit {[low, high]} (limited: {bool(model.jnt_actfrclimited[joint])})")
        damping = model.dof_damping[model.jnt_dofadr[joint]] - model.actuator_biasprm[drive][2]
        output_damping = data["output_damping"]
        damping -= output_damping[i] if isinstance(output_damping, list) else output_damping
        for e in range(model.neq):
            if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[e] == joint:
                coefficients = model.eq_data[e][:5]
                if coefficients[0] or any(coefficients[2:]):
                    raise ValueError(f"{shaft}: coupling not linear ({coefficients})")
                damping += model.dof_damping[model.jnt_dofadr[model.eq_obj1id[e]]] * coefficients[1] ** 2
        passive.append(float(damping))
    constants = {"motor_stiffness": float(data["motor_stiffness"])}
    for key in keys:
        constants[key] = tuple(float(v) for v in data[key]) if key in per_shaft else float(data[key])
    for key, value in constants.items():
        if not all(math.isfinite(v) and v >= 0 for v in (value if isinstance(value, tuple) else (value,))):
            bad.append(f"{key} negative or not finite")
    viscosity = constants["viscosity"]
    for i, p in enumerate(passive):
        losses = (viscosity[i] if isinstance(viscosity, tuple) else viscosity) + p
        if not (math.isfinite(losses) and losses >= 0):
            bad.append(f"{shafts[i]}: viscosity + passive damping negative or not finite")
    if bad:
        raise ValueError(f"{name}: constants outside the model's domain: {bad}")
    return {"model": data["model"], "shafts": shafts, **constants, "passive_damping": tuple(passive)}


@cache
def controller(side: str, assembly: str = NAME) -> dict:
    """The AR5_08 arm controller's limits, from ``arms/ar5_08/controller.yaml`` (the xCore
    SDK's motion profile; the same for both arms).

    ``joints``: J1..J7's names in the arm unit ``side``, the order of every list;
    ``max_velocity`` [rad/s], ``max_acceleration`` [rad/s²] and ``max_jerk`` [rad/s³] per
    joint; ``wrist_region``: the convex octagon (J6, J7) must stay in, vertices in order [rad].
    """
    data = _data("arms/ar5_08/controller.yaml")
    joints = _unit_joints(side, "arm", data["joints"], side[0].upper(), assembly)
    region = data["wrist_region"]
    if _unit_joints(side, "arm", region["joints"], side[0].upper(), assembly) != joints[5:7]:
        raise ValueError("controller.yaml: the wrist region is not on J6 and J7")
    limits = {k: tuple(float(v) for v in data[k]) for k in ("max_velocity", "max_acceleration", "max_jerk")}
    vertices = tuple((math.radians(j6), math.radians(j7)) for j6, j7 in region["vertices_deg"])
    return {"joints": joints, **limits, "wrist_region": vertices}
