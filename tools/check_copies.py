"""Compare shared LW-v0 and gallery definitions and reference data with linker-sim-isaac (the pinned commit).

Run `python tools/check_copies.py PATH_TO_ISAAC_CHECKOUT`. Git reads the pinned
commit independent of the checkout's working tree. Compare executable syntax,
config defaults and binary fixtures. Source comments retain their historical provenance.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

COMMIT = "e78a8f03173c1f3055fb93b43cc28a3f0299f717"  # linker-sim-isaac: linker-lw-v0 3.0.0 (stool-assembly on 2.0.0's solver options), MuJoCo 4.2

ROOT = Path(__file__).resolve().parents[1]

COPIES = {
    "src/linker_sim_mujoco/arm.py": (
        "src/linker_sim_isaac/arm.py",
        "_CONTROLLER VELOCITY ACCELERATION JERK WRIST_OCTAGON TORQUE_GUARD_MARGIN F64 _vec7 _BISECTIONS "
        "_PROFILE_INTERVALS _PROFILE_INTERVAL_FRACTION _Profile _advance _velocity_change _profile _state_at "
        "_duration _travel _travel_root _fastest _within _fastest_kernel _sample_kernel plan feed_forward "
        "_guard_kernel torque_guard hermite _project_kernel project _rate_limit_kernel rate_limit _check",
    ),
    "src/linker_sim_mujoco/hand.py": (
        "src/linker_sim_isaac/hand.py",
        "F64 SHAFTS PRESETS O30_CLOSE presets THUMB_OPPOSE_YAW thumb_oppose HandMotor _motor_v2_kernel HandMotorV2",
    ),
    "src/linker_sim_mujoco/assets.py": (
        "src/linker_sim_isaac/assets.py",
        "NAME ASSEMBLIES PARTS _check root path part_file sha256 scene part_pose _model home joint_limits camera "
        "MOTOR_MODELS _data _unit_joints motor controller",
    ),
    "src/linker_sim_mujoco/physics.py": (
        "src/linker_sim_isaac/physics.py", "settings _settings PHYSICS_HZ DECISION_HZ DECIMATION SOLVER CAPACITY",
    ),
    "src/linker_sim_mujoco/workstation.py": (
        "src/linker_sim_isaac/workstation.py",
        "SIDES ARM_JOINTS HAND_JOINTS TCP_BODY PALM_BODY PALM_OFFSET PALM_OFFSETS _palm_offset hand_joints "
        "arm_action_cfg hand_action_cfg",
    ),
    "src/linker_sim_mujoco/objects.py": (
        "src/linker_sim_isaac/objects.py",
        "Part MATERIAL load_mesh _check_mass mass_properties table on_table _rotation",
    ),
    "src/linker_sim_mujoco/playground.py": (
        "src/linker_sim_isaac/playground.py",
        "JOG_SPEED LEAD BOX CAMERA KEYS ACTIONS camera_axes jog",
    ),
    "src/linker_sim_mujoco/gallery.py": (
        "src/linker_sim_isaac/gallery.py",
        "FIELDS OPTIONAL entries manifest options cache_dir artifact_path",
    ),
    "policy-gallery/ycb-grasp/play.py": (
        "policy-gallery/ycb-grasp/play.py",
        "STATE_DIM POINTS ACTION_SCALE DROP_CLEARANCE SETTLE_TICKS QUIET_TICKS WINDOW RETRIES "
        "LIFT_HEIGHT RISE IK_ITERATIONS PLAN_POSITION_TOLERANCE PLAN_ROTATION_TOLERANCE PLAN_MAX_STEP "
        "CONTACT_TOLERANCE JOINT_LIMIT_TOLERANCE CAMERA HANDS load_objects label load_policy state_dim PointNet "
        "Actor LeftArm "
        "_rotation _rotation_error _smoothstep parking merged GraspScene.press GraspScene._drop "
        "GraspScene._grasp GraspScene._settle_check GraspScene._grasp_targets GraspScene.plan "
        "GraspScene.hand_plan GraspScene.plan_lift",
    ),
    # The engine hooks (RotationScene's reads, writes, physics and parking), PART (Isaac's unit
    # prefix) and PARKING (20 m down there; here 2 m, see play.py) are each product's own.
    "policy-gallery/l30-cylinder-rotation/play.py": (
        "policy-gallery/l30-cylinder-rotation/play.py",
        "NAME PHYSICS_HZ DECIMATION ACTION_SCALE TARGET_LIMIT_SCALE OBS_CLIP TACTILE_CLIP TACTILE_SMOOTH "
        "HEIGHT_WINDOW MAX_TILT MIN_ROT_SPEED SUCCESS_DECISIONS SIZES ASSEMBLY HAND COUPLED_FINGERS "
        "STRIPES STRIPE_COLOURS ARC_SEGMENTS CAMERA extract_assembly Actor load_policy load_grasps "
        "quat_mul quat_conj quat_matrix rotvec z_axis Placement _numbers _rgba wedge cylinder_name _write "
        "cylinder_files write_cylinder parking RotationScene._init_episode RotationScene.press "
        "RotationScene._start RotationScene._reset RotationScene._frame RotationScene._decide "
        "RotationScene._after RotationScene.status RotationScene._begin RotationScene._end "
        "RotationScene.step",
    ),
    "tests/test_l30_gallery.py": ("tests/test_l30_gallery.py", "*"),
    "policy-gallery/stool-assembly/controller.py": ("policy-gallery/stool-assembly/controller.py", "*"),
    # The engine hooks (LiveSim, StoolScene._open and _render), the scene's construction, the
    # panel and run are each product's own; StoolScene._select names the product the replay was
    # recorded on (linker-sim-isaac), which the comparison's renaming would turn into this one.
    "policy-gallery/stool-assembly/play.py": (
        "policy-gallery/stool-assembly/play.py",
        "ARCHIVE CAMERA RENDER_EVERY STOOL_SOLVER REPLAY_SPEEDS REPLAY_SPEED FRAME_TIME MODES _controller controller "
        "load_archive load_parts load_replay count_due Interrupted StoolScene.__init__ StoolScene.press "
        "StoolScene.replay_speed StoolScene.step StoolScene.serve StoolScene._interrupting "
        "StoolScene.ticked StoolScene._handle StoolScene._run StoolScene._replay_frame StoolScene._show "
        "StoolScene.replay_button StoolScene.status_lines",
    ),
    "tests/test_stool_gallery.py": ("tests/test_stool_gallery.py", "*"),
    "tests/test_drive_reference.py": ("tests/test_drive_reference.py", "*"),
    "tests/test_arm.py": ("tests/test_arm.py", (
        "ruckig_duration one_plan arrival assert_within_limits random_cases "
        "test_generator_arrives_when_ruckig_does_within_the_limits "
        "test_each_joint_alone_is_as_fast_as_ruckig "
        "test_moving_joint_near_braking_distance_uses_the_shorter_branch "
        "test_replanning_a_synchronized_cruise_does_not_restart_braking "
        "test_no_overshoot_from_rest_and_straight_line_in_joint_space "
        "test_replanning_every_decision_follows_the_same_trajectory "
        "test_retargeting_while_moving_stays_within_the_limits wrist "
        "test_wrist_octagon_projection test_project_clamps_to_the_joint_ranges "
        "test_servo_feed_forward_and_torque_guard "
        "test_rate_limit_holds_velocity_and_acceleration_and_counts_jerk "
        "test_sample_feed_forward_speed_is_limited_even_when_positions_do_not_move "
        "test_stream_reaches_a_boundary_from_rest_without_leaving_the_feasible_region"
    )),
    "tests/test_hand.py": ("tests/test_hand.py", (
        "motor test_a_pushed_finger_does_not_move_its_shaft_back "
        "test_a_blocked_finger_stalls_and_never_backs_off "
        "test_free_shafts_move_at_most_at_the_speed_limit_and_stop_at_the_target "
        "test_opening_under_load_moves_toward_the_target "
        "test_targets_are_clamped_into_the_joint_range "
        "test_per_step_targets_interpolate_the_shaft_and_end_on_the_feed_forward_target "
        "test_presets"
    )),
    "tests/test_assets.py": (
        "tests/test_assets.py",
        "test_files_come_from_the_package test_the_installed_files_are_the_pinned_release "
        "test_motor_constants_and_derived_passive_damping test_arm_controller_limits "
        "test_the_motor_model_and_its_shaft_inertia motor_file test_a_v1_motor_file_still_loads "
        "test_v2_constants_one_or_one_per_shaft V2 test_motor_constants_outside_the_domain_are_refused "
        "test_scalar_output_damping_and_null_shaft_inertia",
    ),
    # Isaac Lab's HandAction tests (Field .. test_hand_action_lifecycle, and the action's non-finite
    # targets) are linker-sim-isaac's own; linker-sim-mujoco's HandAction is tested in test_actions.py.
    "tests/test_motor_v2.py": ("tests/test_motor_v2.py", (
        "DT STEPS spec reference hand port step_port guard compare assert_agree "
        "test_the_port_matches_the_numpy_reference test_the_kernel_reads_the_driven_columns_of_wider_arrays "
        "test_the_port_matches_the_reference_on_the_edges_of_the_domain o6 decide_and_step "
        "test_a_pushed_finger_does_not_move_its_shaft_back test_a_blocked_finger_stalls_and_never_backs_off "
        "test_free_shafts_move_at_most_at_the_speed_limit_and_reach_the_target "
        "test_opening_under_load_moves_toward_the_target "
        "test_targets_are_clamped_into_the_joint_range_and_non_finite_ones_keep_the_previous "
        "test_the_drive_target_is_the_shaft_plus_the_feed_forward_every_step "
        "test_reset_rows_zero_the_speed_and_take_the_target_onto_the_shaft test_invalid_constants_are_refused "
        "buffers test_the_launch_is_recorded_once_and_again_when_an_array_changes "
        "test_arrays_that_do_not_fit_are_refused_before_a_launch test_constants_outside_the_domain_are_refused"
    )),
    # The station's configuration and USD tests are each product's own.
    "tests/test_o30.py": ("tests/test_o30.py", (
        "A pytestmark SIDES JOINTS mj motor_yaml test_motor_has_20_shafts_in_motor_yaml_order "
        "test_passive_damping_is_the_joints_own test_urdf_speeds_are_the_motor_speed_limits "
        "test_v1_motor_moves_each_shaft_at_most_at_its_own_speed_limit "
        "test_v2_motor_moves_each_shaft_at_its_own_speed_limit test_motor_constants_are_motor_yamls "
        "test_physics_settings_are_lw_v0s test_palm_point_lies_in_front_of_the_palm hand_contacts "
        "test_presets_are_in_shaft_order_and_open_is_home test_close_touches_nothing_also_on_the_way "
        "test_a_side_roll_beyond_a_few_degrees_touches_the_neighbour"
    )),
    "tests/test_lw_v0.py": ("tests/test_lw_v0.py", "*"),
    "tests/test_objects.py": (
        "tests/test_objects.py",
        "box test_box_mass_properties test_two_parts_add_up_like_one_body test_load_mesh test_table_and_placement",
    ),
}
"""linker-sim-mujoco file -> (linker-sim-isaac file, the copied names: top-level, or ``Class.method``;
``*``: every top-level one)."""

CONSTANTS = {
    # HandActionCfg's option default is copied; the class around it is new (the motor
    # constants are linker-sim-assets' hands/o6/motor.yaml, read by assets.motor).
    "src/linker_sim_mujoco/hand.py": ("src/linker_sim_isaac/hand.py", "HandActionCfg", "normalized"),
    "src/linker_sim_mujoco/arm.py": (
        "src/linker_sim_isaac/arm.py",
        "ArmActionCfg",
        "command interpolation stream limits body_name body_offset ik_damping",
    ),
}
"""Fields of a config class whose defaults are copied: file -> (Isaac file, class, fields)."""

DATA = {
    "tests/data/drive_reference.npz": "tests/data/drive_reference.npz",
    "tests/data/drive_reference_v1.npz": "tests/data/drive_reference_v1.npz",
    "tests/data/o6_motor_v1.yaml": "tests/data/o6_motor_v1.yaml",
    "tests/reference/motor_v2.py": "tests/reference/motor_v2.py",
    "tests/data/stool_one_leg_transcript.jsonl.gz": "tests/data/stool_one_leg_transcript.jsonl.gz",
}
"""Copied data files, compared byte for byte."""


# Runtime adapters and the cache layout are outside the shared-code contract. These lists
# include only shared definitions.
def definitions(source: str) -> dict[str, ast.AST]:
    """Top-level functions, classes and assignments of a module, by name, and the methods
    of its classes as ``Class.method``."""
    found = {}
    module = ast.parse(source)
    for item in ast.walk(module):
        if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(item):
            del item.body[0]
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found[node.name] = node
        if isinstance(node, ast.ClassDef):
            found.update(
                {f"{node.name}.{m.name}": m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
            )
        elif isinstance(node, ast.Assign):
            found.update({t.id: node for t in node.targets if isinstance(t, ast.Name)})
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            found[node.target.id] = node
    return found


def lab_file(checkout: Path, path: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(checkout), "show", f"{COMMIT}:{path}"], capture_output=True, check=True
    ).stdout


def compare(checkout: Path) -> list[str]:
    """Every difference found, as one line each."""
    problems = []
    for ours, (theirs, names) in COPIES.items():
        source = (ROOT / ours).read_text()
        mine = definitions(source)
        lab = definitions(lab_file(checkout, theirs).decode().replace("linker_sim_isaac", "linker_sim_mujoco").replace("linker-sim-isaac", "linker-sim-mujoco"))
        wanted = [n for n in lab if "." not in n] if names == "*" else names.split()
        for name in wanted:
            if name not in lab:
                problems.append(f"{ours}: {name} is not in Isaac's {theirs}")
            elif name not in mine:
                problems.append(f"{ours}: {name} is missing")
            elif ast.dump(mine[name]) != ast.dump(lab[name]):
                problems.append(f"{ours}: {name} differs from Isaac's")
    for ours, (theirs, cls, fields) in CONSTANTS.items():
        mine = definitions((ROOT / ours).read_text())[cls]
        lab = definitions(lab_file(checkout, theirs).decode())[cls]
        defaults = lambda node: {  # noqa: E731
            n.target.id: ast.dump(n.value) for n in node.body if isinstance(n, ast.AnnAssign) and n.value
        }
        mine, lab = defaults(mine), defaults(lab)
        for field in fields.split():
            if field not in mine or field not in lab or mine[field] != lab[field]:
                problems.append(f"{ours}: {cls}.{field} differs from Isaac's")
    for ours, theirs in DATA.items():
        if (ROOT / ours).read_bytes() != lab_file(checkout, theirs):
            problems.append(f"{ours}: differs from Isaac's {theirs}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.splitlines()[0], file=sys.stderr)
        return 2
    problems = compare(Path(argv[0]).expanduser())
    for line in problems:
        print(line)
    top_level = lambda t: [n for n in definitions(lab_file(Path(argv[0]).expanduser(), t).decode()) if "." not in n]  # noqa: E731
    copied = sum(len(top_level(t)) if n == "*" else len(n.split()) for t, n in COPIES.values())
    print(f"{len(problems)} differences in {copied} copied definitions and {len(DATA)} data files "
          f"(Isaac {COMMIT})")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
