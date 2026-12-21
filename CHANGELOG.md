# Changelog

linker-sim-mujoco follows [semantic versions](https://semver.org/) from 2.0.0. The public API is
what [docs/api.md](docs/api.md) lists. A change that breaks it is a new major version, a
removal first warns for one minor release, and a new version of LW-v0's files is a new minor
version.

## 2.3.0 (2026-12-21)

- **LW-v0's files: `linker-lw-v0` 3.0.0** (linker-sim-assets 3.0.0; was 2.0.0), as linker-sim-isaac
  pins.
  It changes LW-v0's physics twice. 2.3.0, both stations: the discrete integrator and `impratio`
  1000, so a held object no longer slips when the arm accelerates; the O30's drives hold at most
  1.15 times their torque budget plus 1 N·m (was 12 times) and its hands' friction is 1.5 (was 4).
  3.0.0, the O30: rubber fingertip pads, each four passive spring joints and rows of contact
  spheres, and a thin rubber layer's contact law on the rest of the hand. Each O30 hand has 20
  driven and 20 pad joints (the station with O30 hands 94 joints, was 54); the hand action selects
  the driven ones by name (`motor.yaml` `shafts`), as before.
- **linker-sim-isaac's drive recording is recorded again** on LW-v0 3.0.0
  (`tests/data/drive_reference.npz`, same script). The hands' press no longer reaches their torque
  guard: `geared-shaft-v2`'s motor stalls at 35 % of it. Replayed here, the hands follow it to
  9e-6 rad before the press (was 1.6e-4 rad) and 2.2e-3 rad while pressing (was 0.026 rad).
- **Gallery entry `stool-assembly` keeps linker-lw-v0 2.0.0's solver options on its own scene**
  (`STOOL_SOLVER` in its `play.py`: implicit-fast, `impratio` 10). Its controller was tuned while a
  held foot slipped in the hand; under LW-v0's new options the feet are held firmly and the
  controller does not fit them yet. The other gallery entries run LW-v0's options. The
  `ycb-grasp` policies are still the ones trained before 2.3.0.
- **MuJoCo 4.2.0** (was 4.0.1). LW-v0's files load unchanged: MuJoCo 4.1 removed the geom
  attribute `solmix` (4.2 reads it and ignores it), and its default contact mixing is what the
  files' equal weights gave. The station compiles to the same model; the home pose holds as
  before, and linker-sim-isaac's drive recording replays to the same arm and hand deviations
  until the hands press (then 0.026 rad, was 0.027). Runs with contacts are not bit for bit
  4.0.1's (MuJoCo 4.1 and 4.2 changed collision detection and the solver's arithmetic): the
  stool's live modes still end assembled, in 43 s (one leg), 212 s (the feet; was 204 s) and
  404 s (the whole stool; was 398 s); `ycb-grasp`'s policies, three drops of each object, grasp
  87 of 93 with the O6 (was 86) and 98 of 99 with the O30 (as before); `l30-cylinder-rotation`'s
  turns the same 186 of 192 stored grasps at 0.60 rad/s. One thread simulates 15-25% faster.
- **MuJoCo Studio listens on this computer only through its own option** (`private`; 4.0.1
  had none) instead of a replaced socket function: the same address (`127.0.0.1`), and the
  viewer tests check it.
## 2.2.0 (2026-12-17)

- **Gallery entry `stool-assembly` 0.2.0** (linker-sim-isaac's, copied): its recorded run is
  re-recorded with the current controller on linker-lw-v0 2.0.0 (`whole_replay.npz`, 365 s), and
  linker-sim-isaac's quoted rate is 33 of 40 whole-stool runs. Here on linker-lw-v0 2.0.0 (and
  MuJoCo 4.0.1) the live modes still end assembled: one leg 43 s, the feet 204 s, the whole stool
  398 s.
- **LW-v0's files: `linker-lw-v0` 2.0.0** (linker-sim-assets 2.0.0; was 1.0.1), as linker-sim-isaac
  pins. It changes LW-v0's physics in one place, the O6: the hand motor model `geared-shaft-v2`
  and softer joint limits (solimplimit 0.95); and it carries LW-v0 with O30 hands. A policy
  trained on 1.x's O6 may grasp differently: evaluate it again.
- **Gallery entry `ycb-grasp` 0.4.0: choose the hand** (linker-sim-isaac's, copied).
  `gallery run ycb-grasp --hand o30` opens `Station(assembly="lw_v0_o30")` with an O30 grasp
  policy (deterministic evaluation over the drop region: 95.3% of training objects, 80.8% of all
  YCB objects) and the 33 YCB objects it grasps in at least 95% of trials there; `--hand o6`
  (the default) keeps 0.3.0's policy and objects, trained, evaluated (91.4% and 76.8%) and
  selected on the O6's first motor model, geared-shaft-v1. Here, with the O30: every object comes
  to rest, and six objects, three drops each, were grasped in 18 of 18 drops (the test suite's
  check drops each once). The gallery has
  entry options: a manifest's `options` and artifacts for one choice only; `gallery.run` and
  `fetch` take them (`gallery.options`), `gallery run` takes `--hand`, and only the chosen
  hand's files are downloaded.
- **Gallery entry `stool-assembly`: the near feet (`foot_2`, `foot_3`) are grasped with the palm
  turned to azimuth ±55°, roll 25°** (linker-sim-isaac's controller, copied; was ±35° with roll 12°), so the
  wrist keeps 0.35-0.66 rad inside its joint limits during their insert (it had 0.004 rad and
  failed with `insert-ik` when the foot pivoted in the hand). Feet live over 10 start offsets:
  8/10 -> 10/10 with v1 files and with geared-shaft-v2 files; the whole stool 3 of 3 with each.
- **LW-v0 with O30 hands** (linker-sim-assets' assembly `lw_v0_o30`; needs a `linker-lw-v0` that
  contains it): `Station(assembly="lw_v0_o30")` loads the station with a LinkerHand O30 (20 driven
  joints) on each arm, the same arms, cameras, support, poses and physics. Each hand takes 20 shaft
  targets (`workstation.hand_joints`), `observe()` reports 27 joints per unit, and
  `hand.presets("lw_v0_o30")` has its "open" (its home) and "close" (a power grasp, `hand.O30_CLOSE`).
  `assets` and `physics` take an `assembly` argument (default `"lw_v0"`, read as before);
  `workstation.PALM_OFFSETS` holds each hand's palm point.
- **Hand motor `geared-shaft-v2`** for every hand whose `motor.yaml` names it (linker-sim-assets
  from the O30 on, the O6 too): the shaft is updated every physics step from the measured joint
  position and speed, with an optional `shaft_inertia`, fused with the torque guard in one Warp
  kernel (`hand.HandMotorV2`, linker-sim-isaac's, copied). Robot files that name
  `geared-shaft-v1` (linker-lw-v0 1.0.x) still run it (`hand.HandMotor`). `tests/data/
  drive_reference.npz` is linker-sim-isaac's v2 recording; the v1 one is kept as
  `drive_reference_v1.npz`. `tools/check_copies.py` compares with linker-sim-isaac 26c7816.

## 2.1.0 (2026-12-03)

- **Gallery entry `l30-cylinder-rotation` 0.1.0**, linker-sim-isaac 2.1.0's entry on MuJoCo:
  rotate a cylinder in the L30 left hand. The scene is linker-sim-assets' L30 left bench
  (`assemblies/l30_left_bench/`, linker-sim-assets 1.1.0): the hand lying palm up on LW-v0's
  table, under LW-v0's top camera. The policy, an in-hand rotation teacher, turns a cylinder
  of six sizes taken from its stored grasps; a striped visual shows the rotation. The entry
  downloads the assembly as an archive built from a linker-sim-assets release tag and unpacks
  it in its cache, so the `linker-lw-v0` package stays at v1.0.1. Weights, grasps and robot
  files are Apache-2.0, from the same release as linker-sim-isaac's (a file linker-sim-isaac
  has downloaded is copied). The episode, policy and placement code is linker-sim-isaac's
  (`tools/check_copies.py`, now pinned to linker-sim-isaac v2.1.0); fed linker-sim-isaac's engine
  readings, it makes the same decisions (`tests/data/l30_gallery_reference.npz`).
- **Gallery entry `stool-assembly` 0.1.0**, linker-sim-isaac 2.1.0's entry on MuJoCo: both arms
  assemble the Fabrica stool (nine parts, scaled 2.5x) with a scripted controller that reads
  the simulator's ground truth. Modes: a recorded whole-stool run on linker-sim-isaac 2.0.0's
  physics (opens playing, 1x-8x), the whole stool live (about 395 s simulated), one leg and
  the feet live. On the CPU a live run is deterministic, and every mode ends with its parts in
  place; live modes run at about 2-3x real time on one core. `controller.py` is
  linker-sim-isaac's (`tools/check_copies.py`), and replays the research controller's recorded
  run command for command (`tests/test_stool_gallery.py`); the controller reads the contacts
  here as it does there (`tests/test_stool_scene.py`). Stool meshes: MIT (Fabrica, Yunsheng
  Tian et al.). The entry runs its own viewer loop: a live run is one call into the
  controller, which serves the viewer tick by tick.
- The gallery holds pretrained policies and scripted controllers, on LW-v0 and on
  linker-sim-assets assemblies (wording in `gallery`, the CLI help and the documentation).
- Tests marked `slow` (the whole stool live, minutes) run before a release (`pytest -m slow`);
  CI's scheduled gallery job leaves them out.

## 2.0.0 (2026-11-30)

The first release of linker-sim-mujoco: one Linker workstation, LW-v0, simulated on the CPU
with MuJoCo 4.0.1, with the same robot, controllers and limits as linker-sim-isaac 2.0.0 on
the GPU. It replaces this repository's earlier multi-robot workspace (the package
`linker_sim`, tags `v0.1.0` and `v1.0.0`); hence 2.0.0. The
[migration guide](docs/migration.md) lists what changed.

- **LW-v0** (two AR5 arms with O6 hands, the table, the cameras' poses and intrinsics) from
  the files of linker-sim-assets `v1.0.1`, installed as the package `linker-lw-v0` (linker-sim-isaac
  2.0.0 uses `v1.0.0`, the same robot; 1.0.1 makes the table matte in MuJoCo Studio);
  `workstation.Station` steps one workstation a decision (1/60 s) at a time, with your
  objects.
- **Physics** from LW-v0's files: 480 Hz, actions at 60 Hz, on one CPU core.
- **Arm actions** (`arm.ArmAction`) as the real arm is commanded through the xCore SDK: joint
  goals through a jerk-limited trajectory generator, or your own path; joint or pose
  commands; the real controller's velocity, acceleration and jerk limits, joint ranges and
  wrist region; the servo model with the real torque caps.
- **Hand actions** (`hand.HandAction`): the O6's self-locking motors (motor model
  `geared-shaft-v1`), each drive kept 1 N·m below its force limit.
- **Objects** from meshes (`objects`), with the same mass properties and contact material
  as linker-sim-isaac.
- **Viewers** (`viewer.Panel`, `viewer.run`): an interface written once, shown in MuJoCo
  Studio or viser in a browser, at real time.
- **Playground** (`linker-sim-mujoco play`): drive either arm and hand from the keyboard.
- **Policy gallery** (`linker-sim-mujoco gallery`): `ycb-grasp` 0.3.0, the left hand grasping
  31 YCB objects it has not seen in training, dropped anywhere on the left half of the
  table; its files are linker-sim-isaac's release `ycb-grasp-0.3.0`.
- **A first lesson** (`examples/pick_up_a_box.py`, `docs/lesson.md`): your own object,
  grasped with the gallery's policy.
- **Installation** (`install.sh`, one `uv.lock`) and `linker-sim-mujoco doctor`, on macOS
  (Apple Silicon) and Linux x86_64 and ARM64.
- **Shared code:** the arm's trajectory generator and limits, the hand's motor model, the
  physics values and the objects' mass properties are copied from linker-sim-isaac v2.0.0;
  `tools/check_copies.py` compares them on every pull request.

Differences from linker-sim-isaac 2.0.0:
- MuJoCo 4.0.1 instead of MuJoCo-Warp 3.17: replaying linker-sim-isaac's drive recording,
  the joints agree to 4e-6 rad, until a hand presses on a contact; there the two engines'
  collision detection differs (0.014 rad for the thumb).
- Camera images are not rendered, and there are no snapshots or Isaac Lab task API.
