# Getting started

From nothing to the robot moving in your browser: install, check, play, the gallery,
your first script. It takes about ten minutes, most of it downloading.

You need a Mac with Apple Silicon or a Linux computer (x86_64 or ARM64), about 2 GB of
disk, `git`, and a browser. No GPU is needed for the simulation. See
[requirements](requirements.md) for details.

## 1. Install

Get the repository, then run its installer:

```bash
git clone https://github.com/linker-bot/linker-sim-mujoco.git
cd linker-sim-mujoco
./install.sh
```

`install.sh` installs uv (a Python package manager) into `~/.local/bin` if you don't have
it, then Python 3.12 and every package into `.venv` in this folder, exactly as pinned in
`uv.lock`. uv also stores managed Python installations and caches outside this folder,
and its installer may update shell startup files. At the end it runs
`linker-sim-mujoco doctor` (next section).

If the installer installed uv, this terminal doesn't find it yet (`uv: command not found`):
open a new terminal, or run `source ~/.local/bin/env`.

LW-v0's robot files come with the installation: the package `linker-lw-v0` from
[linker-sim-assets](https://github.com/linker-bot/linker-sim-assets) at its release tag
`v3.0.0`, which uv fetches with `git`. No `git submodule update` is needed.
Keep the checkout for the lesson scripts in `examples/`.

## 2. Check

```bash
uv run linker-sim-mujoco doctor
```

It checks the installed versions, runs Warp and torch on the CPU, and simulates LW-v0 for
one second. The last check reads something like:

```text
[ok] simulation: LW-v0 3.0.0, MuJoCo 4.2.0: home pose held to 9.2e-08 rad; 1 s simulated at 15x real time on one thread
All checks passed.
```

The real-time factor (here 15×) says how much faster than real time this computer runs
the station. Above about 4× everything should run at real time (an estimate until slower
computers are measured, see [requirements](requirements.md)).

Every command runs in the folder's environment through `uv run`. Or activate it once per
terminal with `source .venv/bin/activate`, then drop the `uv run`.

## 3. Play

```bash
uv run linker-sim-mujoco play
```

It prints an address such as `http://127.0.0.1:8080/`. Open it in your browser: the
station appears after a few seconds, with a 5 cm box on the table under the right hand.
Studio's own messages in the terminal ("Model changed: the browser page reloads
automatically.", log lines about a browser connecting) are normal. **Click into the scene once**, so the page gets the
keys. Then:

| Key | What it does |
| --- | --- |
| I / K, J / L, U / O | Move the active arm's palm goal (the right arm at the start) forward / back, left / right, up / down, relative to your view |
| Shift + the same keys | Turn the goal instead |
| Tab | Switch arm |
| 1 / 2 / 3 / 4 | Hand: open / close / pinch / thumb oppose |
| R | Reset |
| Mouse | Turn and move the camera |

The arm follows its goal as the real arm does, within the real controller's limits. The
panel shows the arm's tool pose, how far the palm still is from the goal, how often a
limit intervened, the contacts and the speed. Ctrl+C in the terminal stops it.

The same playground in the other viewer:

```bash
uv run linker-sim-mujoco play --viewer viser
```

In viser each key press moves the goal a little (holding a key repeats it), and you can
also drag the goal's handle with the mouse. The [viewers guide](viewers.md) explains the
differences.

**Working on a remote Linux computer?** The page is served to that computer only. Forward
the port: `ssh -L 8080:127.0.0.1:8080 <computer>`, then open
`http://127.0.0.1:8080/` on yours.

## 4. The gallery

Pretrained policies and scripted controllers running on LW-v0 and on linker-sim-assets assemblies:

```bash
uv run linker-sim-mujoco gallery list
uv run linker-sim-mujoco gallery info ycb-grasp
uv run linker-sim-mujoco gallery run ycb-grasp            # or --viewer viser
uv run linker-sim-mujoco gallery run ycb-grasp --hand o30 # with LinkerHand O30 hands
uv run linker-sim-mujoco gallery run l30-cylinder-rotation
uv run linker-sim-mujoco gallery run stool-assembly
```

The first run of an entry downloads its files (for `ycb-grasp`: `policy.npz` and `objects.npz`,
with `--hand o30` `policy_o30.npz` and `objects_o30.npz` instead;
for `l30-cylinder-rotation`: `policy.npz`, `grasps.npz` and the robot files
`l30_left_bench.tar.gz`; for `stool-assembly`: the stool and its recorded run,
`fabrica_stool.tar.gz`) from the URLs in its `manifest.yaml`. Files are checked against the manifest's
SHA-256 values and cached under `${XDG_CACHE_HOME:-~/.cache}/linker-sim-mujoco/gallery/<entry>/`.
The first lesson uses these files too. If a release requires authentication, use the
URL and destination in the error message to download the files with an authenticated
client; subsequent runs reuse files whose checksums match.

In `ycb-grasp`, `--hand` picks the hand: `o6` (the default, LW-v0 as shipped) or `o30`
(`Station(assembly="lw_v0_o30")`, LW-v0 with LinkerHand O30 hands), each with its own policy
and objects. Choose one of the objects in the panel's list (31 with the O6, 33 with the O30)
and press **Drop**: it lands at a random spot on the left half of the table. Once it rests there, press **Grasp**. The left arm and hand pick it up and hold it 15 cm
up, and the panel says whether it was grasped. **Reset** clears the table.

**Its weights are for research use only (non-commercial).** `gallery info` shows the
licences. A retrained policy that may be shipped in products comes with a later version.

### `l30-cylinder-rotation`: rotate a cylinder in the L30 left hand

![In a MuJoCo simulation, the L30 left hand, palm up, turns a striped 4 cm cylinder about the vertical, recorded in MuJoCo Studio at real speed.](images/l30-cylinder-rotation.gif)

linker-sim-assets' L30 left bench (`assemblies/l30_left_bench/`, from linker-sim-assets 1.1.0):
the L30 left hand lying palm up on the centre of LW-v0's table, its fingers towards the
arm-base column, under LW-v0's top camera, without arms. The entry downloads the assembly and
every file it loads as one archive, built from a linker-sim-assets release tag, and unpacks it
in its cache. Of the `linker-lw-v0` package it uses only the table's position, to draw the
floor below it.

- **Size**: the cylinder, 0.8× to 1.3× (3.2 to 5.2 cm across and as tall; 50 g at every
  size), the six sizes the policy was trained on.
- **Start**: puts the cylinder in the hand in one of the policy's stored grasps, chosen at
  random (1,000 per size). The policy turns it about the vertical from the first decision.
  The episode runs until the cylinder drops, meaning it leaves a 4 cm height window or tilts
  more than 45°, or until Reset. After 20 s, a mean rotation speed of at least 0.35 rad/s is
  reported as a success under the training criterion; the cylinder keeps turning.
- **Reset**: takes the cylinder out of the hand.

The panel shows the time, the mean and current rotation speed about the vertical, the turns
so far, and why the cylinder dropped. The cylinder has a striped visual to show it turning,
8 sectors with one orange-red as the marker. The stripes have no mass and no contacts; the
physics is the trained cylinder's. The scene runs much faster than real time on one core (about
45 times on the development machine), so the viewer holds it to real time.

The policy is the teacher of an in-hand rotation policy (HORA), trained in simulation with
domain randomization. It reads privileged information from the simulator: the cylinder's
displacement since the start, its friction, mass and size. It therefore runs in simulation
only. The policy for the real hand is a student distilled from it, not part of this entry.
The [acceptance tests](../tests/test_l30_scene.py) check that the 0.8×, 1.0× and 1.3× cylinders
turn for 20 s from the same stored grasp, that the wrist stays held, that the parked
cylinders touch nothing, and that the same engine readings give the decisions
linker-sim-isaac's scene made.

**Licences.** The policy weights, the stored grasps and the robot files are Apache-2.0; the
archive carries linker-sim-assets' NOTICE.

### `stool-assembly`: assemble the Fabrica stool with both arms

One workstation with the nine parts of a stool on the table, scaled 2.5×: the seat (face
down), four legs and four feet. Both arms and O6 hands put it together: each leg into its
socket in the seat, then a foot onto the end of each leg. The stool is the `stool_circular`
model of the Fabrica project by Yunsheng Tian et al. (MIT licence, github.com/yunshengtian/Fabrica).

![In a MuJoCo simulation, both arms of LW-v0 assemble the Fabrica stool: legs into the seat, then a foot onto each leg, from the stool-assembly gallery's live run, sped up 24 times with the middle cut (t = 0-116 s, then 279-395 s).](images/stool-assembly.gif)

The entry is a **scripted controller**, not a learned policy: every tick it reads the ground
truth of the simulator (the parts' and palms' poses, the contacts) and corrects the arms' paths
from it. It works on one fixed layout of the parts. It is the controller of the
fabrica-stool-gt research repository, retuned for linker-sim-isaac 2.0, and the same
`controller.py` as linker-sim-isaac's entry.

The panel:

- **Mode**:
  - **Whole stool, replay** (opens playing): a recorded run of the controller on
    linker-sim-isaac's physics (linker-lw-v0 2.0.0, 365 s of simulated time). It poses the robot and the parts
    frame by frame without stepping physics, so **Speed** (1×, 2×, 4×, 8×; it opens at 4×) is
    exact at every level.
  - **Whole stool, live**: the controller on this product's physics, in about 404 s of
    simulated time.
  - **One leg, live** (about 43 s) and **Feet, live** (the four legs placed in their sockets,
    then the four feet; about 212 s).
- **Start** runs a live mode from the reset scene, **Pause / Play** holds it and the replay,
  **Reset** puts every part back. Changing the mode resets the scene. A button that does not
  apply (Start while a run is going, Speed in a live mode) does nothing.
- The panel shows what the controller is doing, how many legs and feet are in place (the
  task's own check: pose and peg geometry), the simulated time and the speed.

On the CPU a live run is deterministic: every run of a mode is the same, bit for bit, and each
mode ends with all its parts in place. (On the GPU, linker-sim-isaac measures rates instead:
33 of 40 whole-stool runs.) Live modes run as fast as one core allows, drawing every second
control tick: about 2-3× real time on the development machine, so they have no speed button.
The [acceptance tests](../tests/test_stool_scene.py) run the modes through the entry's own
scene and check that the controller reads the contacts here as it does in linker-sim-isaac;
[tests/test_stool_gallery.py](../tests/test_stool_gallery.py) replays a recorded run of the
research controller through `controller.py`, command for command. After 2.1.0 the near
feet (`foot_2`, `foot_3`) are grasped with the palm turned further (`NEAR_FOOT_GRASP`), so in
Feet and the whole stool the commands are the research controller's only up to the first near
foot's pickup.

**Licences.** The stool's meshes and collision shapes are MIT (Fabrica; the licence is in the
archive). The recorded run was generated with linker-sim-isaac's code.

## 5. Your first script

linker-sim-mujoco is a Python library first; the playground and the gallery are built on it.
Save this as `first.py` in the folder and run `uv run python first.py`:

```python
import numpy as np

from linker_sim_mujoco import hand
from linker_sim_mujoco.workstation import Station, arm_action_cfg

station = Station(arm_left=arm_action_cfg("left", command="pose", frame="palm"))
pos, quat = station.palm_pose("left")  # the palm point, station frame
goal = np.concatenate(station.to_base("left", pos + (0, 0, 0.05), quat))  # 5 cm up
for _ in range(60):  # one simulated second: 60 decisions
    station.step(arm_left=goal, hand_left=hand.PRESETS["close"])
print("palm moved up", station.palm_pose("left")[0][2] - pos[2], "m")
```

Then build a lesson with buttons in a viewer: [a first lesson](lesson.md). Everything you
can use is in the [API reference](api.md).

## When something goes wrong

| What you see | What to do |
| --- | --- |
| `install.sh: linker-sim-mujoco needs a Mac with Apple Silicon` | Intel Macs aren't supported (MuJoCo 4 has no build for them) |
| `glibc ... is too old` | Use a newer Linux: Ubuntu 20.04+ on x86_64, 22.04+ on ARM64 |
| A gallery download fails | The message names the file's URL and where it goes: download it by hand to that path (its sha256 is checked) |
| `doctor` fails on the simulation, or reports below 1× | The computer is too slow or busy; close other programs and try again, then report it |
| The page stays blank, or Studio says "Connecting…" | Wait up to a minute (Studio downloads the whole model, about 290 MB); try `--viewer viser` |
| The page is very slow, Studio's keys lag by seconds | The browser draws without a GPU: check `chrome://gpu`, or use `--viewer viser` |
| Keys do nothing | Click into the scene first. In Studio another tab may hold the panel: close it, or press "Steal control" |
| `Port N is already in use` (Studio, after `--port N`) | Pick another port, or leave out `--port` to take the first free one from 8080. viser moves to the next free port by itself; read the address it prints |

To report a problem, include the output of `uv run linker-sim-mujoco doctor`.
