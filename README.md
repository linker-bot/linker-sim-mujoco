![LinkerBot and MuJoCo banner](docs/images/banner.png)

# linker-sim-mujoco

| Interface | Name |
| --- | --- |
| Repository | `linker-sim-mujoco` |
| Python distribution and CLI | `linker-sim-mujoco` |
| Python import | `linker_sim_mujoco` |

Simulate one **Linker LW-v0** workstation on a CPU with MuJoCo 4.0.1. The scene includes two AR5 arms, two O6 hands, the table and camera mounts. Run it on Apple Silicon or Linux and use the browser to drive the robot. For GPU simulation and training, see [linker-sim-isaac](https://github.com/linker-bot/linker-sim-isaac).

| First run | Expected result |
| --- | --- |
| `uv run linker-sim-mujoco doctor` | A one-second simulation, a real-time factor and `All checks passed.` |
| `uv run linker-sim-mujoco play` | Open the printed URL, click the scene and press I or K to move the palm target. |
| `uv run linker-sim-mujoco gallery run ycb-grasp` | Choose an object, press **Drop**, then **Grasp** to attempt a lift. |

![The left O6 hand lifts an apple in a MuJoCo simulation.](docs/images/mujoco-grasp.gif)

For the former multi-robot workstation, asset composer and telemetry replay, see the [legacy release](https://github.com/linker-bot/linker-sim-mujoco/tree/v1.0.0).

The gallery's policy weights are for research use only (see [the gallery](docs/getting-started.md#4-the-gallery)).
[中文快速入门](docs/zh-CN/README.md)

```bash
git clone https://github.com/linker-bot/linker-sim-mujoco.git && cd linker-sim-mujoco
./install.sh                              # macOS (Apple Silicon) or Linux; installs everything into .venv
uv run linker-sim-mujoco doctor                  # checks the installation and this computer's speed
uv run linker-sim-mujoco play                    # drive LW-v0 in your browser (MuJoCo Studio)
uv run linker-sim-mujoco gallery run ycb-grasp   # a pretrained grasp policy
```

```python
import numpy as np

from linker_sim_mujoco import hand
from linker_sim_mujoco.workstation import Station, arm_action_cfg

station = Station(arm_left=arm_action_cfg("left", command="pose", frame="palm"))
pos, quat = station.palm_pose("left")
goal = np.concatenate(station.to_base("left", pos + (0, 0, 0.05), quat))  # palm 5 cm up
for _ in range(60):  # one simulated second
    station.step(arm_left=goal, hand_left=hand.PRESETS["close"])
```

## Workstation architecture

![The playground, policy gallery and Python scripts share one LW-v0 Station. It loads MJCF assets, applies arm and hand commands, and advances MuJoCo physics on the CPU.](docs/images/workstation-architecture-en.gif)

## Documentation

- [Getting started](docs/getting-started.md): install, check, play, the gallery, a first
  script, troubleshooting
- [A first lesson](docs/lesson.md): a small lesson built on the API, step by step
  ([`examples/pick_up_a_box.py`](examples/pick_up_a_box.py))
- [API reference](docs/api.md): everything you can build on, and the versioning rules
- [The two viewers](docs/viewers.md): MuJoCo Studio and viser, their differences, network
  access, embedding in your page
- [Requirements](docs/requirements.md): supported computers, measured speeds, how to test
  a computer
- [Migration from 0.1](docs/migration.md): removed features and the replacement API
- [Changelog](CHANGELOG.md)
- [中文快速入门](docs/zh-CN/README.md) (Chinese: install, play, the gallery, the first lesson)

## Scope and installation

Install from a Git checkout using `./install.sh` or `uv sync --locked`. Run the lesson scripts from the checkout.

The robot assets are installed as the `linker-lw-v0` Python package from a Git URL.
No submodule initialization is required, but installation still requires `git` and
access to GitHub. The gallery and the first lesson download policy and object files
on first use, verify their SHA-256 checksums and cache them under
`${XDG_CACHE_HOME:-~/.cache}/linker-sim-mujoco/gallery/`.

Camera poses and intrinsics are available through the API; simulated camera images
are not provided. Windows and Intel Macs are not supported. For changes from 0.1,
see [Migration from 0.1](docs/migration.md).

## Develop

```bash
uv sync --locked --group dev
uv run --group dev ruff check .
uv run --group dev pytest
```

- The tests are linker-sim-mujoco's acceptance checks: LW-v0 loads unchanged, home holds, the
  drive reference replays, pose commands settle, the gallery grasps, both viewers work.
- They also check the docs: `docs/api.md` must list exactly each public module's
  `__all__`, and every Python example in the README and `docs/` must run.
- The viewer tests open both viewers in headless Chrome and skip without it; set `CHROME`
  to its path if it is not found.
- `LINKER_SIM_MUJOCO_BROWSER_VIEWERS=viser` opens viser only. Use this on machines without a GPU, where Chrome
  draws LW-v0 too slowly for Studio's input. Run the Studio ones on a computer with a GPU
  before merging.
- Compare shared controller definitions and reference data against the pinned Isaac release with
  `python tools/check_copies.py /path/to/linker-sim-isaac`. The check runs on every PR.
