![LinkerBot and MuJoCo banner](docs/images/banner.png)

# linker-sim-mujoco

English · [中文快速入门](docs/zh-CN/README.md)

Part of [Linker Sim](https://github.com/linker-bot/linker-sim) · CPU workstation simulation

Simulate one **Linker LW-v0** workstation on a CPU with MuJoCo 4.2.0. The scene includes two AR5 arms, two O6 hands, a table and camera mounts. You can read camera poses and intrinsics through the API. This backend does not render camera sensor images.

- [Drive the arms and hands](docs/getting-started.md#3-play) in a browser with MuJoCo Studio or viser.
- [Run the pretrained grasp policy](docs/getting-started.md#4-the-gallery) on YCB objects. The `ycb-grasp` weights are for **non-commercial research only**.
- [Watch the L30 left hand rotate a cylinder](docs/getting-started.md#l30-cylinder-rotation-rotate-a-cylinder-in-the-l30-left-hand) with a pretrained in-hand rotation policy on linker-sim-assets' L30 left bench (Apache-2.0; a simulation-only teacher).
- [Watch both arms assemble a stool](docs/getting-started.md#stool-assembly-assemble-the-fabrica-stool-with-both-arms) from nine Fabrica parts, with a scripted controller on the simulator's ground truth (a recorded run, or live).
- [Build a lesson](docs/lesson.md) that adds an object and controls the workstation from Python.

![The left O6 hand lifts an apple in a MuJoCo simulation.](docs/images/mujoco-grasp.gif)

![In a MuJoCo simulation, both arms of LW-v0 assemble the Fabrica stool: legs into the seat, then a foot onto each leg, from the stool-assembly gallery's live run, sped up 24 times with the middle cut.](docs/images/stool-assembly.gif)

## Quick start

| Machine | First run |
| --- | --- |
| Apple Silicon Mac or Linux desktop (x86_64 or ARM64) | Open the playground or grasp demo in a browser with hardware-accelerated WebGL 2. |
| Linux server over SSH | Run the headless lesson check. To use a viewer, [forward its port over SSH](docs/getting-started.md#3-play). |
| Linux with an NVIDIA GPU for Isaac Lab simulation or training | Use [linker-sim-isaac](https://github.com/linker-bot/linker-sim-isaac) for the GPU version of LW-v0. |

Allow about 2 GB of disk space. Install Git and either curl or wget. On Linux, the minimum glibc version is 2.28 for x86_64 and 2.34 for ARM64. See the [platform requirements](docs/requirements.md).

```bash
git clone https://github.com/linker-bot/linker-sim-mujoco.git
cd linker-sim-mujoco
./install.sh
```

The installer creates `.venv`, installs the robot assets and runs `linker-sim-mujoco doctor`. Look for `All checks passed.` after the one-second simulation. If the installer added uv, run `source ~/.local/bin/env` in your current terminal. Run the commands below from the cloned repository.

| Try it | Command | What to look for |
| --- | --- | --- |
| Headless lesson | `uv run python examples/pick_up_a_box.py --check` | The grasp check reports the box height and prints `passed` on success. |
| Manual control | `uv run linker-sim-mujoco play` | Open the printed URL, click the scene, then press I or K to move the palm target. |
| Grasp demo | `uv run linker-sim-mujoco gallery run ycb-grasp [--hand o30]` | Choose an object, press **Drop**, wait for it to settle, then press **Grasp** to attempt a lift (the O6 hand, or with `--hand o30` the O30). |
| In-hand rotation demo | `uv run linker-sim-mujoco gallery run l30-cylinder-rotation` | Choose a cylinder size and press **Start**. The L30 left hand turns the striped cylinder until it drops or you press **Reset**. |
| Assembly demo | `uv run linker-sim-mujoco gallery run stool-assembly` | A recorded assembly of the stool plays at 4x. Pick a live mode and press **Start** to run the controller on live physics. |

The gallery demos and the headless lesson download their policy, object and robot files on first use, verify their SHA-256 digests and cache them under `${XDG_CACHE_HOME:-~/.cache}/linker-sim-mujoco/gallery/`.

## Workstation architecture

![The playground, policy gallery and Python scripts share one LW-v0 Station. It loads MJCF assets, applies arm and hand commands, and advances MuJoCo physics on the CPU.](docs/images/workstation-architecture-en.gif)

In Python, import `Station` from `linker_sim_mujoco.workstation`. The [first script](docs/getting-started.md#5-your-first-script) moves the left palm up 5 cm. The [box lesson](examples/pick_up_a_box.py) adds an object and runs a complete grasp.

## Documentation

- [Getting started and troubleshooting](docs/getting-started.md) covers installation, playground controls, the grasp demo and a first script.
- [A first lesson](docs/lesson.md) walks through creating the object, loading the policy and building the control panel.
- [API reference](docs/api.md) describes the public Python interfaces, units, coordinate frames and versioning rules.
- [Viewers](docs/viewers.md) compares MuJoCo Studio and viser and covers network access and embedding.
- [Development and validation](.github/CI.md) describes the source, wheel, browser and cross-repository checks.

<details>
<summary>Run the development checks</summary>

```bash
uv sync --locked --group dev
uv run --group dev ruff check .
uv run --group dev pytest
```

Viewer tests use headless Chrome. Set `CHROME` to its executable if needed, or `LINKER_SIM_MUJOCO_BROWSER_VIEWERS=viser` to exercise only viser. To compare shared controller definitions and reference data with the pinned Isaac release, run `python tools/check_copies.py /path/to/linker-sim-isaac`.

</details>

## Versions

The quick start uses the current `main` checkout. For the 2.1.0 release, run `git checkout v2.1.0` after cloning.

| Component | Version or tag | What it identifies |
| --- | --- | --- |
| Simulation code | [v2.1.0](https://github.com/linker-bot/linker-sim-mujoco/releases/tag/v2.1.0) | The `linker-sim-mujoco` distribution and CLI, and the `linker_sim_mujoco` Python package. See the [changelog](CHANGELOG.md) and [published releases](https://github.com/linker-bot/linker-sim-mujoco/releases). |
| Robot assets | [linker-sim-assets v3.0.0](https://github.com/linker-bot/linker-sim-assets/tree/v3.0.0) | The `linker-lw-v0` model files installed with the environment: LW-v0 (its O6 on the hand motor `geared-shaft-v2`) and LW-v0 with O30 hands (rubber fingertip pads). |
| Grasp policy | [ycb-grasp-0.4.0](https://github.com/linker-bot/linker-sim-isaac/releases/tag/ycb-grasp-0.4.0) | The policy weights (O6 and O30) and YCB object data used by the gallery and box lesson. |
| In-hand rotation policy | [l30-cylinder-rotation-0.1.0](https://github.com/linker-bot/linker-sim-isaac/releases/tag/l30-cylinder-rotation-0.1.0) | Policy weights, stored grasps and the L30 left bench from linker-sim-assets 1.1.0, downloaded on first use. |
| Stool assembly | [stool-assembly-0.2.0](https://github.com/linker-bot/linker-sim-isaac/releases/tag/stool-assembly-0.2.0) | The Fabrica stool's meshes and collision shapes and a recorded run, downloaded on first use. |

For the former multi-robot workspace, asset composer and telemetry replay, use [this repository’s v1.0.0 documentation](https://github.com/linker-bot/linker-sim-mujoco/tree/v1.0.0#readme). The [migration guide](docs/migration.md) covers the package rename and the LW-v0 API.

## License

The project code uses the [Apache-2.0 license](LICENSE). The [NOTICE](NOTICE) includes the MIT attribution for the drive models. Each gallery manifest lists the terms for its weights and data: [ycb-grasp](policy-gallery/ycb-grasp/manifest.yaml) (non-commercial research only), [l30-cylinder-rotation](policy-gallery/l30-cylinder-rotation/manifest.yaml) (Apache-2.0), [stool-assembly](policy-gallery/stool-assembly/manifest.yaml) (MIT stool meshes from Fabrica).
