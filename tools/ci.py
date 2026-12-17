"""CI prerequisites and wheel checks; no changes to the simulator's public API."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = (
    "drive_reference.npz", "drive_reference_v1.npz", "o6_motor_v1.yaml", "gallery_reference.npz",
    "palm_reference.json", "l30_gallery_reference.npz", "stool_one_leg_transcript.jsonl.gz",
)
ENTRIES = ("ycb-grasp", "l30-cylinder-rotation", "stool-assembly")
"""The gallery entries the wheel must hold, each with every file its play.py loads."""


def check_fixtures():
    for name in FIXTURES:
        path = f"tests/data/{name}"
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", path], cwd=ROOT, capture_output=True
        )
        if tracked.returncode or not (ROOT / path).is_file():
            raise SystemExit(f"Missing committed test fixture: {path}. See PR #9.")


def fetch_gallery():
    from linker_sim_mujoco import assets, gallery

    # urllib cannot use gh's authentication for private release assets. On trusted
    # scheduled/manual runs, GALLERY_READ_TOKEN may supply read access through gh.
    if os.environ.get("GH_TOKEN"):
        for name in gallery.entries():
            for artifact, spec in gallery.manifest(name)["artifacts"].items():
                path = gallery.artifact_path(name, artifact)
                if path.is_file() and assets.sha256(path) == spec["sha256"]:
                    continue
                url = urlparse(spec["url"])
                parts = url.path.strip("/").split("/")
                if url.hostname != "github.com" or len(parts) != 6 or parts[2:4] != ["releases", "download"]:
                    raise SystemExit(f"Not a GitHub release asset: {spec['url']}")
                path.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["gh", "release", "download", parts[4], "--repo", "/".join(parts[:2]),
                     "--pattern", parts[5], "--dir", str(path.parent), "--clobber"],
                    check=True, timeout=120,
                )
        # fetch() checks the manifest's SHA-256 even for authenticated downloads.
    for name in gallery.entries():
        gallery.fetch(name)


def wheel_smoke():
    # Run outside the checkout, in isolated mode: an editable/source import would
    # otherwise hide missing wheel files. The workflow installs the wheel first.
    code = "from linker_sim_mujoco import assets; assert assets.path('lw_v0.xml').is_file()"
    code += "; from linker_sim_mujoco import gallery"
    code += f"; assert set(gallery.entries()) >= {set(ENTRIES)!r}"
    code += f"; [(gallery.info(n), gallery.load(n)) for n in {ENTRIES!r}]"  # load: the entry's own files
    cli = Path(sys.executable).with_name("linker-sim-mujoco")
    with tempfile.TemporaryDirectory(prefix="linker-sim-mujoco-wheel-") as directory:
        subprocess.run([sys.executable, "-I", "-c", code], cwd=directory, check=True, timeout=60)
        for name in ENTRIES:
            subprocess.run([str(cli), "gallery", "info", name], cwd=directory, check=True, timeout=60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fixtures", "gallery", "wheel"))
    args = parser.parse_args()
    if args.command == "fixtures":
        check_fixtures()
    elif args.command == "gallery":
        fetch_gallery()
    else:
        wheel_smoke()
