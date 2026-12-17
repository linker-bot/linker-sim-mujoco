"""The policy gallery: pretrained policies and scripted controllers that run on LW-v0 and on
linker-sim-assets assemblies (``linker-sim-mujoco gallery``).

An entry is a folder in ``policy-gallery/`` of the repository:

    manifest.yaml   name, version, title, description, license, the linker-sim-mujoco versions it
                    runs on (``linker_sim_mujoco``, a version specifier) and its ``artifacts`` (file
                    name -> url and sha256); optionally ``options`` (name -> ``choices`` and
                    ``default``), e.g. the hand an entry runs with, and an artifact may be for
                    one choice only (``hand: o30`` beside its url)
    play.py         run(artifacts, viewer=, port=, **options): opens the entry's scene in a viewer

``run`` checks the version range, downloads the artifacts into the user cache (checked
against their sha256), then calls the entry's ``play.run`` with the artifact paths and the
viewer. Each entry owns its scene, observation, action and episode code; the runner
interprets nothing else. An entry is for trying a policy or controller interactively;
measuring it belongs to the repository it was developed in.

The project cache (``~/.cache/linker-sim-mujoco/gallery/<entry>/<file>``) holds verified entry files.
To try an entry before its artifacts are published, put each file at its cache path (:func:`artifact_path`); it is used if its
sha256 matches.

The manifest code is copied from linker-sim-isaac v2.0.0:src/linker_sim_isaac/gallery.py.
See tools/check_copies.py for the definitions compared with linker-sim-isaac.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from linker_sim_mujoco import __version__, assets

# The public API (docs/api.md); every other name may change in any release.
__all__ = ["entries", "info", "manifest", "supported", "run", "load", "fetch", "options", "GalleryError"]

_PACKAGE = Path(__file__).resolve().parent
ROOT = _PACKAGE / "_gallery"
if not ROOT.is_dir():
    ROOT = _PACKAGE.parents[1] / "policy-gallery"
FIELDS = (
    "name",
    "version",
    "title",
    "description",
    "license",
    "linker_sim_mujoco",
    "artifacts",
)
OPTIONAL = ("options",)
"""Fields an entry may have: ``options``, name -> ``{"choices": [...], "default": ...}``."""


class GalleryError(RuntimeError):
    """An entry is missing, malformed, not for this linker-sim-mujoco, or its artifacts do not match."""


def entries() -> list[str]:
    """Names of the gallery's entries."""
    return sorted(p.parent.name for p in ROOT.glob("*/manifest.yaml"))


def manifest(name: str) -> dict:
    """An entry's manifest, checked: every field present, every artifact with a url and a
    sha256, a valid version specifier."""
    import yaml
    from packaging.specifiers import InvalidSpecifier, SpecifierSet

    file = ROOT / name / "manifest.yaml"
    if not file.is_file():
        raise GalleryError(f"no gallery entry {name!r}; entries: {', '.join(entries())}")
    data = yaml.safe_load(file.read_text())
    missing = [f for f in FIELDS if f not in data]
    if missing:
        raise GalleryError(f"{file}: missing {', '.join(missing)}")
    if data["name"] != name:
        raise GalleryError(f"{file}: name {data['name']!r} is not the folder name {name!r}")
    options = data.get("options") or {}
    if not isinstance(options, dict):
        raise GalleryError(f"{file}: options must map each option to its choices and default")
    for option, spec in options.items():
        if not (isinstance(spec, dict) and spec.get("choices") and spec.get("default") in spec["choices"]):
            raise GalleryError(f"{file}: option {option!r} needs choices and a default among them")
    for artifact, spec in data["artifacts"].items():
        if not (
            isinstance(spec, dict) and spec.get("url") and len(str(spec.get("sha256", ""))) == 64
        ):
            raise GalleryError(f"{file}: artifact {artifact!r} needs a url and a sha256")
        for option, value in spec.items():
            if option not in ("url", "sha256") and value not in options.get(option, {}).get("choices", ()):
                raise GalleryError(f"{file}: artifact {artifact!r}: {option} {value!r} is not an option's choice")
    try:
        SpecifierSet(data["linker_sim_mujoco"])
    except InvalidSpecifier as error:
        raise GalleryError(f"{file}: linker_sim_mujoco: {error}") from error
    if not (ROOT / name / "play.py").is_file():
        raise GalleryError(f"gallery entry {name!r} has no play.py")
    return data


def supported(data: dict) -> bool:
    """Whether this linker-sim-mujoco's version is in the entry's range."""
    from packaging.specifiers import SpecifierSet

    return SpecifierSet(data["linker_sim_mujoco"]).contains(__version__, prereleases=True)


def info(name: str) -> str:
    """A readable summary of an entry."""
    data = manifest(name)
    lines = [
        f"{data['name']} {data['version']}: {data['title']}",
        "",
        data["description"].strip(),
        "",
        f"License: {data['license'].strip()}",
        f"Runs on linker-sim-mujoco {data['linker_sim_mujoco']} (this is {__version__}"
        + ("" if supported(data) else ", NOT supported")
        + ")",
        *(
            f"Option {k}: {', '.join(map(str, v['choices']))} (default {v['default']})"
            for k, v in (data.get("options") or {}).items()
        ),
        "Artifacts:",
        *(
            f"  {k}: {v['url']}" + "".join(f" ({o} {c})" for o, c in v.items() if o not in ("url", "sha256"))
            for k, v in data["artifacts"].items()
        ),
    ]
    return "\n".join(lines)


def cache_dir() -> Path:
    return assets.cache_dir().parent / "gallery"


def artifact_path(name: str, artifact: str) -> Path:
    return cache_dir() / name / artifact


def options(name: str, **chosen) -> dict:
    """The entry's options: each chosen value checked against its choices, the others their
    default. ``GalleryError`` for an option the entry does not have."""
    data = manifest(name)
    available = data.get("options") or {}
    result = {k: v["default"] for k, v in available.items()}
    for option, value in chosen.items():
        if option not in available:
            raise GalleryError(f"{name} has no option {option!r}")
        if value is None:
            continue
        if value not in available[option]["choices"]:
            raise GalleryError(f"{name}: {option} must be one of {available[option]['choices']}, not {value!r}")
        result[option] = value
    return result


def fetch(name: str, **chosen) -> dict[str, Path]:
    """The entry's artifacts in the user cache, downloaded if missing, checked against their
    sha256: those for the chosen options (:func:`options`; an artifact for another choice is
    skipped)."""
    data = manifest(name)
    selected = options(name, **chosen)
    paths = {}
    for artifact, spec in data["artifacts"].items():
        if any(selected.get(o) != v for o, v in spec.items() if o not in ("url", "sha256")):
            continue
        path = artifact_path(name, artifact)
        if not (path.is_file() and assets.sha256(path) == spec["sha256"]):
            # linker-sim-isaac's gallery has the same entries: reuse a file it has downloaded
            isaac = cache_dir().parent.parent / "linker-sim-isaac" / "gallery" / name / artifact
            url = spec["url"]
            if isaac.is_file() and assets.sha256(isaac) == spec["sha256"]:
                url = isaac.resolve().as_uri()
            _download(url, path, spec["sha256"])
        paths[artifact] = path
    return paths


def _download(url: str, destination: Path, expected_sha256: str) -> None:
    """Download into a temporary file of its own and move it into the cache only if its
    sha256 matches, so a concurrent download or a bad file never replaces a good one."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"linker-sim-mujoco: downloading {url}", file=sys.stderr)
    partial = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}-", suffix=".partial", delete=False
        ) as f:
            partial = Path(f.name)
            with urllib.request.urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, f)
        if assets.sha256(partial) != expected_sha256:
            raise GalleryError(f"{url} does not match the sha256 in the gallery manifest")
        partial.replace(destination)
    except OSError as error:
        hint = f"download it by hand to {destination}"
        parts = url.split("/")
        if url.startswith("https://github.com/") and parts[5:7] == ["releases", "download"]:
            # every file of the entry's release at once: owner/repo, tag
            hint += f", or all of the entry's files: gh release download {parts[7]} -R {parts[3]}/{parts[4]} -D {destination.parent}"
        raise GalleryError(f"could not download {url} ({error}); {hint}") from error
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def run(name: str, viewer: str = "studio", port: int = 0, **chosen):
    """Open an entry's scene in ``viewer`` (``"studio"`` or ``"viser"``; ``port`` 0: the first
    free one from 8080; see the module docstring) with its options (e.g. ``hand="o30"``; the
    others their default); returns when it is stopped (Ctrl+C)."""
    data = manifest(name)
    if not supported(data):
        raise GalleryError(f"{name} runs on linker-sim-mujoco {data['linker_sim_mujoco']}, this is {__version__}")
    selected = options(name, **chosen)
    return load(name).run(fetch(name, **selected), viewer=viewer, port=port, **selected)


def load(name: str):
    """An entry's ``play.py`` as a module (importing it prepares the engine)."""
    spec = importlib.util.spec_from_file_location(
        f"linker_sim_mujoco_gallery_{name}", ROOT / name / "play.py"
    )
    play = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(play)
    return play
