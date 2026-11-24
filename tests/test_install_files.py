"""The files that install PRISM's libraries agree with one another.

uv builds PRISM's environment from two files: pyproject.toml names the libraries PRISM runs on and the test
runner, each at one version, and holds every library those pull in at a version of its own; uv.lock records
what uv resolved from it, each library's version and the index it comes from. requirements.txt installs the
same libraries with pip instead. uv itself notices a lock that no longer matches pyproject.toml, but nothing
ties requirements.txt to either file, so a version changed on one route alone would install one build through
uv and another through pip; and a library pulled in that pyproject.toml does not name is locked at whatever
version uv finds newest, which changes the environment without anyone choosing it. These tests hold the three
files to one another.

The files are read as the installers read them: requirements.txt line by line, its comments, blank lines and
option lines skipped; pyproject.toml and uv.lock as TOML; library names compared in the normalised form the
installers use, in which PySide6 and pyside6 are one name. Nothing here imports torch or installs anything.
"""
import re
import tomllib
from pathlib import Path
from urllib.parse import unquote

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

REPO = Path(__file__).resolve().parents[1]
CUDA_INDEX = "https://download.pytorch.org/whl/cu130"
PYPI = "https://pypi.org/simple"

# pip's own rule: a # at the start of a line, or after white space, begins a comment
_COMMENT = re.compile(r"(^|\s+)#.*$")

# The platforms a requirement's marker is evaluated on, with the values an interpreter there reports.
_PLATFORMS = {
    "Windows": {"sys_platform": "win32", "platform_system": "Windows", "os_name": "nt", "platform_machine": "AMD64"},
    "Linux": {"sys_platform": "linux", "platform_system": "Linux", "os_name": "posix", "platform_machine": "x86_64"},
    "macOS": {"sys_platform": "darwin", "platform_system": "Darwin", "os_name": "posix", "platform_machine": "arm64"},
}

# The libraries torch or PySide6 pins at one exact version itself, so that the version is theirs to choose and
# none the project could name otherwise: torch's CUDA libraries and its compiler, which Linux installs as
# libraries of their own, and the parts PyPI splits PySide6 into.
_PINNED_BY_TORCH_OR_PYSIDE6 = frozenset({"triton", "pyside6-essentials", "pyside6-addons", "shiboken6"})
_TORCHS_CUDA_LIBRARIES = "nvidia-"

_TORCH_BUILDS = (("torch", "2.9.0+cu130", "2.9.0"), ("torchvision", "0.24.0+cu130", "0.24.0"))


def _requirements() -> list[Requirement]:
    """The requirement lines of requirements.txt, as pip reads them."""
    lines = (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines()
    stripped = (_COMMENT.sub("", line).strip() for line in lines)
    return [Requirement(line) for line in stripped if line and not line.startswith("-")]


def _toml(name: str) -> dict:
    return tomllib.loads((REPO / name).read_text(encoding="utf-8"))


def _named(project: dict, *, constraints: bool = False) -> list[Requirement]:
    """The libraries pyproject.toml names: PRISM's own and the test runner, and, when asked, the constraints on
    the libraries those pull in."""
    lines = [*project["project"]["dependencies"], *project["dependency-groups"]["dev"]]
    if constraints:
        lines += project["tool"]["uv"]["constraint-dependencies"]
    return [Requirement(line) for line in lines]


def _pin(requirement: Requirement) -> str:
    """The one version an exact pin names. A requirement that is not one exact pin fails the test: a range
    would let the version move without anyone choosing it."""
    specifiers = list(requirement.specifier)
    assert len(specifiers) == 1 and specifiers[0].operator == "==", f"{requirement} is not pinned to one version"
    return specifiers[0].version


def _platforms(requirement: Requirement) -> list[str]:
    """The platforms a requirement line applies on, found by evaluating its marker on each."""
    return sorted(name for name, environment in _PLATFORMS.items()
                  if requirement.marker is None or requirement.marker.evaluate(environment))


def _locked(packages: list[dict], name: str, version: str, index: str) -> dict:
    """The lock's entry for one version of a library from one index; the test fails when there is none."""
    found = [p for p in packages if canonicalize_name(p["name"]) == name and Version(p["version"]) == Version(version)
             and p["source"].get("registry") == index]
    held = [(p["version"], p["source"]) for p in packages if canonicalize_name(p["name"]) == name]
    assert len(found) == 1, f"uv.lock holds no {name} {version} from {index}; it holds {held}"
    return found[0]


def _wheel_platforms(package: dict) -> set[str]:
    """The platform tags of a locked library's wheels, read off each wheel's file name."""
    files = (unquote(wheel["url"].rsplit("/", 1)[-1]) for wheel in package.get("wheels", []))
    return {tag.platform for file in files for tag in parse_wheel_filename(file)[3]}


def test_requirements_txt_pins_the_versions_the_lock_holds():
    """Each pin in requirements.txt is a version uv.lock holds for that library, for the platforms the pin names:
    torch and torchvision are pinned twice each, PyTorch's CUDA build for Windows and Linux and the plain build
    for macOS, and each of the four lines is found, its marker evaluated on each platform."""
    held: dict[str, set[Version]] = {}
    for package in _toml("uv.lock")["package"]:
        held.setdefault(canonicalize_name(package["name"]), set()).add(Version(package["version"]))
    requirements = _requirements()
    unheld = [str(r) for r in requirements if Version(_pin(r)) not in held.get(canonicalize_name(r.name), set())]
    assert unheld == [], f"pins of requirements.txt at a version uv.lock does not hold: {unheld}"
    for name, cuda, plain in _TORCH_BUILDS:
        lines = sorted((_pin(r), _platforms(r)) for r in requirements if canonicalize_name(r.name) == name)
        assert lines == [(plain, ["macOS"]), (cuda, ["Linux", "Windows"])], (name, lines)


def test_requirements_txt_names_exactly_the_projects_libraries():
    """requirements.txt names the libraries pyproject.toml names, the test runner with them, and no other, each
    at the version pyproject.toml pins it to: a library added to the project and not to the file, or left in the
    file after the project dropped it, would give pip's environment a library more or fewer than uv's. The label
    +cu130 of torch's and torchvision's CUDA builds is set aside, since pyproject.toml pins the version and
    leaves the build to the index the library comes from."""
    project = {canonicalize_name(r.name): Version(_pin(r)) for r in _named(_toml("pyproject.toml"))}
    pinned: dict[str, set[Version]] = {}
    for r in _requirements():
        pinned.setdefault(canonicalize_name(r.name), set()).add(Version(Version(_pin(r)).public))
    assert sorted(pinned) == sorted(project), (f"in requirements.txt alone: {sorted(set(pinned) - set(project))}; "
                                               f"in pyproject.toml alone: {sorted(set(project) - set(pinned))}")
    differ = {name: (sorted(map(str, versions)), str(project[name]))
              for name, versions in pinned.items() if versions != {project[name]}}
    assert differ == {}, f"requirements.txt pins these at another version than pyproject.toml's: {differ}"


def test_every_locked_library_is_at_a_version_the_project_names():
    """Every library uv.lock holds is at a version pyproject.toml names for it, as one of PRISM's libraries, as
    the test runner or as a constraint on a library those pull in. A library the project does not name is locked
    at the newest version uv finds, so a new dependency's own libraries, or a constraint dropped, would move a
    library unseen. A version is compared as installers compare it, so torch==2.9.0 covers the CUDA build
    2.9.0+cu130 as well. Exempt are the project itself and the libraries torch or PySide6 pin at one version
    themselves."""
    project = _toml("pyproject.toml")
    wanted: dict[str, list[SpecifierSet]] = {}
    for r in _named(project, constraints=True):
        wanted.setdefault(canonicalize_name(r.name), []).append(SpecifierSet(f"=={_pin(r)}"))
    itself = canonicalize_name(project["project"]["name"])
    astray = []
    for package in _toml("uv.lock")["package"]:
        name, version = canonicalize_name(package["name"]), package["version"]
        if name == itself or name in _PINNED_BY_TORCH_OR_PYSIDE6 or name.startswith(_TORCHS_CUDA_LIBRARIES):
            continue
        if name not in wanted or not all(specifier.contains(version) for specifier in wanted[name]):
            astray.append(f"{name} {version}")
    assert astray == [], (f"libraries uv.lock holds at a version pyproject.toml does not name: {astray}. Name each "
                          "in [tool.uv].constraint-dependencies at the version wanted, then run uv lock.")


def test_torch_comes_from_the_cuda_index_except_on_macos():
    """torch and torchvision are PyTorch's CUDA builds on Windows and Linux, taken from PyTorch's CUDA 13.0 index,
    and PyPI's plain builds on macOS, which has no CUDA build. PyPI's torch for Windows is a build without CUDA
    that imports and runs just the same, so an index lost from pyproject.toml would show only when a training
    ran on the processor instead of the card. Each CUDA build has a wheel for Linux on x86_64 as well as one for
    Windows, and every wheel of the plain builds is for macOS, so that a marker in pyproject.toml's sources
    narrowing the index to Windows, which would give Linux PyPI's builds, fails here too. Nothing but these two
    is taken from that index."""
    packages = _toml("uv.lock")["package"]
    for name, cuda, plain in _TORCH_BUILDS:
        built = _locked(packages, name, cuda, CUDA_INDEX)
        assert "win_amd64" in _wheel_platforms(built), f"{name} {cuda} from {CUDA_INDEX} has no wheel for Windows"
        assert any(p.startswith("manylinux") and p.endswith("_x86_64") for p in _wheel_platforms(built)), (
            f"{name} {cuda} from {CUDA_INDEX} has no wheel for Linux on x86_64")
        mac = _locked(packages, name, plain, PYPI)
        assert any(p.startswith("macosx_") and p.endswith("_arm64") for p in _wheel_platforms(mac)), (
            f"{name} {plain} from {PYPI} has no wheel for macOS on Apple silicon")
        elsewhere = sorted(p for p in _wheel_platforms(mac) if not p.startswith("macosx_"))
        assert elsewhere == [], f"{name} {plain} from {PYPI} has wheels for platforms other than macOS: {elsewhere}"
    others = sorted({canonicalize_name(p["name"]) for p in packages if p["source"].get("registry") == CUDA_INDEX}
                    - {"torch", "torchvision"})
    assert others == [], f"libraries uv.lock takes from {CUDA_INDEX} besides torch and torchvision: {others}"


def test_the_environment_runs_on_uvs_own_python():
    """The environment is built on uv's own build of CPython 3.12.12, never on a Python found on the computer: an
    environment made on another installation's interpreter breaks when that installation is upgraded or
    removed. uv builds the environment and nothing else; this folder is not installed into it as a package. uv
    also compiles the libraries to bytecode as it installs them: without that, every process started where
    writing bytecode is off compiles the libraries again and repeats their compile-time warnings."""
    project = _toml("pyproject.toml")
    assert (REPO / ".python-version").read_text(encoding="utf-8").strip() == "3.12.12"
    assert project["project"]["requires-python"] == "==3.12.*"
    assert project["tool"]["uv"]["python-preference"] == "only-managed"
    assert project["tool"]["uv"]["package"] is False
    assert project["tool"]["uv"].get("compile-bytecode") is True, "uv does not compile the libraries at install"
