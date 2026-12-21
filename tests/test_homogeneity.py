"""PAC is homogeneous, as sigpipe is: one kind of data class, sigpipe's Model (Request for a
request's body; no dataclass, no other pydantic BaseModel, no NamedTuple), each in pac/models by
the page that reads it, named as the front end names it (no Out, In or Answer); a record of a
run's file is a stated exception, kept with the file it is read from and written to (as sigpipe's
RunManifest is); and sigpipe's facts written once, in sigpipe (a run's files and folders named by
its layout, never again by PAC), those a file that cannot import them copies kept equal to
sigpipe's (the CUDA images PAC's GPU image is built on)."""

import ast
import re
from pathlib import Path

import yaml
from sigpipe.algorithms.forward.waveform.fullwave.installing import (
    CUDA_BUILD_BASE,
    CUDA_RUN_BASE,
)
from sigpipe.applications.profile import folder
from sigpipe.applications.profile.folder import (
    ERROR_LOG_FILE,
    RUN_FIGURE_PREFIXES,
    STAGE_FILES,
    WINDOW_FIGURE_PREFIXES,
    WINDOW_FILE,
)
from sigpipe.applications.profile.manifest import MANIFEST_FILE

import pac

SOURCE = Path(pac.__file__).parent
# The compose file that builds PAC's image for NVIDIA's GPUs: sigpipe's CUDA images, copied.
CUDA_COMPOSE = SOURCE.parents[1] / "docker-compose.cuda.yml"
# A run's layout as sigpipe names it: its manifest's and a window's files, a unit's failure, a
# window's folder, the files each stage writes in it, the figures' prefixes.
RUN_FILES = re.compile(
    rf"\b(?:{'|'.join(map(re.escape, (MANIFEST_FILE, WINDOW_FILE, ERROR_LOG_FILE)))})\b"
)
WINDOW_FOLDER = "xmid_"
STAGE_PATTERNS = {
    pattern for patterns in STAGE_FILES.values() for pattern in patterns if "*" in pattern
}
FIGURE_PREFIXES = {*RUN_FIGURE_PREFIXES, *WINDOW_FIGURE_PREFIXES}


# The bases of PAC's data classes: sigpipe's, and a request's body.
DATA_BASES = {"Model", "Request"}
OTHER_KINDS = {
    "BaseModel": "a BaseModel",
    "pydantic.BaseModel": "a BaseModel",
    "NamedTuple": "a NamedTuple",
    "typing.NamedTuple": "a NamedTuple",
}
# What an answer's name says of the route rather than of what it holds.
ROUTE_WORDS = ("Out", "In", "Answer")
# The records of a run's files, by module and name, kept with their file: a window's history.
FILE_RECORDS = {"bookkeeping/history.py:Change"}


def _classes() -> list[tuple[str, ast.ClassDef]]:
    """Every class of PAC's package, by its module's path in it."""
    return [
        (path.relative_to(SOURCE).as_posix(), node)
        for path in sorted(SOURCE.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ClassDef)
    ]


def _data_classes() -> list[tuple[str, ast.ClassDef]]:
    """PAC's data classes: those on DATA_BASES, or on one of them."""
    classes = _classes()
    names = set(DATA_BASES)
    while (
        grown := {
            node.name for _, node in classes if {ast.unparse(one) for one in node.bases} & names
        }
        - names
    ):
        names |= grown
    return [(module, node) for module, node in classes if node.name in names - DATA_BASES]


def test_one_kind_of_data_class() -> None:
    found: list[str] = []
    for module, node in _classes():
        decorators = {ast.unparse(one).split("(")[0] for one in node.decorator_list}
        if decorators & {"dataclass", "dataclasses.dataclass"}:
            found.append(f"{module}:{node.lineno} {node.name}, a dataclass")
        found += [
            f"{module}:{node.lineno} {node.name}, {OTHER_KINDS[base]}"
            for base in (ast.unparse(one) for one in node.bases)
            if base in OTHER_KINDS
        ]
    assert found == []


def test_the_data_classes_are_in_the_models_by_page_named_for_what_they_hold() -> None:
    data = _data_classes()
    assert data, "no data class found: the rule reads nothing"
    outside = [
        f"{module}:{node.name}"
        for module, node in data
        if not module.startswith("models/") and f"{module}:{node.name}" not in FILE_RECORDS
    ]
    named = [f"{module}:{node.name}" for module, node in data if node.name.endswith(ROUTE_WORDS)]
    assert outside == [] and named == []


def _texts(path: Path) -> list[tuple[int, str]]:
    """The strings module `path`'s code writes (an f-string's text between its values), its
    docstrings left out."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


def run_layout_copies(source: Path) -> list[str]:
    """Where the modules of `source` write a name of a run's layout themselves."""
    return [
        f"{path.relative_to(source).as_posix()}:{line} {text!r}"
        for path in sorted(source.rglob("*.py"))
        for line, text in _texts(path)
        if text.startswith(WINDOW_FOLDER)
        or RUN_FILES.search(text)
        or text in STAGE_PATTERNS | FIGURE_PREFIXES
    ]


def test_a_runs_layout_is_named_by_sigpipe_alone() -> None:
    # sigpipe's window_folder, MANIFEST_FILE, WINDOW_FILE, ERROR_LOG_FILE, STAGE_FILES and the
    # figures' prefixes: a file renamed there leaves no page reading nothing.
    assert run_layout_copies(SOURCE) == []


def test_a_runs_lock_and_a_windows_margin_are_sigpipes_never_written_again() -> None:
    # The run's lock, its runner and a window's middle's margin, as sigpipe's profile application
    # names them: imported where PAC needs them, never written again with their value.
    sigpipes = {"RUN_LOCK", "RUNNER", "XMID_MARGIN_M"}
    assert sigpipes <= set(vars(folder))
    written = [
        f"{path.relative_to(SOURCE).as_posix()}:{node.lineno} {name}"
        for path in sorted(SOURCE.rglob("*.py"))
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign | ast.AnnAssign)
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name) and (name := target.id) in sigpipes
    ]
    assert written == []


def test_the_gpu_image_is_built_on_sigpipes_cuda_images() -> None:
    backend = yaml.safe_load(CUDA_COMPOSE.read_text(encoding="utf-8"))["services"]["backend"]
    built_on = backend["build"]["args"]
    assert (built_on["BUILD_BASE"], built_on["RUN_BASE"]) == (CUDA_BUILD_BASE, CUDA_RUN_BASE)
