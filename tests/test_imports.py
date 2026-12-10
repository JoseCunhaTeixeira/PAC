"""PAC's imports: its key modules import cleanly (a sigpipe path renamed shows at collection, not
at the API), what PAC and its tests import is what pyproject.toml declares, and PAC chooses the
device keras runs sigpipe's Silex model on before keras is first imported."""

import ast
import importlib
import importlib.metadata
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import pac

MODULES = [
    "pac.io.inversion",
    "pac.io.profiles",
    "pac.io.dispersion_images",
    "pac.io.drawings",
    "pac.io.petro_inversion",
    "pac.runners.computing",
    "pac.runners.inversion",
    "pac.runners.modeling",
    "pac.views",
]
SOURCE = Path(pac.__file__).parent
ROOT = SOURCE.parents[1]
PYPROJECT = ROOT / "pyproject.toml"
# Declared, not imported: torch, for its CPU build (tool.uv.sources).
BUILD_ONLY = {"torch"}
# Imported by the tests, declared by PACo: the types of PACo's model interface (its providers'
# clients are PACo's).
PACOS = {"openai"}


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name: str) -> None:
    importlib.import_module(module_name)


def _named(requirement: str) -> str:
    """A requirement's distribution, as PEP 503 normalizes its name."""
    match = re.match(r"[A-Za-z0-9._-]+", requirement)
    assert match is not None, requirement
    return re.sub(r"[-_.]+", "-", match.group()).lower()


def imported(folder: Path) -> set[str]:
    """The distributions of what `folder`'s modules import, the standard library and PAC aside."""
    modules: set[str] = set()
    for path in folder.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules.add(node.module.split(".")[0])
    distributions = importlib.metadata.packages_distributions()
    return {
        _named(name)
        for module in modules - set(sys.stdlib_module_names) - {"pac", "tests"}
        for name in distributions[module]
    }


def test_pac_declares_what_it_imports_and_its_tests_what_they_import_beside() -> None:
    declared = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    runtime = {_named(one) for one in declared["project"]["dependencies"]}
    dev = {_named(one) for one in declared["dependency-groups"]["dev"]}

    assert imported(SOURCE) == runtime - BUILD_ONLY
    assert imported(ROOT / "tests") - runtime - PACOS <= dev


@pytest.mark.parametrize(
    "way_in",
    ["import pac.api.main", f"runpy.run_path({str(ROOT / 'scripts' / 'load_runs.py')!r})"],
    ids=["its API and its jobs", "a script"],
)
def test_pac_runs_silex_on_the_cpu_though_torch_finds_a_gpu(way_in: str) -> None:
    # A fresh interpreter, as keras reads its device once, at its first import: PAC's way in, torch
    # finding a GPU, then sigpipe's Silex (keras) imported as a petrophysical inversion imports it;
    # and a process started as PAC's jobs start their workers, told the same device.
    code = "\n".join(
        [
            "import os",
            "import runpy",
            "from concurrent.futures import ProcessPoolExecutor",
            "import torch",
            "torch.cuda.is_available = lambda: True",
            way_in,
            "import sigpipe.algorithms.inversion.dispersion.petro.silex",
            "from keras.src.backend.torch.core import get_device",
            "with ProcessPoolExecutor(1) as workers:",
            "    worker = workers.submit(os.getenv, 'KERAS_TORCH_DEVICE').result()",
            "print(get_device(), worker)",
        ]
    )
    environment = {
        name: value for name, value in os.environ.items() if name != "KERAS_TORCH_DEVICE"
    }

    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=environment, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-2:] == ["cpu", "cpu"]
