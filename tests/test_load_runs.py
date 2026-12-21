"""The check that old runs still load: scripts/load_runs.py."""

import importlib.util
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name: str) -> ModuleType:
    """scripts/<name>.py, loaded as a module."""
    found = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


def load_failures(roots: Sequence[Path]) -> dict[str, str]:
    return _script("load_runs").load_failures(roots)


def test_load_runs_reports_a_manifest_that_does_not_load(tmp_path: Path) -> None:
    run = tmp_path / "profile" / "20261204-004624-2666"
    run.mkdir(parents=True)
    (run / "run.json").write_text("{}")
    assert list(load_failures([tmp_path])) == [str(run)]


def test_load_runs_reads_a_windows_petrophysical_model(tmp_path: Path) -> None:
    # Read with sigpipe's own rock physics, no extra: a model that does not load is reported.
    run = tmp_path / "profile" / "20261204-004624-2666"
    window = run / "xmid_12.5"
    window.mkdir(parents=True)
    (run / "run.json").write_text("{}")
    (window / "PetroInversion_Model_0000.json").write_text("not a model\n")
    assert str(window) in load_failures([tmp_path])
