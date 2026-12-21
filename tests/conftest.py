"""PAC's tests read and write their own folders: two field profiles (tests/synthetic.py's) in a
temporary records folder, runs in a temporary processing folder, the Modeling app's drawings in
a temporary modeling folder. Set before any pac module reads them. SPECFEM2D is stood in for
where a test asks (specfem_runs: the stub's runs, tests/modeling.py's stub_simulate), and found
nowhere where a test asks (nowhere)."""

import atexit
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest
from sigpipe.algorithms.forward.waveform.fullwave import checks, programs, runs, shots

_ROOT = Path(tempfile.mkdtemp(prefix="pac-tests-"))
# Removed when the session ends: every session writes about 120 MB there.
atexit.register(shutil.rmtree, _ROOT, ignore_errors=True)
os.environ["PAC_RECORDS_DIR"] = str(_ROOT / "records")
os.environ["PAC_PROCESSING_DIR"] = str(_ROOT / "processing")
# The agent's settings popup saves there, never in PAC's own data folder.
os.environ["PAC_SETTINGS_DIR"] = str(_ROOT / "settings")
# The Silex models the petro page imports go there, never in PAC's own data folder.
os.environ["PAC_SILEX_MODELS_DIR"] = str(_ROOT / "silex_models")
# The Modeling app's drawings go there, never in PAC's own data folder.
os.environ["PAC_MODELING_DIR"] = str(_ROOT / "modeling")
(_ROOT / "records").mkdir()
(_ROOT / "processing").mkdir()

from .modeling import stub_simulate, stub_time_runs  # noqa: E402
from .synthetic import write_profiles  # noqa: E402

write_profiles(_ROOT / "records")

# The API saves figures from worker threads: never a GUI backend.
matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def no_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """The agent's settings from the environment alone, never from a `.env` in the folder the
    tests run from: a developer's own (their model, its context) would make the tests pass where
    CI, which has none, fails."""
    from paco.llm.settings import ModelSettings
    from paco.settings import Settings

    for settings in (ModelSettings, Settings):
        monkeypatch.setitem(settings.model_config, "env_file", None)


@pytest.fixture
def imported_models() -> Iterator[Path]:
    """The folder the petro page imports Silex models into (a scratch one, set above), empty again
    after the test."""
    from pac.io.paths import SILEX_MODELS_DIR

    yield SILEX_MODELS_DIR
    shutil.rmtree(SILEX_MODELS_DIR, ignore_errors=True)


@pytest.fixture
def modeling_folder() -> Iterator[Path]:
    """The modeling folder, the Modeling app's drawings (a scratch one, set above, made by its
    first drawing), gone again after the test with the records its drawings modeled, as are their
    runs."""
    from pac.io.paths import MODELING_DIR, PROCESSING_DIR

    yield MODELING_DIR
    for drawing in MODELING_DIR.iterdir() if MODELING_DIR.is_dir() else ():
        shutil.rmtree(PROCESSING_DIR / drawing.name, ignore_errors=True)
    shutil.rmtree(MODELING_DIR, ignore_errors=True)


@pytest.fixture
def nowhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No SPECFEM2D anywhere: the variable unset, the install folder missing, an empty PATH;
    tmp_path itself."""
    monkeypatch.delenv(programs.VARIABLE, raising=False)
    monkeypatch.setattr(programs, "INSTALL_FOLDER", tmp_path / "installed")
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    return tmp_path


@pytest.fixture
def specfem_runs(monkeypatch: pytest.MonkeyPatch) -> list[runs.Run]:
    """The runs asked of SPECFEM2D, the stub modeling them in its place (stub_simulate), and a
    modeling's trials the stub's (stub_time_runs)."""
    asked: list[runs.Run] = []

    def simulate(given: list[runs.Run], *args: Any, **kwargs: Any) -> list[np.ndarray]:  # noqa: ANN401
        asked.extend(given)
        return stub_simulate(given, *args, **kwargs)

    monkeypatch.setattr(shots, "simulate", simulate)
    monkeypatch.setattr(checks, "time_runs", stub_time_runs)
    return asked
