"""PAC's tests read and write their own folders: two synthetic profiles in a temporary input
folder, runs in a temporary output folder, the Modelling page's drawings in a temporary folder of
their own. Set before any masw module reads them. SPECFEM2D is stood in for where a test asks
(specfem_runs: the stub's seismograms), and found nowhere where a test asks (nowhere)."""

import atexit
import os
import shutil
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path

import matplotlib
import numpy as np
import pytest

from sigpipe.algorithms.forward.waveform.fullwave import programs, runs, shots
from sigpipe.running.tasks import ProgressCallback, threaded

_ROOT = Path(tempfile.mkdtemp(prefix="pac-tests-"))
# Removed when the session ends: every session writes about 120 MB there.
atexit.register(shutil.rmtree, _ROOT, ignore_errors=True)
os.environ["MASW_INPUT_DIR"] = str(_ROOT / "input")
os.environ["MASW_OUTPUT_DIR"] = str(_ROOT / "output")
# The assistant's settings popup saves there, never in PAC's own data folder.
os.environ["PAC_SETTINGS_DIR"] = str(_ROOT / "settings")
# The Silex models the petro page imports go there, never in PAC's own data folder.
os.environ["MASW_SILEX_MODELS_DIR"] = str(_ROOT / "silex_models")
# The Modelling page's drawings go there, never in PAC's own data folder.
os.environ["MASW_DRAWINGS_DIR"] = str(_ROOT / "drawings")
(_ROOT / "input").mkdir()
(_ROOT / "output").mkdir()

from .modelling import stub_seismograms  # noqa: E402
from .synthetic import write_profiles  # noqa: E402

write_profiles(_ROOT / "input")

# The API saves figures from worker threads: never a GUI backend.
matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def no_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """The assistant's settings from the environment alone, never from a `.env` in the folder the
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
    from masw.io.paths import SILEX_MODELS_DIR

    yield SILEX_MODELS_DIR
    shutil.rmtree(SILEX_MODELS_DIR, ignore_errors=True)


@pytest.fixture
def drawings() -> Iterator[Path]:
    """The folder of the Modelling page's drawings (a scratch one, set above, made by its first
    drawing), gone again after the test, as are the lines it made into the input folder and their
    runs."""
    from masw.io.paths import DRAWINGS_DIR, INPUT_DIR, OUTPUT_DIR

    profiles = set(INPUT_DIR.iterdir())
    yield DRAWINGS_DIR
    shutil.rmtree(DRAWINGS_DIR, ignore_errors=True)
    for made in set(INPUT_DIR.iterdir()) - profiles:
        shutil.rmtree(made)
        shutil.rmtree(OUTPUT_DIR / made.name, ignore_errors=True)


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
    """The runs asked of SPECFEM2D, the stub's seismograms standing for its."""
    asked: list[runs.Run] = []

    def simulate(
        given: list[runs.Run],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,
    ) -> list[np.ndarray]:
        asked.extend(given)
        return threaded(stub_seismograms, given, workers, on_progress, stop)

    monkeypatch.setattr(shots, "simulate", simulate)
    return asked
