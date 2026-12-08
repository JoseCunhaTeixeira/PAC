"""PAC's tests read and write their own folders: two synthetic profiles in a temporary input
folder, runs in a temporary output folder. Set before any masw module reads them."""

import atexit
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import matplotlib
import pytest

_ROOT = Path(tempfile.mkdtemp(prefix="pac-tests-"))
# Removed when the session ends: every session writes about 120 MB there.
atexit.register(shutil.rmtree, _ROOT, ignore_errors=True)
os.environ["MASW_INPUT_DIR"] = str(_ROOT / "input")
os.environ["MASW_OUTPUT_DIR"] = str(_ROOT / "output")
# The assistant's settings popup saves there, never in PAC's own data folder.
os.environ["PAC_SETTINGS_DIR"] = str(_ROOT / "settings")
# The Silex models the petro page imports go there, never in PAC's own data folder.
os.environ["MASW_SILEX_MODELS_DIR"] = str(_ROOT / "silex_models")
(_ROOT / "input").mkdir()
(_ROOT / "output").mkdir()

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
