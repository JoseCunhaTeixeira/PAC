"""A run measured again, as PAC's Measure job does it (a run saved before its units' reports, or
a unit written again since): sigpipe's measure_run, each unit's report beside it, its soil
columns by the Silex model PAC's page inverted them with (bundled or imported: a run whose
model is gone fails, saying which models there are)."""

from pydantic import ValidationError

from masw.bookkeeping.locks import writing
from masw.io.paths import INPUT_DIR, FileUnreadable
from masw.io.quality.files import folder_path
from masw.io.quality.petro import model_of
from masw.io.silex_models import model_folder
from masw.runners.computing import WindowError
from sigpipe.applications.line.folder import MANIFEST_FILE
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.applications.line.measuring import measure_run
from sigpipe.io.profile_folder import profile_folder


def run_measuring(folder: str) -> list[WindowError]:
    """Run `folder` measured again; no window's error of its own (a unit sigpipe cannot measure
    is logged, left without its report). A window's file from an earlier PAC, which sigpipe does
    not read saving the line, raises FileUnreadable."""
    run_folder = folder_path(folder)
    with writing(run_folder):
        try:
            profile = RunManifest.load(run_folder / MANIFEST_FILE).profile
            model = model_of(run_folder)
            measure_run(
                run_folder,
                profile_folder(INPUT_DIR, profile.name),
                model_folder(model) if model is not None else None,
            )
        except ValidationError as exc:
            raise FileUnreadable(f"A window's {exc.title} file") from exc
    return []
