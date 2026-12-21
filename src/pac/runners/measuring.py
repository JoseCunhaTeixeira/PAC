"""A run measured again, as PAC's Measure job does it (a run saved before its units' reports, or
a unit written again since): sigpipe's measure_run, each unit's report beside it, its soil
columns by the Silex model PAC's page inverted them with (bundled or imported: a run whose
model is gone fails, saying which models there are)."""

from pydantic import ValidationError
from sigpipe.applications.profile.measuring import measure_run

from pac.bookkeeping.locks import writing
from pac.io.paths import FileUnreadable, run_path
from pac.io.profiles import profile_folder
from pac.io.quality.files import run_manifest
from pac.io.quality.petro import model_of
from pac.io.silex_models import model_folder
from pac.models.jobs import WindowError


def run_measuring(folder: str) -> list[WindowError]:
    """Run `folder` measured again; no window's error of its own (a unit sigpipe cannot measure
    is logged, left without its report). A file from an earlier PAC (the run's manifest, or a
    window's, which sigpipe does not read saving the profile) raises FileUnreadable."""
    run_folder = run_path(folder)
    with writing(run_folder):
        try:
            profile = run_manifest(folder).profile
            model = model_of(run_folder)
            measure_run(
                run_folder,
                profile_folder(profile.name),
                model_folder(model) if model is not None else None,
            )
        except ValidationError as exc:
            raise FileUnreadable(f"A window's {exc.title} file") from exc
    return []
