"""A run measured again, as PAC's Measure job does it (a run saved before its units' reports, or
a unit written again since): sigpipe's measure_run, each unit's report beside it, its soil
columns by the Silex model PAC's page inverted them with."""

from pydantic import ValidationError

from masw.io.history import writing
from masw.io.paths import FileUnreadable, workspace
from masw.io.quality.files import folder_path
from masw.io.quality.petro import model_of
from masw.runners.computing import WindowError
from sigpipe.runs.measuring import measure_run


def run_measuring(folder: str) -> list[WindowError]:
    """Run `folder` measured again; no window's error of its own (a unit sigpipe cannot measure
    is logged, left without its report). A window's file from an earlier PAC, which sigpipe does
    not read saving the line, raises FileUnreadable."""
    run_folder = folder_path(folder)
    with writing(run_folder):
        try:
            measure_run(run_folder, workspace(), model_of(run_folder))
        except ValidationError as exc:
            raise FileUnreadable(f"A window's {exc.title} file") from exc
    return []
