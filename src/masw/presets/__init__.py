"""PAC's presets, its own choices: the processing its forms start a line from in each mode, a
file a mode (active.yaml, passive.yaml, passive-active.yaml) beside this module."""

from pathlib import Path

from sigpipe.applications.line.processing import LineProcessing
from sigpipe.objects.acquisition.profile import ProcessingMode


def preset(mode: ProcessingMode) -> LineProcessing:
    """The processing PAC's forms start a line in `mode` from: <mode>.yaml beside this module."""
    return LineProcessing.load(Path(__file__).parent / f"{mode.value}.yaml")
