"""PAC's presets, its own choices, a file each beside this module: the processing its forms start a
line from in each mode (active.yaml, passive.yaml, passive-active.yaml), and the line a new drawing
of the Modelling page begins with (new_line.yaml, as sigpipe writes a description)."""

from pathlib import Path

from sigpipe.applications.line.modelling import LineDescription
from sigpipe.applications.line.processing import LineProcessing
from sigpipe.objects.acquisition.profile import ProcessingMode
from sigpipe.objects.model import load_yaml


def preset(mode: ProcessingMode) -> LineProcessing:
    """The processing PAC's forms start a line in `mode` from: <mode>.yaml beside this module."""
    return LineProcessing.load(Path(__file__).parent / f"{mode.value}.yaml")


def new_line() -> LineDescription:
    """The line a new drawing begins with, on the drawing (drawing.json, beside its file):
    new_line.yaml beside this module. sigpipe's description has no default that says what a
    line's data are (its ground's quality factor, its receivers, shots, records and source,
    SPECFEM2D's geometry and source): each value is PAC's choice."""
    return load_yaml(Path(__file__).parent / "new_line.yaml", LineDescription, "line description")
