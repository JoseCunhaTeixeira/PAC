"""PAC's presets, its own choices, a file each beside this module: the processing its forms start a
line from in each mode (active.yaml, passive.yaml, passive-active.yaml), and the line a new drawing
of the Modeling page begins with (new_line.yaml, as sigpipe writes a description); and the wavelet
each kind begins with when the Modeling page's Source panel picks it (NEW_WAVELETS)."""

from pathlib import Path

from sigpipe.applications.line.modeling import LineDescription
from sigpipe.applications.line.processing import LineProcessing
from sigpipe.objects.acquisition.profile import ProcessingMode
from sigpipe.objects.forward.wavelet import BandWavelet, Klauder, Ormsby, Ricker, Sinusoid
from sigpipe.objects.model import load_yaml

# Each kind of wavelet as the Source panel begins it (a file's is the file given): sigpipe requires
# a wavelet's band, PAC's the one sigpipe's defaults were; durations and cycles sigpipe's.
NEW_WAVELETS = (
    BandWavelet(min_frequency_hz=4.0, max_frequency_hz=80.0),
    Ricker(peak_frequency_hz=30.0),
    Sinusoid(frequency_hz=30.0),
    Ormsby(
        rise_start_frequency_hz=4.0,
        rise_end_frequency_hz=8.0,
        fall_start_frequency_hz=60.0,
        fall_end_frequency_hz=80.0,
    ),
    Klauder(start_frequency_hz=4.0, end_frequency_hz=80.0),
)


def preset(mode: ProcessingMode) -> LineProcessing:
    """The processing PAC's forms start a line in `mode` from: <mode>.yaml beside this module."""
    return LineProcessing.load(Path(__file__).parent / f"{mode.value}.yaml")


def new_line() -> LineDescription:
    """The line a new drawing begins with, on the drawing (drawing.json, beside its file):
    new_line.yaml beside this module. sigpipe's description has no default that says what a
    line's data are (its ground's quality factor, its receivers, shots, records and source,
    SPECFEM2D's geometry and source): each value is PAC's choice."""
    return load_yaml(Path(__file__).parent / "new_line.yaml", LineDescription, "line description")
