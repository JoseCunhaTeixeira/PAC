"""PAC's presets, its own choices, a file each beside this module: the processing its forms start a
profile from in each mode (active.yaml, passive.yaml, passive-active.yaml), and the profile a new
drawing of the Modeling app begins with (new_profile.yaml, as sigpipe writes a description); and the
wavelet each kind begins with when Modeling's Drawing page's Source panel picks it
(NEW_WAVELETS)."""

from pathlib import Path

from sigpipe.applications.profile.modeling import ProfileDescription
from sigpipe.applications.profile.processing import ProcessingMode, ProfileProcessing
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


def preset(mode: ProcessingMode) -> ProfileProcessing:
    """The processing PAC's forms start a profile in `mode` from: <mode>.yaml beside this module."""
    return ProfileProcessing.load(Path(__file__).parent / f"{mode.value}.yaml")


def new_profile() -> ProfileDescription:
    """The profile a new drawing begins with, on the drawing (drawing.json, beside its file):
    new_profile.yaml beside this module. sigpipe's description has no default that says what a
    profile's data are (its ground's quality factor, its receivers, shots, records and source,
    SPECFEM2D's geometry and source): each value is PAC's choice."""
    return load_yaml(
        Path(__file__).parent / "new_profile.yaml", ProfileDescription, "profile description"
    )
