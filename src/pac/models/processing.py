"""The Computing pages' data (active, passive and passive-active): the profiles they list
(ListedProfile), a mode's preset (Preset), a window a windowing makes of a profile
(WindowSummary), and a profile processed (ProcessingRequest)."""

from typing import Any, Literal

from sigpipe.applications.profile.processing import ProfileProcessing
from sigpipe.objects.model import Model

from pac.models.request import Request, WorkerCount

# Whose records a profile's are: a field profile's (the records folder's) or a synthetic one's (a
# drawing's).
type RecordKind = Literal["field", "synthetic"]


class ListedProfile(Model):
    """A profile as the processing pages list it: its `name` (its folder's, a synthetic one's
    its drawing's) and its records' kind
    (`record_kind`)."""

    name: str
    record_kind: RecordKind


class Preset(Model):
    processing: ProfileProcessing  # the mode's preset
    steps: dict[str, dict[str, Any]]  # each form step's defaults, a field without one absent
    # The high cut FilterIIR keeps when none is given, a fraction of Nyquist (sigpipe's).
    iir_max_frequency_nyquist_fraction: float


class WindowSummary(Model):
    """A window as the processing form previews it: its middle, its first and last receivers (by
    index), the shots it stacks."""

    xmid_m: float
    start_index: int
    end_index: int
    shot_count: int
    # Each shot the window stacks, its x (a passive window's: its first receiver).
    source_positions_m: list[float]


class ProcessingRequest(Request):
    """A profile processed by a profile's processing (sigpipe.applications.profile.processing: its
    mode, its windows and its steps, the one schema of PAC's forms), on `workers` processes."""

    profile: str
    processing: ProfileProcessing
    workers: WorkerCount = 1
