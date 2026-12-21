"""The Dispersion picking page's data: a window's picks (WindowPicks), a curve picked with the
lasso (LassoPickRequest; with a box, sigpipe's Box), the modes picked along the profile (ModeCount,
PositionPicks), and every window's curves (WindowCurves)."""

from pydantic import NonNegativeInt
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.model import Model

from pac.bookkeeping.origin import Origin
from pac.models.request import Request


class WindowPicks(Model):
    """A window's picks, beside its image: sigpipe's curves as saved, who picked each (by its
    mode: automatically, "auto", or by hand, "hand"), and where the checks' flags start: under
    min_wavelength_m (twice the smallest spacing) the aliasing zone, over max_wavelength_m
    (max_wavelength_in_window_lengths window lengths, sigpipe's reach) beyond the window's reach.
    Both along the ground, and undefined for an unknown geometry."""

    curves: list[DispersionCurve]
    picked_by: dict[int, Origin]
    min_wavelength_m: float | None
    max_wavelength_m: float | None
    max_wavelength_in_window_lengths: float


class LassoPickRequest(Request):
    """A curve picked of mode `mode` inside the lasso drawn on the image, its vertices
    (`lasso_vertices`: frequency in Hz, velocity in m/s, as sigpipe's pick_lasso takes them)."""

    lasso_vertices: list[tuple[float, float]]
    mode: NonNegativeInt


class ModeCount(Model):
    """A mode picked on the profile, and the windows holding a curve of it."""

    mode: int
    window_count: int


class WindowCurves(Model):
    """A window's middle and its curves as saved (sigpipe's), in their modes' order."""

    xmid_m: float
    curves: list[DispersionCurve]


class PositionPicks(Model):
    """A window's middle, the modes picked in it and who picked them."""

    xmid_m: float
    modes: list[int]
    picked_by: Origin | None = None  # automatically ("auto") or by hand ("hand")
