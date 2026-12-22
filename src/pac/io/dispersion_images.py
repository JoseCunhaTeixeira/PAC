"""A run's dispersion images and picks for the Dispersion picking page: a window's image, its
curves picked with the lasso, a box or automatically (as PACo picks) and deleted, who picked
each mode, the modes along the run and their pseudo-sections; each change recorded."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sigpipe.algorithms.dispersion.picking.box import pick_box as box
from sigpipe.algorithms.dispersion.picking.corridor import pick_corridor
from sigpipe.algorithms.dispersion.picking.lasso import pick_lasso as lasso
from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.applications.profile.folder import (
    IMAGE_FILE,
    load_image,
    set_aside,
    xmid_of,
)
from sigpipe.applications.profile.picking import (
    PseudoSections,
    load_curves,
    remove_pick,
    save_pick,
)
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionImage,
    WaveType,
    mode_name,
)
from sigpipe.objects.dispersion.picking import Box, Picking
from sigpipe.objects.dispersion.sections import PseudoSection

from pac.bookkeeping.changes import record_pick
from pac.bookkeeping.history import Method, curve_changed, profile_changed
from pac.bookkeeping.locks import writing
from pac.bookkeeping.origin import (
    Origin,
    curve_origin,
    mark_auto,
    mark_edited,
    pick_origin,
)
from pac.io.paths import FileUnreadable, run_path, window_path
from pac.io.quality.files import profile_product, run_windows
from pac.io.quality.view import xmid_text


def load_dispersion_image(folder: str, xmid_m: float) -> DispersionImage:
    """The window's dispersion image. Raises ValueError without one, FileUnreadable when its
    file does not read."""
    window = window_path(folder, xmid_m)
    if not (window / IMAGE_FILE).exists():
        raise ValueError(f"No dispersion image for folder={folder}, xmid={xmid_m}")
    try:
        return load_image(window)
    except ValidationError as exc:
        raise FileUnreadable(f"{window.name}/{IMAGE_FILE}") from exc


def window_curves(folder: str, xmid_m: float) -> tuple[DispersionCurve, ...]:
    """The window's picked curves, in their modes' order."""
    return load_curves(window_path(folder, xmid_m))


def pick_lasso(
    folder: str,
    xmid_m: float,
    lasso_vertices: Sequence[tuple[float, float]],
    mode: int,
) -> DispersionCurve:
    """The window's curve of mode `mode` picked inside the lasso of `lasso_vertices` on its
    image, in place of the one it had, its other curves kept. The curve picked."""
    image = load_dispersion_image(folder, xmid_m)
    curve = lasso(image, lasso_vertices, mode)
    window = window_path(folder, xmid_m)
    with writing(window.parent):
        aside = set_aside(window, "picking", copy=True)
        save_pick(window, image, curve)
        inputs = {
            "lasso_vertices": [
                [float(frequency_hz), float(velocity_m_per_s)]
                for frequency_hz, velocity_m_per_s in lasso_vertices
            ]
        }
        _edited(window, image.wave_type, mode, "lasso", inputs, curve, aside)
    return curve


def pick_box(folder: str, xmid_m: float, bounds: Box) -> DispersionCurve:
    """The window's curve of `bounds`' mode picked within them on its image (sigpipe's Box), in
    place of the one it had, its other curves kept; its history saying every bound. The curve
    picked."""
    image = load_dispersion_image(folder, xmid_m)
    picked = box(image, [bounds], resample_over_wavelength=True)
    # One box, one curve: sigpipe's pick_box gives None only without a box.
    (curve,) = picked.curves  # pyright: ignore[reportOptionalMemberAccess]
    window = window_path(folder, xmid_m)
    inputs = bounds.model_dump(mode="json", exclude={"mode"})
    with writing(window.parent):
        aside = set_aside(window, "picking", copy=True)
        save_pick(window, image, curve)
        _edited(window, image.wave_type, bounds.mode, "box", inputs, curve, aside)
    return curve


def delete_curve(folder: str, xmid_m: float, mode: int) -> tuple[DispersionCurve, ...]:
    """The window's curve of mode `mode` deleted. The curves it has left; raises ValueError,
    in the page's words, when it has no such curve (deleted meanwhile, by another tab say)."""
    image = load_dispersion_image(folder, xmid_m)
    window = window_path(folder, xmid_m)
    with writing(window.parent):
        if all(curve.mode != mode for curve in load_curves(window)):
            raise ValueError(f"No curve of mode {mode} at xmid {xmid_m:g} m to delete.")
        aside = set_aside(window, "picking", copy=True)
        left = remove_pick(window, image, mode)
        _edited(window, image.wave_type, mode, "delete", {}, None, aside)
    return left


def _edited(
    window: Path,
    wave_type: WaveType,
    mode: int,
    how: Method,
    inputs: Mapping[str, Any],
    curve: DispersionCurve | None,
    aside: str | None,
) -> None:
    """`window`'s curve of `wave_type` waves' mode `mode` changed by hand (`how`, with `inputs`,
    giving `curve`; None: deleted; `aside`: where its curves before were set aside): said so, what
    was made of the older curve forgotten (see pac.bookkeeping.history), the change recorded in
    its history, then the profile saved again."""
    mark_edited(window, wave_type=wave_type, mode=mode)
    later = curve_changed(window, mode)
    record_pick(window, how, mode, inputs, curve, aside, later)
    profile_changed(window.parent)


def picked_by(folder: str, xmid_m: float) -> dict[int, Origin]:
    """Who picked each of the window's curves, by its mode: automatically or by hand
    (pac.bookkeeping.origin)."""
    window = window_path(folder, xmid_m)
    return {curve.mode: curve_origin(window, curve) for curve in load_curves(window)}


def mode_counts(folder: str) -> dict[int, int]:
    """The windows holding a curve of each mode picked on the profile, by mode, in order."""
    run_folder = run_path(folder)
    counts: dict[int, int] = {}
    for unit in run_windows(folder):
        for curve in load_curves(run_folder / unit):
            counts[curve.mode] = counts.get(curve.mode, 0) + 1
    return dict(sorted(counts.items()))


def modes_by_position(folder: str) -> list[tuple[float, list[int], Origin | None]]:
    """Each window's picked modes, in order, and who picked them: automatically, or by hand."""
    run_folder = run_path(folder)
    found: list[tuple[float, list[int], Origin | None]] = []
    for unit in run_windows(folder):
        window = run_folder / unit
        curves = load_curves(window)
        found.append((xmid_of(unit), [curve.mode for curve in curves], pick_origin(window, curves)))
    return found


def get_pseudo_section(folder: str, mode: int) -> PseudoSection:
    """Mode `mode`'s pseudo-section as the profile was saved (sigpipe's PseudoSections: the modes
    picked in two windows or more)."""
    sections = profile_product(folder, PseudoSections).sections.values()
    section = next((one for one in sections if one.mode == mode), None)
    if section is None:
        raise ValueError("Needs 2 picked windows.")
    return section


class NoCurveFound(ValueError):
    """The automatic picking found no mode 0 in a window."""


def auto_pick(folder: str, xmid_m: float, picking: Picking) -> DispersionCurve:
    """The window's mode 0 picked automatically: found by sigpipe's tracker with `picking`
    (pick_modes) as PACo's workflow finds it, then picked along its corridor (`picking.corridor`
    on each side) as a lasso drawn along it picks (pick_corridor), so that it follows the image's
    own peaks as the user's lasso does (the user's ask). The window's mode 0 is replaced (the user
    asked it), its other curves stay as they are; the curve marked picked automatically, and what
    the replaced one led to forgotten (as a hand edit does). The curve saved; raises NoCurveFound
    when the tracker finds no mode 0: the window's curves stay as they are."""
    image = load_dispersion_image(folder, xmid_m)
    window = window_path(folder, xmid_m)
    run_folder = window.parent
    picked = pick_modes(image, picking)
    tracked = next((one for one in picked.curves if one.mode == 0), None) if picked else None
    if tracked is None:
        raise NoCurveFound(
            f"Auto-pick found no {mode_name(image.wave_type, 0)} at {xmid_text(xmid_m)}."
        )
    curve = pick_corridor(image, tracked, picking.corridor)
    with writing(run_folder):
        aside = set_aside(window, "picking", copy=True)
        save_pick(window, image, curve)
        mark_auto(window, wave_type=image.wave_type, modes=[curve.mode])
        inputs = {"picking": picking.model_dump(mode="json")}
        later = curve_changed(window, curve.mode)
        record_pick(window, "auto", curve.mode, inputs, curve, aside, later)
        profile_changed(run_folder)
    return curve
