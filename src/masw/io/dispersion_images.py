import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from masw.bookkeeping.changes import record_pick
from masw.bookkeeping.history import curve_changed, line_changed
from masw.bookkeeping.locks import writing
from masw.bookkeeping.origin import (
    Origin,
    agent_picks,
    hand_modes,
    mark_auto,
    mark_edited,
    mode_origin,
    pick_origin,
)
from masw.io.folders import get_xmid_folders
from masw.io.paths import FileUnreadable, processing_folder
from masw.io.quality.files import line_product
from sigpipe.algorithms.dispersion.picking.box import pick_box as box
from sigpipe.algorithms.dispersion.picking.lasso import pick_lasso as lasso
from sigpipe.algorithms.dispersion.picking.line import mode_curves
from sigpipe.applications.line.folder import IMAGE_FILE, load_image, set_aside
from sigpipe.applications.line.picking import (
    PseudoSections,
    anchor_curves,
    label_run,
    labels_said,
    load_curves,
    remove_pick,
    save_modes,
    save_pick,
)
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage, WaveType
from sigpipe.objects.dispersion.picking import LineRules, Picking
from sigpipe.objects.dispersion.sections import PseudoSection


def xmid_folder(folder: str, xmid_m: float) -> Path:
    return processing_folder(folder) / f"xmid_{xmid_m:.2f}"


def load_dispersion_image(folder: str, xmid_m: float) -> DispersionImage:
    """The window's dispersion image. Raises ValueError without one, FileUnreadable when its
    file does not read."""
    window = xmid_folder(folder, xmid_m)
    if not (window / IMAGE_FILE).exists():
        raise ValueError(f"No dispersion image for folder={folder}, xmid={xmid_m}")
    try:
        return load_image(window)
    except ValidationError as exc:
        raise FileUnreadable(f"{window.name}/{IMAGE_FILE}") from exc


def window_curves(folder: str, xmid_m: float) -> tuple[DispersionCurve, ...]:
    """The window's picked curves, in their modes' order."""
    return load_curves(xmid_folder(folder, xmid_m))


def pick_lasso(
    folder: str,
    xmid_m: float,
    polygon: Sequence[tuple[float, float]],
    mode: int,
) -> DispersionCurve:
    """The window's curve of mode `mode` picked inside `polygon` on its image, in place of the
    one it had, its other curves kept. The curve picked."""
    image = load_dispersion_image(folder, xmid_m)
    curve = lasso(image, polygon, mode)
    window = xmid_folder(folder, xmid_m)
    with writing(processing_folder(folder)):
        aside = set_aside(window, "picking", copy=True)
        save_pick(window, image, curve)
        inputs = {
            "polygon": [
                [float(frequency_hz), float(velocity_m_per_s)]
                for frequency_hz, velocity_m_per_s in polygon
            ]
        }
        _edited(window, image.wave_type, mode, "lasso", inputs, curve, aside)
    return curve


def pick_box(
    folder: str,
    xmid_m: float,
    min_frequency_hz: float | None,
    max_frequency_hz: float | None,
    min_velocity_m_per_s: float | None,
    max_velocity_m_per_s: float | None,
    min_wavelength_m: float | None,
    max_wavelength_m: float | None,
    mode: int,
) -> DispersionCurve:
    """The window's curve of mode `mode` picked within a box on its image (bounds of frequency,
    velocity and wavelength, None for none), in place of the one it had, its other curves kept.
    The curve picked."""
    image = load_dispersion_image(folder, xmid_m)
    picked = box(
        image,
        modes=[mode],
        min_frequencies_hz=[min_frequency_hz],
        max_frequencies_hz=[max_frequency_hz],
        min_velocities_m_per_s=[min_velocity_m_per_s],
        max_velocities_m_per_s=[max_velocity_m_per_s],
        min_wavelengths_m=[min_wavelength_m],
        max_wavelengths_m=[max_wavelength_m],
        resample_over_wavelength=True,
    )
    # One mode, one curve: sigpipe's pick_box gives None only without a mode.
    (curve,) = picked.curves  # pyright: ignore[reportOptionalMemberAccess]
    window = xmid_folder(folder, xmid_m)
    inputs = {
        "min_frequency_hz": min_frequency_hz,
        "max_frequency_hz": max_frequency_hz,
        "min_velocity_m_per_s": min_velocity_m_per_s,
        "max_velocity_m_per_s": max_velocity_m_per_s,
        "min_wavelength_m": min_wavelength_m,
        "max_wavelength_m": max_wavelength_m,
    }
    with writing(processing_folder(folder)):
        aside = set_aside(window, "picking", copy=True)
        save_pick(window, image, curve)
        _edited(window, image.wave_type, mode, "box", inputs, curve, aside)
    return curve


def delete_curve(folder: str, xmid_m: float, mode: int) -> tuple[DispersionCurve, ...]:
    """The window's curve of mode `mode` deleted. The curves it has left; raises ValueError
    when it has no such curve."""
    image = load_dispersion_image(folder, xmid_m)
    window = xmid_folder(folder, xmid_m)
    with writing(processing_folder(folder)):
        aside = set_aside(window, "picking", copy=True)
        try:
            left = remove_pick(window, image, mode)
        except ValueError:
            if aside is not None:  # no such curve: nothing replaced, nothing to keep
                shutil.rmtree(window / aside)
            raise
        _edited(window, image.wave_type, mode, "delete", {}, None, aside)
    return left


def _edited(
    window: Path,
    wave_type: WaveType,
    mode: int,
    how: str,
    inputs: Mapping[str, Any],
    curve: DispersionCurve | None,
    aside: str | None,
) -> None:
    """`window`'s curve of `wave_type` waves' mode `mode` changed by hand (`how`, with `inputs`,
    giving `curve`; None: deleted; `aside`: where its curves before were set aside): said so, what
    was made of the older curve forgotten (see masw.bookkeeping.history), the change recorded in
    its history, then the line saved again."""
    mark_edited(window, wave_type=wave_type, mode=mode)
    later = curve_changed(window, mode)
    record_pick(window, how, mode, inputs, curve, aside, later)
    line_changed(window.parent)


def picked_by(folder: str, xmid_m: float) -> dict[int, Origin]:
    """Who picked each of the window's curves, by its mode: automatically or by hand
    (masw.bookkeeping.origin)."""
    window = xmid_folder(folder, xmid_m)
    agent = agent_picks(window.parent)
    return {curve.mode: mode_origin(window, curve, agent) for curve in load_curves(window)}


def mode_counts(folder: str) -> dict[int, int]:
    """The windows holding a curve of each mode picked on the line, by mode, in order."""
    counts: dict[int, int] = {}
    for xmid_m in get_xmid_folders(folder):
        for curve in load_curves(xmid_folder(folder, xmid_m)):
            counts[curve.mode] = counts.get(curve.mode, 0) + 1
    return dict(sorted(counts.items()))


def modes_by_position(folder: str) -> list[tuple[float, list[int], Origin | None]]:
    """Each window's picked modes, in order, and who picked them: automatically, or by hand."""
    found: list[tuple[float, list[int], Origin | None]] = []
    agent = agent_picks(processing_folder(folder))
    for xmid_m in get_xmid_folders(folder):
        window = xmid_folder(folder, xmid_m)
        curves = load_curves(window)
        found.append((xmid_m, [curve.mode for curve in curves], pick_origin(window, curves, agent)))
    return found


def get_pseudo_section(folder: str, mode: int) -> PseudoSection:
    """Mode `mode`'s pseudo-section as the line was saved (sigpipe's PseudoSections: the modes
    picked in two windows or more)."""
    sections = line_product(folder, PseudoSections).sections.values()
    section = next((one for one in sections if one.mode == mode), None)
    if section is None:
        raise ValueError("Needs 2 picked windows.")
    return section


class NoCurveFound(ValueError):
    """The automatic picking found no ridge to follow in a window."""


def auto_pick(folder: str, xmid_m: float) -> tuple[DispersionCurve, ...]:
    """The window's modes picked automatically, as PACo's workflow picks its mode 0: the run's
    windows labelled together (sigpipe.applications.line.picking: mode 0, mode 1, mode 2 where the
    images hold them, read from the neighbouring images too), the curves a person picked in the
    others the labels' anchors. The window's mode 0 is replaced when the labels give it one (the
    user asked it); its other curves a person picked stay as they are; each automatic curve's mode
    marked picked automatically, and what each replaced curve led to forgotten (as a hand edit
    does). The curves saved; raises NoCurveFound when the labels give the window no curve: its
    curves stay as they are."""
    image = load_dispersion_image(folder, xmid_m)  # the window's image, readable
    window = xmid_folder(folder, xmid_m)
    run_folder = processing_folder(folder)
    folders = [
        xmid_folder(folder, one)
        for one in get_xmid_folders(folder)
        if (xmid_folder(folder, one) / IMAGE_FILE).exists()
    ]
    anchors = {one.name: anchor_curves(one, hand_modes(one)) for one in folders}
    hand = set(anchors[window.name])
    # The window's own mode 0 is asked again: no anchor of the labels.
    anchors[window.name] = {n: curve for n, curve in anchors[window.name].items() if n != 0}
    labels = label_run(folders, LineRules(), anchors)
    curves = mode_curves(load_image(window), labels[window.name], Picking().wavelength_step_m)
    if not curves:
        raise NoCurveFound(f"The automatic picking found no mode at xmid {xmid_m:g} m.")
    if any(curve.mode == 0 for curve in curves):
        hand.discard(0)
    with writing(run_folder):
        aside = set_aside(window, "picking", copy=True)
        saved = save_modes(window, curves, hand)
        if saved:
            mark_auto(window, wave_type=image.wave_type, modes=saved)
        rules = {
            "modes": LineRules().model_dump(mode="json"),
            "labels": labels_said(labels[window.name], wave_type=image.wave_type),
        }
        for mode in saved:
            later = curve_changed(window, mode)
            curve = next(one for one in curves if one.mode == mode)
            record_pick(window, "auto", mode, rules, curve, aside, later)
        if saved:
            line_changed(run_folder)
    return tuple(curve for curve in curves if curve.mode in saved)
