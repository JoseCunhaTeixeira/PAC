import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from masw.io.changes import record_pick
from masw.io.folders import get_xmid_folders
from masw.io.history import curve_changed, writing
from masw.io.paths import output_folder
from masw.io.pick_origin import agent_picks, mode_origin, pick_origin
from masw.io.quality.files import line_product
from sigpipe.algorithms.picking.dispersion.curve import pick_curves
from sigpipe.algorithms.picking.dispersion.lasso import pick_lasso as lasso
from sigpipe.algorithms.picking.dispersion.lines import LineRules
from sigpipe.algorithms.picking.dispersion.tracking import PickingParameters
from sigpipe.dataio.dispersion.modes import (
    WAVE,
    hand_curves,
    label_run,
    labels_said,
    mode_curves,
    save_modes,
)
from sigpipe.dataio.dispersion.picks import (
    PseudoSections,
    load_curves,
    remove_pick,
    save_pick,
)
from sigpipe.dataio.run import load_image
from sigpipe.dataio.run.finding import IMAGE_FILE
from sigpipe.dataio.run.history import set_aside
from sigpipe.dataio.run.origin import Origin, mark_edited
from sigpipe.objects.dispersion import DispersionCurve, DispersionImage, Mode, PseudoSection


def xmid_folder(folder: str, xmid: float) -> Path:
    return output_folder(folder) / f"xmid_{xmid:.2f}"


class ImageUnreadable(ValueError):
    """A window's dispersion image whose file does not read: a run from an earlier PAC, which
    upgrade_runs.py converts."""


def load_dispersion_image(folder: str, xmid: float) -> DispersionImage:
    """The window's dispersion image. Raises ValueError without one, ImageUnreadable when its
    file does not read."""
    window = xmid_folder(folder, xmid)
    if not (window / IMAGE_FILE).exists():
        raise ValueError(f"No dispersion image for folder={folder}, xmid={xmid}")
    try:
        return load_image(window)
    except ValidationError as exc:
        raise ImageUnreadable(
            f"{window.name}/{IMAGE_FILE} does not read: a run from an earlier PAC, which "
            "upgrade_runs.py converts"
        ) from exc


def window_curves(folder: str, xmid: float) -> tuple[DispersionCurve, ...]:
    """The window's picked curves, in their modes' order."""
    return load_curves(xmid_folder(folder, xmid))


def pick_lasso(
    folder: str,
    xmid: float,
    polygon: Sequence[tuple[float, float]],
    label: str,
) -> DispersionCurve:
    """The window's curve of mode `label` picked inside `polygon` on its image, in place of the
    one it had, its other curves kept. The curve picked."""
    image = load_dispersion_image(folder, xmid)
    mode = Mode.from_label(label)
    curve = lasso(image, polygon, mode)
    window = xmid_folder(folder, xmid)
    with writing(output_folder(folder)):
        aside = set_aside(window, "picking", copy=True)
        save_pick(window, image, curve)
        inputs = {"polygon": [[float(f), float(v)] for f, v in polygon]}
        _edited(window, mode, "lasso", inputs, curve, aside)
    return curve


def pick_box(
    folder: str,
    xmid: float,
    fmin: float | None,
    fmax: float | None,
    vmin: float | None,
    vmax: float | None,
    lbdmin: float | None,
    lbdmax: float | None,
    label: str,
) -> DispersionCurve:
    """The window's curve of mode `label` picked within a box on its image (bounds of frequency,
    velocity and wavelength, None for none), in place of the one it had, its other curves kept.
    The curve picked."""
    image = load_dispersion_image(folder, xmid)
    mode = Mode.from_label(label)
    picked = pick_curves(
        image,
        fmins=[fmin],
        fmaxs=[fmax],
        vmins=[vmin],
        vmaxs=[vmax],
        lbdmins=[lbdmin],
        lbdmaxs=[lbdmax],
        labels=[mode.wave],
        modes=[mode.number],
        resample_over_wavelength=True,
    )
    # One label, one curve: pick_curves gives None only without a label.
    (curve,) = picked.curves  # pyright: ignore[reportOptionalMemberAccess]
    window = xmid_folder(folder, xmid)
    box = {
        "fmin": fmin,
        "fmax": fmax,
        "vmin": vmin,
        "vmax": vmax,
        "lbdmin": lbdmin,
        "lbdmax": lbdmax,
    }
    with writing(output_folder(folder)):
        aside = set_aside(window, "picking", copy=True)
        save_pick(window, image, curve)
        _edited(window, mode, "box", box, curve, aside)
    return curve


def delete_curve(folder: str, xmid: float, label: str) -> tuple[DispersionCurve, ...]:
    """The window's curve of mode `label` deleted. The curves it has left; raises ValueError
    when it has no such curve."""
    image = load_dispersion_image(folder, xmid)
    mode = Mode.from_label(label)
    window = xmid_folder(folder, xmid)
    with writing(output_folder(folder)):
        aside = set_aside(window, "picking", copy=True)
        try:
            left = remove_pick(window, image, mode)
        except ValueError:
            if aside is not None:  # no such curve: nothing replaced, nothing to keep
                shutil.rmtree(window / aside)
            raise
        _edited(window, mode, "delete", {}, None, aside)
    return left


def _edited(
    window: Path,
    mode: Mode,
    how: str,
    inputs: Mapping[str, Any],
    curve: DispersionCurve | None,
    aside: str | None,
) -> None:
    """`window`'s curve of `mode` changed by hand (`how`, with `inputs`, giving `curve`; None:
    deleted; `aside`: where its curves before were set aside): said so, what was made of the
    older curve forgotten (see masw.io.history), and the change recorded in its history."""
    mark_edited(window, mode)
    later = curve_changed(window, mode)
    record_pick(window, how, mode, inputs, curve, aside, later)


def picked_by(folder: str, xmid: float) -> dict[str, Origin]:
    """Who picked each of the window's curves, by its mode's label: automatically or by hand
    (masw.io.pick_origin)."""
    window = xmid_folder(folder, xmid)
    agent = agent_picks(window.parent)
    return {
        curve.mode.label: mode_origin(window, curve.mode, agent) for curve in load_curves(window)
    }


def list_labels(folder: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for xmid in get_xmid_folders(folder):
        for curve in load_curves(xmid_folder(folder, xmid)):
            counts[curve.mode.label] = counts.get(curve.mode.label, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: Mode.from_label(item[0])))


def list_labels_by_position(folder: str) -> list[tuple[float, list[str], Origin | None]]:
    """Each window's picked labels, and who picked them: automatically, or by hand."""
    found: list[tuple[float, list[str], Origin | None]] = []
    agent = agent_picks(output_folder(folder))
    for xmid in get_xmid_folders(folder):
        window = xmid_folder(folder, xmid)
        labels = sorted((curve.mode.label for curve in load_curves(window)), key=Mode.from_label)
        modes = [Mode.from_label(one) for one in labels]
        found.append((xmid, labels, pick_origin(window, modes, agent)))
    return found


def get_pseudo_section(folder: str, label: str) -> PseudoSection:
    """Mode `label`'s pseudo-section as the line was saved (sigpipe's PseudoSections: the modes
    picked in two windows or more)."""
    section = line_product(folder, PseudoSections).sections.get(label)
    if section is None:
        raise ValueError("Needs 2 picked windows.")
    return section


class NoCurveFound(ValueError):
    """The automatic picking found no ridge to follow in a window."""


def auto_pick(folder: str, xmid: float) -> tuple[DispersionCurve, ...]:
    """The window's modes picked automatically, as PACo picks them: the run's windows labelled
    together (sigpipe.dataio.dispersion.modes: M0, M1, M2 where the images hold them, read from the
    neighbouring images too), the curves a person picked in the others the labels' anchors. The
    window's M0 is replaced when the labels give it one (the user asked it); its other curves a
    person picked stay as they are; each automatic curve's mode marked picked automatically, and
    what each replaced curve led to forgotten (as a hand edit does). The curves saved; raises
    NoCurveFound when the labels give the window no curve: its curves stay as they are."""
    load_dispersion_image(folder, xmid)  # the window's image, readable
    window = xmid_folder(folder, xmid)
    run_folder = output_folder(folder)
    folders = [
        xmid_folder(folder, one)
        for one in get_xmid_folders(folder)
        if (xmid_folder(folder, one) / IMAGE_FILE).exists()
    ]
    anchors = {one.name: hand_curves(one, None) for one in folders}
    hand = {Mode(wave=WAVE, number=number) for number in anchors[window.name]}  # pyright: ignore[reportUnhashable]
    # The window's own M0 is asked again: no anchor of the labels.
    anchors[window.name] = {n: curve for n, curve in anchors[window.name].items() if n != 0}
    labels = label_run(folders, LineRules(), anchors)
    curves = mode_curves(window, labels[window.name], PickingParameters().wavelength_step)
    if not curves:
        raise NoCurveFound(f"The automatic picking found no mode at xmid {xmid:g} m.")
    if any(curve.mode.number == 0 for curve in curves):
        hand.discard(Mode(wave=WAVE, number=0))
    with writing(run_folder):
        aside = set_aside(window, "picking", copy=True)
        saved = save_modes(window, curves, hand)
        rules = {
            "modes": LineRules().model_dump(mode="json"),
            "labels": labels_said(labels[window.name]),
        }
        for mode in saved:
            later = curve_changed(window, mode)
            curve = next(one for one in curves if one.mode == mode)
            record_pick(window, "auto", mode, rules, curve, aside, later)
    return tuple(curve for curve in curves if curve.mode in saved)
