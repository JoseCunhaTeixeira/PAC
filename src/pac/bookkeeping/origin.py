"""Who made a window's curves: an automatic picker, or a person, by hand.

Each change a person makes to a mode's curve is recorded (picks_edited.json in the window's
folder: the time of each mode's last change), and each automatic pick of each mode
(picks_auto.json: the profile's mode picker labels higher modes too). A curve changed by hand after
its mode's last automatic pick is the person's, verified by them: nothing automatic changes it. A
curve nobody changed by hand is a program's, whichever picked it (a run from before the records,
or a program that keeps none, as PACo's workflow). The records name each mode with its wave
(mode_name: rayleigh_0, rayleigh_1)."""

import json
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from sigpipe.applications.profile.picking import load_curves
from sigpipe.objects.dispersion.dispersion import DispersionCurve, WaveType, mode_name
from sigpipe.objects.model import write_atomic

EDITS_FILE = "picks_edited.json"
AUTO_FILE = "picks_auto.json"
# A record of changes without modes (older ones): its one time stands for every mode.
EVERY_MODE = "*"

type Origin = Literal["auto", "hand"]

# How a curve was picked, in words.
PICKED: dict[Origin, str] = {"auto": "automatically", "hand": "by hand"}


def mark_edited(window: Path, *, wave_type: WaveType, mode: int) -> None:
    """Record that a person changed the curve of `wave_type` waves' mode `mode` in window folder
    `window`, now."""
    now = datetime.now(UTC).isoformat()
    modes = {**_edits(window), mode_name(wave_type, mode): now}
    write_atomic(window / EDITS_FILE, json.dumps({"edited_at": now, "modes": modes}))


def mark_auto(window: Path, *, wave_type: WaveType, modes: Iterable[int]) -> None:
    """Record that an automatic picker picked `wave_type` waves' `modes` in window folder
    `window`, now, the other modes' instants kept."""
    now = datetime.now(UTC).isoformat()
    picked_at_by_mode = {
        **_autos(window, wave_type),
        **{mode_name(wave_type, mode): now for mode in modes},
    }
    write_atomic(window / AUTO_FILE, json.dumps({"picked_at": now, "modes": picked_at_by_mode}))


def edited_at(window: Path, *, wave_type: WaveType, mode: int) -> datetime | None:
    """When a person last changed the curve of `wave_type` waves' mode `mode` in window folder
    `window`; None when nobody did."""
    edits = _edits(window)
    names = (mode_name(wave_type, mode), EVERY_MODE)
    known = [datetime.fromisoformat(edits[name]) for name in names if name in edits]
    return max(known) if known else None


def auto_at(window: Path, *, wave_type: WaveType, mode: int) -> datetime | None:
    """When an automatic picker last picked `wave_type` waves' mode `mode` in window folder
    `window`; None when none did."""
    value = _autos(window, wave_type).get(mode_name(wave_type, mode))
    return datetime.fromisoformat(value) if value else None


def curve_origin(window: Path, curve: DispersionCurve) -> Origin:
    """Who made `curve`, of window folder `window`: a person's when they changed it by hand after
    its mode's last automatic pick, or with none recorded; else a program's, as a curve nobody
    changed by hand."""
    edited = edited_at(window, wave_type=curve.wave_type, mode=curve.mode)
    if edited is None:
        return "auto"
    picked = auto_at(window, wave_type=curve.wave_type, mode=curve.mode)
    return "hand" if picked is None or edited > picked else "auto"


def hand_modes(window: Path) -> set[int]:
    """The modes of window folder `window` whose curves a person picked (curve_origin)."""
    return {curve.mode for curve in load_curves(window) if curve_origin(window, curve) == "hand"}


def pick_origin(window: Path, curves: Sequence[DispersionCurve]) -> Origin | None:
    """Who made window folder `window`'s `curves` (none: None): its mode 0's maker; without one,
    a person's when they changed one of its curves by hand."""
    if not curves:
        return None
    fundamental = next((curve for curve in curves if curve.mode == 0), None)
    if fundamental is not None:
        return curve_origin(window, fundamental)
    makers = {curve_origin(window, curve) for curve in curves}
    return "hand" if "hand" in makers else "auto"


def _autos(window: Path, wave_type: WaveType) -> dict[str, str]:
    """The window's record of automatic picks: each mode's time, or an older record's one time,
    the fundamental mode's (of `wave_type` waves, the window's)."""
    path = window / AUTO_FILE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    modes = data.get("modes")
    if isinstance(modes, dict):
        return {str(name): str(at) for name, at in cast(dict[str, Any], modes).items()}
    at = data.get("picked_at")
    return {mode_name(wave_type, 0): at} if isinstance(at, str) else {}


def _edits(window: Path) -> dict[str, str]:
    """The window's record of changes by hand: each mode's time, or an older record's one time
    for every mode."""
    path = window / EDITS_FILE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    modes = data.get("modes")
    if isinstance(modes, dict):
        return {str(name): str(at) for name, at in cast(dict[str, Any], modes).items()}
    at = data.get("edited_at")
    return {EVERY_MODE: at} if isinstance(at, str) else {}
