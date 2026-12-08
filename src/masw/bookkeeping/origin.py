"""Who made a window's curves: an automatic picker, or a person, by hand.

Each change a person makes to a mode's curve is recorded (picks_edited.json in the window's
folder: the time of each mode's last change), and each automatic pick of each mode
(picks_auto.json: the line's mode picker labels higher modes too); a caller may know of other
automatic picks of the fundamental mode, at times it gives (an older agent's run, PACo's first
workflow, records its picks in its QC log alone: `agent_picks`). A curve changed by hand after
its mode's last automatic pick is the person's, verified by them: nothing automatic changes it. A
curve nobody changed by hand is a program's, whichever picked it (a run from before the records,
or a program that keeps none, as PACo's workflow). The records name each mode with its wave
(mode_name: rayleigh_0, rayleigh_1)."""

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from sigpipe.applications.line.picking import load_curves
from sigpipe.objects.dispersion.dispersion import DispersionCurve, WaveType, mode_name
from sigpipe.objects.model import write_atomic

EDITS_FILE = "picks_edited.json"
AUTO_FILE = "picks_auto.json"
# A record of changes without modes (older ones): its one time stands for every mode.
EVERY_MODE = "*"
# An older agent's record of its attempts, a line for each state of one, the last its current;
# and how an attempt judging a curve it did not pick was triggered.
QC_LOG = "qc_log.jsonl"
JUDGED = "judge"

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


def curve_origin(
    window: Path, *, wave_type: WaveType, mode: int, picked_at: datetime | None
) -> Origin:
    """Who made the curve of `wave_type` waves' mode `mode` in window folder `window`: a person's
    when they changed it by hand after its last automatic pick (one at `picked_at`, the
    fundamental mode's alone, or one recorded for the mode), or with none known; else a
    program's, as a curve nobody changed by hand."""
    edited = edited_at(window, wave_type=wave_type, mode=mode)
    if edited is None:
        return "auto"
    recorded = auto_at(window, wave_type=wave_type, mode=mode)
    picks = [at for at in (picked_at if mode == 0 else None, recorded) if at is not None]
    return "hand" if not picks or edited > max(picks) else "auto"


def hand_modes(window: Path) -> set[int]:
    """The modes of window folder `window` whose curves a person picked (curve_origin, no older
    agent's pick counted)."""
    return {
        curve.mode
        for curve in load_curves(window)
        if curve_origin(window, wave_type=curve.wave_type, mode=curve.mode, picked_at=None)
        == "hand"
    }


def agent_picks(run_folder: Path) -> dict[str, datetime]:
    """When an older agent last picked each window's mode 0 in run folder `run_folder`, by window
    name, from its QC log: its succeeded picking attempts' ends, those before a reset of the
    window's picking and its judgements aside, a line that does not read skipped. Empty for a
    run without that log."""
    path = run_folder / QC_LOG
    if not path.exists():
        return {}
    attempts: dict[tuple[str, str], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict):
            continue
        entry = cast(dict[str, Any], entry)
        unit = str(entry.get("unit"))
        if entry.get("event") == "reset" and "picking" in (entry.get("stages") or ()):
            attempts = {key: one for key, one in attempts.items() if key[0] != unit}
        elif entry.get("stage") == "picking" and "attempt" in entry:
            attempts[unit, str(entry["attempt"])] = entry
    picks: dict[str, datetime] = {}
    for (unit, _), attempt in attempts.items():
        if attempt.get("status") == "succeeded" and attempt.get("triggered_by") != JUDGED:
            at = datetime.fromisoformat(attempt.get("finished_at") or attempt["started_at"])
            picks[unit] = max(at, picks.get(unit, at))
    return picks


def mode_origin(window: Path, curve: DispersionCurve, agent: Mapping[str, datetime]) -> Origin:
    """Who made `curve`, of window folder `window` (curve_origin), an older agent's pick of the
    window's mode 0 counted (`agent`: its run's agent_picks)."""
    return curve_origin(
        window,
        wave_type=curve.wave_type,
        mode=curve.mode,
        picked_at=agent.get(window.name) if curve.mode == 0 else None,
    )


def pick_origin(
    window: Path, curves: Sequence[DispersionCurve], agent: Mapping[str, datetime]
) -> Origin | None:
    """Who made window folder `window`'s `curves` (none: None): its mode 0's maker (`agent`: its
    run's agent_picks); without one, a person's when they changed one of its curves by hand."""
    if not curves:
        return None
    fundamental = next((curve for curve in curves if curve.mode == 0), None)
    if fundamental is not None:
        return mode_origin(window, fundamental, agent)
    makers = {mode_origin(window, curve, agent) for curve in curves}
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
