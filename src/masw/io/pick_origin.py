"""Who picked a window's curves, by sigpipe's rule (sigpipe.dataio.run.origin): automatically,
or a person in PAC, by hand. PAC records each change a person makes to a mode's curve and each
automatic pick of each mode; an older agent's run (PACo's first workflow) records its picks in its
QC log alone."""

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from sigpipe.dataio.run.origin import Origin, curve_origin
from sigpipe.objects.dispersion import DispersionCurve

# How a curve was picked, in words.
PICKED: dict[Origin, str] = {"auto": "automatically", "hand": "by hand"}
# An older agent's record of its attempts, a line for each state of one, the last its current;
# and how an attempt judging a curve it did not pick was triggered.
QC_LOG = "qc_log.jsonl"
JUDGED = "judge"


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
    """Who made `curve`, of window folder `window` (sigpipe's curve_origin), an older agent's pick
    of the window's mode 0 counted (`agent`: its run's agent_picks)."""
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
    run's agent_picks); a person's when it holds higher modes alone."""
    if not curves:
        return None
    fundamental = next((curve for curve in curves if curve.mode == 0), None)
    if fundamental is None:
        return "hand"
    return mode_origin(window, fundamental, agent)
