"""A window's history in its run, oldest first, as the run's files record it: the run that made it
(when it started, who made it, its mode); what PACo's workflow did in it, as its record says, at
the run's end (mode 0 picked and its band, or why not; its Vs profile inverted); each change
PAC's pages made to it, at its time (its history.jsonl: a curve picked with the lasso, a box or
Auto-pick, or deleted; a Vs profile; soils); and what it holds that none of these records: its
curves at their last pick, as its records of picks say (pac.bookkeeping.origin), a Vs profile of
a run that stopped, soils PACo's chat inverted, by the run's maker at its file's date. The
records' times first, a file's date only where nothing else says when: a run folder copied has
new dates."""

from datetime import UTC, datetime
from pathlib import Path

from paco.workflow.record import Choice, read_workflow_record
from sigpipe.applications.line.inversion import RESULT_FILE
from sigpipe.applications.line.manifest import RunManifest
from sigpipe.applications.line.petro import MODEL_FILE
from sigpipe.applications.line.picking import CURVES_FILE, load_curves
from sigpipe.objects.dispersion.dispersion import WaveType, mode_name
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift

from pac.bookkeeping.history import Change, read_changes
from pac.bookkeeping.origin import PICKED, Origin, auto_at, curve_origin, edited_at
from pac.io.paths import run_path, window_path
from pac.io.quality.files import run_manifest
from pac.io.quality.runs import run_maker
from pac.io.quality.view import number, plural, span
from pac.models.visualization import Event, SetBy

# How a change picked its curve, in words (tracker: an older agent's automatic picks).
PICKED_WORDS = {
    "lasso": "by hand (lasso)",
    "box": "by hand (box)",
    "auto": "by Auto-pick",
    "tracker": "automatically",
}
# The later stages a change set aside with what it replaced, in words.
SET_ASIDE_WORDS = {"inversion": "Vs profile", "petro_inversion": "soils"}
# The holders of the workflow's choices for a window's inversion.
INVERSION_HOLDERS = ("prior", "sampling")


def window_history(folder: str, xmid_m: float) -> tuple[Event, ...]:
    """Window `xmid_m` of run `folder`'s history, oldest first: its run's start, what the
    workflow did in it, the changes PAC's pages made to it and what it holds that none of these
    records (see the module)."""
    window = window_path(folder, xmid_m)
    manifest = run_manifest(folder)
    record = read_workflow_record(run_path(folder))
    maker = run_maker(manifest)
    wave_type = _waves(manifest, window.name)
    changes = read_changes(window)
    changed = {change.stage for change in changes}
    events = [_changed(change, wave_type) for change in changes]
    # Held without a change saying so: the run's, as its record says where it lists the window
    # (the workflow's, written as its run ends), else at its file's date.
    held: list[tuple[Path, str]] = []
    if record is not None and window.name in record.windows:
        ended_at, made = manifest.finished_at, record.windows[window.name]
        events += [
            Event(at=ended_at, who="workflow", text=_picked(one))
            for one in made
            if one.setting == mode_name(wave_type, 0)
        ]
        if any(one.setting.partition(".")[0] in INVERSION_HOLDERS for one in made) or (
            "inversion" not in changed and (window / RESULT_FILE).exists()
        ):
            events.append(Event(at=ended_at, who="workflow", text="Vs profile inverted"))
    else:
        if "picking" not in changed:
            events += _picks(window, maker)
        if "inversion" not in changed and (window / RESULT_FILE).exists():
            held.append((window / RESULT_FILE, "Vs profile inverted"))
    if "petro_inversion" not in changed and (window / MODEL_FILE).exists():
        held.append((window / MODEL_FILE, "Soils inverted"))
    events += [Event(at=_dated(path), who=maker, text=text) for path, text in held]
    started_at = manifest.started_at
    start = Event(at=started_at, who=maker, text=f"Run started ({manifest.processing.mode})")
    # One not known after the run's start: it was done in the run.
    return (start, *sorted(events, key=lambda one: (one.at or started_at).timestamp()))


def _waves(manifest: RunManifest, unit: str) -> WaveType:
    """The waves window `unit`'s image holds, as its steps imaged it (a phase shift: every
    run's)."""
    imaging = manifest.processing.steps_of_window(unit).first(DispersionPhaseShift)
    assert imaging is not None  # every run images its windows by phase shift
    return imaging.wave_type


def _picked(choice: Choice) -> str:
    """The workflow's pick of a mode in a window (`choice`: the mode's name, its band or "none",
    why), in words: "rayleigh_0 picked automatically: 5.2 to 40 Hz", else why it was not."""
    if choice.value == "none":
        return f"{choice.setting} not picked: {choice.why}"
    return f"{choice.setting} picked automatically: {choice.value}"


def _picks(window: Path, maker: SetBy) -> list[Event]:
    """The curves `window` holds that no change records, a moment each picking: by hand, the
    user's, at its mode's last change by hand; else automatically, by the run's `maker`, at its
    mode's last automatic pick; as the window's records of picks say (pac.bookkeeping.origin),
    else at their file's date."""
    picked: dict[tuple[Origin, datetime], list[str]] = {}
    for curve in load_curves(window):
        origin = curve_origin(window, curve)
        last = edited_at if origin == "hand" else auto_at
        at = last(window, wave_type=curve.wave_type, mode=curve.mode) or _dated(
            window / CURVES_FILE
        )
        picked.setdefault((origin, at), []).append(mode_name(curve.wave_type, curve.mode))
    return [
        Event(
            at=at,
            who="you" if origin == "hand" else maker,
            text=f"{', '.join(names)} picked {PICKED[origin]}",
        )
        for (origin, at), names in picked.items()
    ]


def _changed(change: Change, wave_type: WaveType) -> Event:
    """`change` (PAC's pages', the user's; an older agent's automatic picks, the workflow's) in
    words: what it did and made, what it set aside with what it replaced."""
    result, model = change.result, change.inputs.get("model")
    # Its curve's mode; an older record's names none.
    curve = "Curve" if change.mode is None else mode_name(wave_type, change.mode)
    match change.how:
        case "inversion":
            said = "Vs profile inverted"
            if "layer_count" in result:
                layers = plural(result["layer_count"], "layer")
                said += f": {layers} down to {number(result['max_depth_m'])} m"
        case "petro":
            said = f"Soils inverted with {model}" if model else "Soils inverted"
        case "delete":
            said = f"{curve} deleted"
        case how:
            said = f"{curve} picked {PICKED_WORDS[how]}"
            if "point_count" in result:
                low_hz, high_hz = result["frequency_band_hz"]
                said += f": {plural(result['point_count'], 'point')}, {span(low_hz, high_hz, 'Hz')}"
    later = " and ".join(
        SET_ASIDE_WORDS[stage] for stage in change.later if stage in SET_ASIDE_WORDS
    )
    return Event(
        at=change.at,
        who="workflow" if change.how == "tracker" else "you",
        text=f"{said}; {later} set aside" if later else said,
    )


def _dated(path: Path) -> datetime:
    """When file `path` was last written, as its folder says it."""
    return datetime.fromtimestamp(path.stat().st_mtime, UTC)
