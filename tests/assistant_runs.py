"""Runs as PACo writes them, made of runs PAC computed, for PAC's tests and its end-to-end tests
(e2e/old_workflow_run.py): one the assistant inverted, its record (assistant.json) the inversion's
choices, each with its reason; one its checks judged, a curve and a model refused among them; and
one as PACo's old workflow wrote it, each shot's own trigger
and mute and a window's own shots and band, which PAC still shows, with its record
(workflow.json) and the images of the lengths it tried, which PAC ignores."""

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path

from paco.assistant.record import AssistantRun, Choice, Mark, WindowCheck, write_assistant_record
from sigpipe.applications.profile.folder import IMAGE_FILE
from sigpipe.applications.profile.inversion import RESULT_FILE, save_section_left_out
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.applications.profile.picking import CURVES_FILE
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.files import Save
from sigpipe.pipelines.steps.records import Mute, Shift

from pac.bookkeeping.history import CHANGES_FILE
from pac.bookkeeping.origin import EDITS_FILE

# The window of a run of the stored profile `shots` (tests/synthetic.py's: a shot at each end,
# windows at 2.5, 5.5 and 8.5 m) given a shot range and a band of its own: its shots 4.5 and
# 10.5 m from its middle, both within it.
OWN_WINDOW = "xmid_2.50"
OWN_RANGE_M = (1.0, 12.0)
OWN_BAND_HZ = (5.0, 60.0)
# Each shot's own trigger and mute: its delay (s), its slowest velocity (m/s), the signal kept
# after it (s), its taper (samples).
SHOTS = {"1.mseed": (0.004, 150.0, 0.02, 10), "2.mseed": (0.006, 180.0, 0.03, 10)}
# The assistant's choices for the inversions of the windows at 2.5 and 5.5 m, as its record says
# them: the bounds the curves gave, the iterations the chains took.
INVERTED_WINDOWS = ("xmid_2.50", "xmid_5.50")
# The window the user left out of the assistant's inversion, at its picks.
LEFT_OUT_WINDOW = "xmid_8.50"
INVERSION_CHOICES = (
    Choice(setting="prior.min_shear_velocity_m_per_s", value="80", why="from its slowest pick"),
    Choice(setting="prior.max_shear_velocity_m_per_s", value="600", why="from its fastest pick"),
    Choice(setting="prior.max_depth_m", value="9", why="from its longest wavelength"),
    Choice(setting="sampling.iteration_count", value="1_000", why="the default: it converged"),
)
# The old workflow's record, the folder of the images of the window lengths it tried and their
# names (as sigpipe's Plot names a figure: Save's file's), as it wrote them.
WORKFLOW_FILE = "workflow.json"
TRIALS_FOLDER = "trials"
TRIAL_FIGURE = Path(IMAGE_FILE).with_suffix(".png").name


def _as_paco_run(
    source: Path, target: Path, change: Callable[[RunManifest], RunManifest] = lambda one: one
) -> RunManifest:
    """Run `source` copied to `target` as PACo writes one: its manifest changed by `change`, its
    versions naming PACo, its run's id the copy's folder's name; that manifest."""
    shutil.copytree(source, target)
    manifest = change(RunManifest.load(target / MANIFEST_FILE))
    manifest = manifest.replace(run_id=target.name, versions={**manifest.versions, "PACo": "1.0.0"})
    manifest.save(target / MANIFEST_FILE)
    return manifest


def assistant_run(source: Path, target: Path) -> AssistantRun:
    """A copy of run `source`, the stored profile `shots` processed in active mode with the
    windows of INVERTED_WINDOWS inverted, at `target` as the assistant makes one: the first
    inverted by the assistant (no inversion in its history), the second again on PAC's page (its
    history holds it); its record each one's choices (INVERSION_CHOICES) and the window left out
    (LEFT_OUT_WINDOW), written and returned."""
    _as_paco_run(source, target)
    (target / INVERTED_WINDOWS[0] / CHANGES_FILE).unlink()
    record = AssistantRun(
        windows=dict.fromkeys(INVERTED_WINDOWS, INVERSION_CHOICES), left_out=(LEFT_OUT_WINDOW,)
    )
    write_assistant_record(record, target)
    return record


# The checks of a run PACo judged (checked_run): the curve at 2.5 m refused and taken back by the
# user, the one at 5.5 m refused; the model at 2.5 m refused (left out of the profile's section),
# the one at 5.5 m inverted again by the user since PACo saved it.
KEPT_WINDOW, REFUSED_WINDOW = INVERTED_WINDOWS
CURVE_REFUSAL = "The curve follows the air wave's speed."
MODEL_REFUSAL = "The data inform no depth."


def _refused(check: str, said: str) -> WindowCheck:
    return WindowCheck(verdict="refused", marks=(Mark(check=check, said=said, refuses=True),))


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_run(source: Path, target: Path) -> AssistantRun:
    """A copy of run `source` (as assistant_run's) at `target` as PACo writes one once its checks
    judged it: its curves PACo's (no pick by hand recorded), KEPT_WINDOW's curve refused and taken
    back, REFUSED_WINDOW's refused; KEPT_WINDOW's model refused and left out of the profile's
    section, REFUSED_WINDOW's inverted again by the user since (its file not as PACo saved it); its
    record, written and returned."""
    _as_paco_run(source, target)
    for unit in INVERTED_WINDOWS:
        (target / unit / EDITS_FILE).unlink()
    (target / KEPT_WINDOW / CHANGES_FILE).unlink()
    record = AssistantRun(
        curves=dict.fromkeys(INVERTED_WINDOWS, _refused("air_wave", CURVE_REFUSAL)),
        curve_digests={unit: _digest(target / unit / CURVES_FILE) for unit in INVERTED_WINDOWS},
        models={unit: _refused("prior_only", MODEL_REFUSAL) for unit in INVERTED_WINDOWS},
        model_digests={
            KEPT_WINDOW: _digest(target / KEPT_WINDOW / RESULT_FILE),
            REFUSED_WINDOW: hashlib.sha256(b"PACo's model, inverted again since").hexdigest(),
        },
        left_out=(REFUSED_WINDOW, LEFT_OUT_WINDOW),
        taken_back=(KEPT_WINDOW,),
    )
    write_assistant_record(record, target)
    save_section_left_out(target, [KEPT_WINDOW])
    return record


def old_workflow_run(source: Path, target: Path) -> None:
    """A copy of run `source`, the stored profile `shots` processed in active mode, at `target` as
    PACo's old workflow made one: each shot shifted and muted by steps of its own (SHOTS), the
    window OWN_WINDOW with a shot range and a band of its own, its record of its choices and the
    lengths it tried, with an image of each window at each length."""

    def change(manifest: RunManifest) -> RunManifest:
        processing = manifest.processing
        records, windows = processing.records, processing.windows
        at = next(i for i, step in enumerate(records.steps) if isinstance(step, Save))
        imaging = windows.first(DispersionPhaseShift)
        assert imaging is not None
        low_hz, high_hz = OWN_BAND_HZ
        banded = imaging.replace(min_frequency_hz=low_hz, max_frequency_hz=high_hz)
        near_m, far_m = OWN_RANGE_M
        return manifest.replace(
            processing=processing.replace(
                record_steps={
                    name: records.replace(
                        steps=(
                            Shift(trigger_time_s=delay_s),
                            *records.steps[:at],
                            Mute(
                                min_velocity_m_per_s=slowest_m_per_s,
                                pulse_duration_s=pulse_s,
                                taper_sample_count=taper,
                            ),
                            *records.steps[at:],
                        )
                    )
                    for name, (delay_s, slowest_m_per_s, pulse_s, taper) in SHOTS.items()
                },
                window_steps={
                    OWN_WINDOW: windows.replace(
                        steps=tuple(
                            banded if isinstance(step, DispersionPhaseShift) else step
                            for step in windows.steps
                        )
                    )
                },
            ),
            windows=tuple(
                one.replace(min_distance_m=near_m, max_distance_m=far_m)
                if one.folder == OWN_WINDOW
                else one
                for one in manifest.windows
            ),
        )

    manifest = _as_paco_run(source, target, change)
    folders = [one.folder for one in manifest.windows]
    kept = manifest.processing.windowing.receiver_count
    for window in folders:
        image = target / TRIALS_FOLDER / f"{kept}" / window / TRIAL_FIGURE
        image.parent.mkdir(parents=True)
        shutil.copyfile(target / window / TRIAL_FIGURE, image)
    record = {
        "profile": manifest.profile.name,
        "mode": manifest.processing.mode,
        "run_id": manifest.run_id,
        "tried_lengths": [
            {"window_receiver_count": kept, "windows": folders, "passed": [True] * len(folders)}
        ],
        "line": [
            {
                "setting": "windowing.receiver_count",
                "value": f"{kept}",
                "why": "for the whole line, the most trial windows G3 passed",
            }
        ],
    }
    (target / WORKFLOW_FILE).write_text(json.dumps(record), encoding="utf-8")
