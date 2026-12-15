"""Runs as PACo's workflow writes them, made of runs PAC computed, for PAC's tests and its
end-to-end tests (e2e/workflow.py): a copy, its manifest's versions naming PACo, its steps those
the workflow gave its units, its record (workflow.json) the choices made, each with its reason,
which the tests read back from it, and the window lengths it tried, with their images."""

import shutil
from collections.abc import Callable
from pathlib import Path

from paco.workflow.record import Choice, TriedLength, WorkflowRun, write_workflow_record
from sigpipe.applications.line.manifest import MANIFEST_FILE, RunManifest
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.files import Save
from sigpipe.pipelines.steps.records import Mute, Shift

from pac.io.quality.runs import TRIAL_FIGURE, trial_figure

# The window of a line of the stored profile `shots` (tests/synthetic.py's: a shot at each end,
# windows at 2.5, 5.5 and 8.5 m) given a shot range and a band of its own: its shots 4.5 and
# 10.5 m from its middle, both within it.
OWN_WINDOW = "xmid_2.50"
OWN_RANGE_M = (1.0, 12.0)
OWN_BAND_HZ = (5.0, 60.0)
# Each shot's own trigger and mute: its delay (s), its slowest velocity (m/s), the signal kept
# after it (s), its taper (samples).
SHOTS = {"1.mseed": (0.004, 150.0, 0.02, 10), "2.mseed": (0.006, 180.0, 0.03, 10)}
# A window length tried beside the run's own (receivers), and whether each window passed there:
# the first alone, the run's own at every window.
SHORTER = 4
SHORTER_PASSED = (True, False, False)


def as_workflow_run(
    source: Path,
    target: Path,
    record: Callable[[RunManifest], WorkflowRun],
    change: Callable[[RunManifest], RunManifest] = lambda manifest: manifest,
) -> WorkflowRun:
    """Run `source` copied to `target` as PACo's workflow writes one: its manifest changed by
    `change`, its versions naming PACo, its run's id the copy's folder's name; its record made of
    that manifest by `record`, written beside it, and returned."""
    shutil.copytree(source, target)
    manifest = change(RunManifest.load(target / MANIFEST_FILE))
    manifest = manifest.replace(run_id=target.name, versions={**manifest.versions, "PACo": "1.0.0"})
    manifest.save(target / MANIFEST_FILE)
    made = record(manifest)
    write_workflow_record(made, target)
    return made


def own_shots_and_window(source: Path, target: Path) -> WorkflowRun:
    """A copy of run `source`, the stored profile `shots` processed in active mode, at `target`
    as the workflow makes one: the line's window length and velocity grid chosen, SHORTER
    receivers tried beside the run's own at each window (their images copies of the run's), in the
    words of today's workflow; each shot shifted and muted by steps of its own (SHOTS) and the
    window OWN_WINDOW with a shot range and a band of its own, as the runs made before the
    original workflow was restored hold them, which PAC still shows; its record returned."""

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

    def record(manifest: RunManifest) -> WorkflowRun:
        steps = manifest.processing.windows.first(DispersionPhaseShift)
        assert steps is not None
        near_m, far_m = OWN_RANGE_M
        low_hz, high_hz = OWN_BAND_HZ
        band = "the usable band most of its shots keep, within the preset's"
        windows = tuple(one.folder for one in manifest.windows)
        kept = manifest.processing.windowing.receiver_count
        for count in (SHORTER, kept):
            for window in windows:
                image = trial_figure(target, count, window)
                image.parent.mkdir(parents=True)
                shutil.copyfile(target / window / TRIAL_FIGURE, image)
        return WorkflowRun(
            profile=manifest.profile.name,
            mode=manifest.processing.mode,
            run_id=manifest.run_id,
            tried_lengths=(
                TriedLength(window_receiver_count=SHORTER, windows=windows, passed=SHORTER_PASSED),
                TriedLength(
                    window_receiver_count=kept, windows=windows, passed=(True,) * len(windows)
                ),
            ),
            line=(
                Choice(
                    setting="DispersionPhaseShift.max_velocity_m_per_s",
                    value=f"{steps.max_velocity_m_per_s:g}",
                    why=(
                        f"DispersionPhaseShift.max_velocity_m_per_s {steps.max_velocity_m_per_s:g}"
                        ": the line loop, asked by 2 windows (G2:ridge_at_vmax): 3 of 3 trial "
                        "windows passing G3 against 1 with the line's settings before it."
                    ),
                ),
                Choice(
                    setting="windowing.receiver_count",
                    value=f"{kept}",
                    why=(
                        "for the whole line, the most trial windows G3 passed: trial windows G3 "
                        f"passed {sum(SHORTER_PASSED)}/{len(windows)} at {SHORTER}, "
                        f"{len(windows)}/{len(windows)} at {kept}"
                    ),
                ),
            ),
            windows={
                OWN_WINDOW: (
                    Choice(
                        setting="windowing.min_distance_m",
                        value=f"{near_m:g}",
                        why="half the longest wavelength in its image, beyond the near field",
                    ),
                    Choice(
                        setting="windowing.max_distance_m",
                        value=f"{far_m:g}",
                        why="where its own traces' SNR falls under 2 dB",
                    ),
                    Choice(
                        setting="DispersionPhaseShift.min_frequency_hz",
                        value=f"{low_hz:g}",
                        why=band,
                    ),
                    Choice(
                        setting="DispersionPhaseShift.max_frequency_hz",
                        value=f"{high_hz:g}",
                        why=band,
                    ),
                )
            },
            records={
                name: (
                    Choice(
                        setting="Shift.trigger_time_s",
                        value=f"{delay_s:g}",
                        why="where its first breaks put the shot, its file giving none",
                    ),
                    *(
                        Choice(
                            setting=f"Mute.{field}",
                            value=f"{value:g}",
                            why="the least time kept while holding 99.9% of its energy",
                        )
                        for field, value in (
                            ("min_velocity_m_per_s", slowest_m_per_s),
                            ("pulse_duration_s", pulse_s),
                        )
                    ),
                    Choice(
                        setting="Mute.taper_sample_count",
                        value=f"{taper}",
                        why="one period of the usable band's low end, 100 Hz",
                    ),
                )
                for name, (delay_s, slowest_m_per_s, pulse_s, taper) in SHOTS.items()
            },
        )

    return as_workflow_run(source, target, record, change)
