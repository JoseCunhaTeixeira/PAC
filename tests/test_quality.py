"""Visualization's API on a synthetic run (tests/synthetic.py): what a run's files give, stage
by stage (the run's card and its line, the shots each window stacks, records, images and picks,
seismic and petrophysical inversions), each unit by its measures against sigpipe's limits."""

import json
import os
import shutil
import time
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from masw.api.main import app
from masw.io.changes import record_pick
from masw.io.paths import OUTPUT_DIR, workspace
from masw.io.quality.dispersion import curve_metrics
from masw.io.quality.files import read_manifest
from masw.io.quality.records import before_muting, signal_metrics
from masw.io.quality.runs import processing_settings
from masw.io.quality.view import DASH, measured_status, state_lines
from sigpipe.algorithms.inversion.measuring import USEFUL_REFERENCE, InversionMeasures
from sigpipe.algorithms.presets import make_preset, resolve_preset
from sigpipe.algorithms.quality.curve import CurveLimits
from sigpipe.algorithms.quality.measures import Measure, SignalLimits, line_reach, measure_signal
from sigpipe.algorithms.quality.signal import signal_windows
from sigpipe.base import (
    Coordinate,
    DispersionCurve,
    DispersionImage,
    LinearAcquisition,
    Mode,
    Stream,
    VelocityType,
)
from sigpipe.base.dispersion_curve import DispersionCurvesImage
from sigpipe.dataio.dispersion.picks import load_curves, save_curves
from sigpipe.dataio.inversion.window import VS_SPREAD_FILE
from sigpipe.dataio.profile import load_profile
from sigpipe.dataio.run import load_image
from sigpipe.dataio.run.origin import mark_auto, mark_edited
from sigpipe.dataio.stream.loading import load_stream

client = TestClient(app)

BOX = {"fmin": 10, "fmax": 60, "vmin": 100, "vmax": 400, "label": "M0"}
PARAMETERS = {
    "n_layers": 2,
    "vs_layers": [{"vs_min": 100, "vs_max": 400, "vs_perturb_std": 20}] * 2,
    "thickness_layers": [{"thickness_min": 1, "thickness_max": 5, "thickness_perturb_std": 1}],
    "n_iterations": 1_000,
    "n_burnin_iterations": 100,
    "n_chains": 2,
}


def _wait(job: dict[str, Any]) -> dict[str, Any]:
    for _ in range(600):
        job = client.get(f"/jobs/{job['id']}").json()
        if job["state"] != "running":
            return job
        time.sleep(0.5)
    raise AssertionError("the job did not end")


def _texts(card: dict[str, Any]) -> list[str]:
    return [sentence["text"] for sentence in card["sentences"]]


def _measures(card: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """A card's measures by name."""
    return {one["name"]: one for one in card["measures"]}


def _copy(run: str, suffix: str) -> str:
    """A copy of run `run`, for a test that changes its files."""
    folder = f"{run}-{suffix}"
    shutil.copytree(OUTPUT_DIR / run, OUTPUT_DIR / folder)
    return folder


@pytest.fixture(scope="module")
def run() -> str:
    """shots processed in three windows, M0 picked in two, both inverted, seismically and with
    the bundled Silex model; its output folder."""
    request = {
        "profile": "shots",
        "mode": "active",
        "overrides": {"masw": {"length": 6, "step": 3}},
        "workers": 2,
    }
    job = _wait(client.post("/run", json=request).json())
    assert job["state"] == "succeeded"
    folder: str = job["run"]
    for xmid in (2.5, 5.5):
        assert (
            client.post(f"/dispersion_images/{folder}/{xmid}/pick/box", json=BOX).status_code == 200
        )
    config = {
        "folder": folder,
        "positions": [2.5, 5.5],
        "labels": ["M0"],
        "parameters": PARAMETERS,
        "n_workers": 2,
    }
    assert _wait(client.post("/inversion/run", json=config).json())["state"] == "succeeded"
    (model,) = client.get("/petro_inversion/models").json()
    petro = {"folder": folder, "positions": [2.5, 5.5], "model_name": model, "n_workers": 2}
    assert _wait(client.post("/petro_inversion/run", json=petro).json())["state"] == "succeeded"
    return folder


def test_the_runs_are_listed_by_profile(run: str) -> None:
    profiles = {one["profile"]: one for one in client.get("/quality/runs").json()}

    # Every input profile, with its runs or none.
    assert set(profiles) >= {"shots", "noise"}
    assert profiles["noise"]["runs"] == [] and profiles["noise"]["records"] is True
    entry = next(one for one in profiles["shots"]["runs"] if one["folder"] == run)
    assert entry["mode"] == "active" and entry["windows"] == 3 and "made_by" not in entry
    assert entry["window_length"] == 6  # receivers, as the run's form set them
    started = [one["started_at"] for one in profiles["shots"]["runs"]]
    assert started == sorted(started, reverse=True)  # the newest first


def test_a_run_card_says_who_set_each_setting(run: str) -> None:
    card = client.get(f"/quality/run/{run}").json()

    assert (card["profile"], card["records"]) == ("shots", True)
    assert not {"made_by", "tried", "reasons", "history"} & set(card)
    settings = {one["key"]: one for one in card["settings"]}
    # In the order its records went through them: the windows, the records, the shots the windows
    # stack, then each step on (the mute and the filter off, as by default: not said), the curves
    # and the Vs profiles last.
    assert list(settings) == [
        "windows",
        "records",
        "reach",
        "band",
        "image_stacking",
        "curves",
        "profiles",
    ]
    windows = settings["windows"]
    assert (windows["value"], windows["detail"]) == (
        "6 receivers (5 m)",
        "every 3 receivers (3 m) · 3 windows",
    )
    assert windows["origin"] == "you" and windows["why"].startswith("set by the user")
    # The phase shift as the preset has it: the preset's default.
    band = settings["band"]
    assert (band["label"], band["origin"], band["why"]) == (
        "Dispersion image",
        "default",
        "the preset's default",
    )
    assert (band["value"], band["detail"]) == (f"0{DASH}100 Hz", f"1{DASH}1000 m/s")
    assert (settings["reach"]["label"], settings["reach"]["value"]) == (
        "Shots used",
        "any distance",
    )
    records = settings["records"]
    assert (records["value"], records["detail"], records["origin"]) == (
        "2 of 2",
        "all used",
        "default",
    )
    assert records["why"] == "every record, none left out"
    # The curves: how many windows were picked, and how, no one named.
    curves = settings["curves"]
    assert (curves["value"], curves["detail"], curves["origin"]) == (
        "2 of 3",
        "windows picked",
        None,
    )
    assert curves["why"] == "picked 2 by hand"
    profiles = settings["profiles"]
    assert (profiles["label"], profiles["value"], profiles["detail"]) == (
        "Vs profiles",
        "2 of 3",
        "windows inverted",
    )
    # The line: every receiver, both shots, each window's first and last receivers.
    assert card["receivers"] == [float(x) for x in range(12)]
    assert card["sources"] == {"1.mseed": -2.0, "2.mseed": 13.0}
    assert [(one["xmid"], one["first"], one["last"]) for one in card["windows"]] == [
        (2.5, 0.0, 5.0),
        (5.5, 3.0, 8.0),
        (8.5, 6.0, 11.0),
    ]
    stages = {one["key"]: (one["done"], one["total"]) for one in card["stages"]}
    assert stages == {"records": (2, 2), "dispersion": (2, 3), "inversion": (2, 3), "petro": (2, 3)}


def test_a_window_says_which_shots_it_stacks(run: str) -> None:
    sources = client.get(f"/quality/sources/{run}/5.5").json()

    assert (sources["first"], sources["last"], sources["receivers"]) == (3.0, 8.0, 6)
    assert sources["passive"] is False and sources["stacked"] == 2
    assert [(one["name"], one["use"]) for one in sources["shots"]] == [
        ("1.mseed", "used"),
        ("2.mseed", "used"),
    ]
    assert _texts(sources) == [
        "Its dispersion image stacks the images of 2 shots, 7.5 m from its middle, "
        "1 on its left, 1 on its right."
    ]


def test_a_window_says_why_it_leaves_shots_out(run: str) -> None:
    folder = _copy(run, "reach")
    target = OUTPUT_DIR / folder
    manifest = json.loads((target / "run.json").read_text(encoding="utf-8"))
    manifest["preset"]["masw"]["distance_max"] = 10.0
    manifest["exclusions"] = {"records": ["1.mseed"], "traces": {}}
    (target / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    window = json.loads((target / "xmid_2.50" / "window.json").read_text(encoding="utf-8"))
    for key in ("selected_files", "acquisitions"):
        window[key] = []
    (target / "xmid_2.50" / "window.json").write_text(json.dumps(window), encoding="utf-8")

    sources = client.get(f"/quality/sources/{folder}/2.5").json()

    shots = {one["name"]: one for one in sources["shots"]}
    # Left out by the run, whoever wrote it there: said as the run has it.
    assert (shots["1.mseed"]["use"], shots["1.mseed"]["why"]) == (
        "excluded",
        "left out of every window",
    )
    assert shots["2.mseed"]["use"] == "far"
    assert shots["2.mseed"]["why"] == "10.5 m from its middle: beyond the farthest shot used, 10 m"
    # Each reason in full, in its sentence: no hover to say it again.
    assert _texts(sources) == ["Shots not used: 1 farther than 10 m, 1 left out of every window."]
    assert sources["sentences"][0]["detail"] == ""
    card = client.get(f"/quality/run/{folder}").json()
    reach = next(one for one in card["settings"] if one["key"] == "reach")
    assert reach["value"] == "up to 10 m"


def test_what_a_run_left_out_is_said_as_the_run_has_it(run: str) -> None:
    # A record and a trace left out, as PACo's workflow writes them in the run's manifest.
    folder = _copy(run, "left")
    path = OUTPUT_DIR / folder / "run.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["exclusions"] = {"records": ["1.mseed"], "traces": {"2.mseed": [3]}}
    path.write_text(json.dumps(manifest), encoding="utf-8")

    card = client.get(f"/quality/run/{folder}").json()
    overview = client.get(f"/quality/records/overview/{folder}").json()
    left = client.get(f"/quality/records/card/{folder}/1.mseed").json()
    kept = client.get(f"/quality/records/card/{folder}/2.mseed").json()

    records = next(one for one in card["settings"] if one["key"] == "records")
    assert (records["value"], records["detail"], records["origin"]) == (
        "1 of 2",
        "1 left out",
        None,
    )
    assert records["why"] == "left out: 1.mseed; 1 trace of 1 record left out"
    assert [one["status"] for one in overview["cells"]] == ["fail", "pass"]
    assert overview["legend"]["fail"] == "not used"
    assert overview["summary"] == "2 records · 1 within limits · 1 not used · 1 trace left out"
    assert (left["status"], _texts(left)[0]) == ("fail", "Left out of every window.")
    assert _texts(kept)[0] == "Its trace at 3 m left out of the windows."
    assert kept["excluded_traces"] == [3]


def test_a_passive_window_stacks_every_record() -> None:
    job = _wait(
        client.post(
            "/run",
            json={
                "profile": "noise",
                "mode": "passive",
                "overrides": {
                    "masw": {"length": 6, "step": 6},
                    "selection": {"method": "fk", "threshold": 0.0},
                },
                "workers": 1,
            },
        ).json()
    )
    assert job["state"] == "succeeded"
    card = client.get(f"/quality/run/{job['run']}").json()
    assert card["sources"] == {} and card["reach"] is None
    # Its settings in a passive line's order: no shots; the filter off, as by default, not said.
    assert [one["key"] for one in card["settings"]] == [
        "windows",
        "records",
        "slicing",
        "selection",
        "whitening",
        "normalization",
        "stacking",
        "band",
        "curves",
        "profiles",
    ]
    said = {one["key"]: (one["label"], one["value"], one["detail"]) for one in card["settings"]}
    assert said["slicing"] == ("Segments", "1 s", "every 1 s")
    assert said["selection"] == ("Segment selection", "threshold 0", "")
    assert said["stacking"] == ("Stacking", "phase-weighted", "")
    xmid = card["windows"][0]["xmid"]

    sources = client.get(f"/quality/sources/{job['run']}/{xmid}").json()

    assert sources["passive"] is True and sources["shots"] == []
    assert _texts(sources)[1] == "On a passive line, every record serves every window."
    # Its stacked correlations' spectra, as the job saved them: each trace's, 0 to 1.
    spectra = client.get(f"/quality/dispersion/spectrum/{job['run']}/{xmid}").json()
    assert len(spectra["amplitude"]) == len(spectra["positions"]) > 1
    assert {len(one) for one in spectra["amplitude"]} == {len(spectra["freqs"])}
    assert max(max(one) for one in spectra["amplitude"]) == 1.0 and spectra["band_hz"] is None
    # Its fk selection, as the job saved it: every segment's ratio, kept or not; measured on its
    # card, in its table, not said again in a sentence.
    selection = client.get(f"/quality/dispersion/selection/{job['run']}/{xmid}").json()
    assert selection["threshold"] == 0.0 and selection["segments"] == len(selection["ratios"]) > 0
    assert selection["kept_count"] == sum(selection["kept"])
    window = client.get(f"/quality/dispersion/card/{job['run']}/{xmid}").json()
    assert not any("fk selection" in text for text in _texts(window))
    metrics = _measures(window)
    assert metrics["fk_segments"]["value"] == selection["segments"]
    assert metrics["fk_kept"]["value"] == round(selection["kept_share"], 4)
    # Against sigpipe's limits: the share kept; the stacked correlations measured as a record
    # is, from the virtual source, as the job saved them.
    limits = SignalLimits()
    assert metrics["fk_kept"]["threshold"] == limits.min_fk_kept_share
    assert metrics["fk_kept"]["of"] == "selection"
    snr = metrics["snr_db"]
    assert snr["of"] == "signal" and snr["threshold"] == limits.min_snr_db
    assert "the virtual source's own aside" in snr["over"]
    assert {"lateral_coherence", "usable_band_hz", "dead_traces"} <= set(metrics)


def test_a_records_card_shows_its_measures_against_their_limits(run: str) -> None:
    overview = client.get(f"/quality/records/overview/{run}").json()

    assert overview["summary"] == "2 records · 2 within limits"
    # Measured by the job, beside each preprocessed record.
    assert len(list((OUTPUT_DIR / run).glob("records/*/SignalMeasures_0000.json"))) == 2
    cells = overview["cells"]
    assert [(one["key"], one["x"]) for one in cells] == [("1.mseed", -2.0), ("2.mseed", 13.0)]
    # The synthetic wavelet stands far above its noise.
    assert all(one["status"] == "pass" and one["value"] > 6 for one in cells)
    assert overview["track"]["limit"] == SignalLimits().min_snr_db

    card = client.get(f"/quality/records/card/{run}/1.mseed").json()
    assert card["title"] == "1.mseed · shot at -2 m" and card["status"] == "pass"
    names = [one["name"] for one in card["measures"]]
    # Its spectra measured as a passive record's: every line alike.
    assert names[:5] == [
        "dead_traces",
        "clipped_traces",
        "nan_traces",
        "spectral_outliers",
        "rms_outliers",
    ]
    assert card["windows"] == ["xmid_2.50", "xmid_5.50", "xmid_8.50"]
    # Its measures in their tables, by object; its sentences, what they do not say.
    assert {one["of"] for one in card["measures"]} == {"signal", "spectrum"}
    assert _texts(card) == ["Used by the 3 windows centred from 2.5 to 8.5 m."]
    assert client.get(f"/quality/records/card/{run}/nope.mseed").status_code == 404
    # Its spectra, preprocessed, as the job saved them: each trace's, its usable band drawn.
    spectra = client.get(f"/quality/records/spectrum/{run}/1.mseed").json()
    assert len(spectra["positions"]) == len(spectra["amplitude"]) == 12
    assert spectra["freqs"][0] == 0.0 and spectra["band_hz"] is not None
    assert client.get(f"/quality/records/spectrum/{run}/nope.mseed").status_code == 404
    # A run from before the spectra were saved: computed from the saved record, alike.
    saved = OUTPUT_DIR / run / "records" / "2" / "Spectrum_0000.npz"
    kept = saved.read_bytes()
    stored = client.get(f"/quality/records/spectrum/{run}/2.mseed").json()
    saved.unlink()
    try:
        computed = client.get(f"/quality/records/spectrum/{run}/2.mseed").json()
    finally:
        saved.write_bytes(kept)
    assert computed["freqs"] == stored["freqs"] and computed["band_hz"] == stored["band_hz"]
    assert all(
        abs(a - b) <= 0.005
        for one, other in zip(computed["amplitude"], stored["amplitude"], strict=True)
        for a, b in zip(one, other, strict=True)
    )
    assert client.get(f"/quality/dispersion/spectrum/{run}/2.5").status_code == 404  # active


def test_a_records_saved_measures_are_sigpipes(run: str) -> None:
    # One definition (sigpipe's measure_signal): the job's saved measures, value for value, each
    # saying what it covers, within the line's reach (line_reach).
    folder = OUTPUT_DIR / run / "records" / "1"
    saved = json.loads((folder / "SignalMeasures_0000.json").read_text(encoding="utf-8"))["metrics"]
    streams = [
        load_stream([path])[0]
        for path in sorted((OUTPUT_DIR / run).glob("records/*/Stream_0000.hdf5"))
    ]
    positions = [receiver.x for receiver in load_profile("shots", workspace()).receivers]
    reach = line_reach(
        ((one, 0.0) for one in streams), SignalLimits(), max(positions) - min(positions)
    )
    dispersion = json.loads((OUTPUT_DIR / run / "run.json").read_text(encoding="utf-8"))["preset"][
        "dispersion"
    ]
    report = measure_signal(
        load_stream([folder / "Stream_0000.hdf5"])[0],
        SignalLimits(),
        source="shot",
        reach_m=reach,
        spectra=True,
        image_band=(dispersion["fmin"], dispersion["fmax"]),
    )

    measured = [(one["name"], one["value"], one["passed"], one["of"], one["over"]) for one in saved]
    assert measured == [(m.name, m.value, m.passed, m.of, m.over) for m in report.measures]
    snr = next(one for one in saved if one["name"] == "snr_db")
    assert snr["of"] == "signal" and "; in its usable band within the images', " in snr["over"]


def test_a_muted_records_noise_is_measured_before_its_muting(run: str) -> None:
    (path,) = (OUTPUT_DIR / run).glob("records/1/Stream_0000.hdf5")
    stream = load_stream([path])[0]
    limits = SignalLimits()
    # As a muting leaves it: nothing after the slowest arrival, where its noise is measured.
    offsets = np.asarray(stream.acquisition.offsets, dtype=float)
    windows = signal_windows(
        offsets, np.asarray(stream.ts), limits.vg_min, limits.vg_max, limits.pad_s
    )
    assert windows is not None and windows.where.startswith("after the slowest arrival")
    muted = stream.replace(xt=np.where(windows.noise, 0.0, stream.xt))

    def snr(unmuted: tuple[Stream, float] | None = None) -> float | None:
        metrics, _ = signal_metrics(muted, limits, active=True, unmuted=unmuted)
        return next(one.value for one in metrics if one.name == "snr_db")

    own, _ = signal_metrics(stream, limits, active=True)
    # Its noise zeroed, the SNR reads far over the record's own.
    own_snr = next(one.value for one in own if one.name == "snr_db") or 0.0
    assert (snr() or 0.0) > own_snr + 20
    assert snr((stream, 0.0)) == next(one.value for one in own if one.name == "snr_db")
    # The record before its muting, from its input, for a muted preset only.
    profile = load_profile("shots", workspace())
    windowed = {"masw": {"length": 6, "step": 3}}
    muting = {"muting": {"method": "mute", "vmin": 200.0, "vmax": 1_500.0}}
    on = resolve_preset(make_preset("active", windowed | muting), profile)
    found = before_muting(on, profile, "1.mseed")
    assert found is not None and found[1] == 0.0  # no trigger in its file
    assert found[0].xt.shape == stream.xt.shape
    assert (
        before_muting(resolve_preset(make_preset("active", windowed), profile), profile, "1.mseed")
        is None
    )


def test_a_runs_images_and_picks_are_shown_by_their_measures(run: str) -> None:
    overview = client.get(f"/quality/dispersion/overview/{run}").json()

    assert overview["summary"] == "3 windows · 2 picked by hand · 2 within limits · 1 not picked"
    cells = {one["x"]: one for one in overview["cells"]}
    assert cells[8.5]["status"] == "none" and cells[8.5]["value"] is None
    # A curve picked by hand, as it is; its image by its measures: beyond limits that are
    # information, still within its limits, the warning a line of its own.
    assert cells[2.5]["status"] == "pass" and cells[2.5]["value"] > 0
    image_lines = cells[2.5]["hover"][1:3]
    assert image_lines[0] == "Image: within limits"
    assert image_lines[1].startswith("Warning: ")
    assert cells[2.5]["hover"][3] == "Curve: picked by hand"
    assert (
        cells[2.5]["hover"][4].startswith("M0: ") and "Curve: not picked" in (cells[8.5]["hover"])
    )
    assert cells[2.5]["hover"][5].startswith("λmax / 2 = ")
    # Its modes, a dot each under its cell; none without a curve.
    assert cells[2.5]["modes"] == ["M0"] and cells[8.5]["modes"] == []
    # Its image and its curve apart, as their legends say.
    assert [cells[x]["parts"] for x in (2.5, 8.5)] == [["pass", "hand"], ["pass", "none"]]
    image, curve = overview["parts"]
    assert image["title"] == "Image" and image["legend"] == {"pass": "within limits"}
    assert curve["title"] == "Curve" and curve["legend"]["hand"] == "picked by hand"
    assert curve["legend"]["none"] == "not picked" and "fail" not in curve["legend"]

    card = client.get(f"/quality/dispersion/card/{run}/2.5").json()

    assert card["picked_by"] == "hand" and [one["label"] for one in card["curves"]] == ["M0"]
    # The run's settings are its card's: a window has none of its own.
    assert card["settings"] == []
    low, high = card["band_hz"]
    assert low < 20 < high
    # Its image's measures, and its curve's, measured as sigpipe measures a pick.
    measures = _measures(card)
    assert {"coherent_columns", "competing_ridges"} <= set(measures)
    assert {"sharpness", "on_data", "wavelength_ratio"} <= set(measures)
    assert {measures[name]["of"] for name in ("sharpness", "on_data")} == {"curve"}
    assert card["status"] == "pass"
    assert card["parts"] == [
        {"label": "image", "state": "pass"},
        {"label": "curve", "state": "hand"},
    ]
    assert any(text.startswith("M0 picked by hand: ") for text in _texts(card))
    # Its image's warnings: a sentence each.
    warned = [one["text"] for one in card["sentences"] if one["mark"] == "warn"]
    assert warned and all(text.endswith(".") for text in warned)

    unpicked = client.get(f"/quality/dispersion/card/{run}/8.5").json()
    assert unpicked["status"] == "none" and "Not picked." in _texts(unpicked)


def test_the_line_modes_say_how_each_was_picked_and_its_labels_margin(run: str) -> None:
    folder = _copy(run, "modes")
    window = OUTPUT_DIR / folder / "xmid_2.50"
    # PAC's Auto-pick of the line's modes: M0 and M1 saved, both marked automatic, its history
    # saying each mode's labels.
    image = load_image(window)
    saved = load_curves(window)
    assert saved is not None
    (m0,) = saved
    fs = np.linspace(30.0, 50.0, 11)
    m1 = DispersionCurve(
        fs=fs,
        vs=np.full(fs.size, 380.0),
        mode=Mode(wave="M", number=1),
        acquisition=image.acquisition,
    )
    save_curves(window, image, DispersionCurvesImage(dispersion_curves=(m0, m1)))
    mark_auto(window, [m0.mode, m1.mode])
    labels: dict[str, Any] = {
        "modes": {
            "M0": {"fmin": 8.0, "fmax": 50.0, "margin": 12.5},
            "M1": {"fmin": 30.0, "fmax": 50.0, "margin": 0.4},
        },
        "hand": [],
    }
    for curve in (m0, m1):
        record_pick(window, "auto", curve.mode, {"labels": labels}, curve, None, ())

    texts = _texts(client.get(f"/quality/dispersion/card/{folder}/2.5").json())

    assert any(text.startswith("M0 picked automatically: ") for text in texts)
    assert any(
        text.startswith("Also picked with the line's labels: M1 (11 points") for text in texts
    )
    assert (
        f"Labelled with the line's other windows: M0 at 8{DASH}50 Hz (margin 12.5), M1 at "
        f"30{DASH}50 Hz (margin 0.4)." in texts
    )
    assert any(text.startswith("M1: a label the images leave open") for text in texts)

    # M1 changed by hand: the user's, no label of the line's said for it.
    mark_edited(window, m1.mode)
    texts = _texts(client.get(f"/quality/dispersion/card/{folder}/2.5").json())
    assert any(text.startswith("Also picked by hand: M1") for text in texts)
    assert f"Labelled with the line's other windows: M0 at 8{DASH}50 Hz (margin 12.5)." in texts
    assert not any("leave open" in text for text in texts)


def test_an_older_agents_picks_are_read_from_its_qc_log(run: str) -> None:
    # PACo's first workflow recorded its picks in the run's QC log alone, an attempt's last line
    # its state: a window it picked is automatic until a person changes it; its judgements of a
    # curve it did not pick, and its picks before a reset of the window's picking, are none.
    folder = _copy(run, "agent")
    windows = OUTPUT_DIR / folder
    for record in [
        *windows.glob("xmid_*/picks_edited.json"),
        *windows.glob("xmid_*/picks_auto.json"),
    ]:
        record.unlink()

    def attempt(unit: str, status: str, at: str, triggered_by: str = "initial") -> str:
        line = {
            "version": 2,
            "event": "stage",
            "unit": unit,
            "stage": "picking",
            "attempt": 1,
            "triggered_by": triggered_by,
            "started_at": at,
            "finished_at": at,
            "status": status,
            "how": "tracker",
        }
        return json.dumps(line) + "\n"

    reset = {"version": 2, "event": "reset", "unit": "xmid_5.50", "stages": ["picking"]}
    (windows / "qc_log.jsonl").write_text(
        attempt("xmid_2.50", "running", "2026-11-30T21:10:00Z")
        + attempt("xmid_2.50", "succeeded", "2026-11-30T21:11:00Z")
        + attempt("xmid_5.50", "succeeded", "2026-11-30T21:12:00Z")
        + json.dumps(reset | {"at": "2026-11-30T21:13:00Z"})
        + "\n"
        + attempt("xmid_5.50", "succeeded", "2026-11-30T21:14:00Z", triggered_by="judge")
        # The last line, half written.
        + '{"version": 2, "event": "sta',
        encoding="utf-8",
    )

    by_position = client.get(f"/dispersion_picks_by_position/{folder}").json()
    assert [one["picked_by"] for one in by_position] == ["auto", "hand", None]
    (curve,) = client.get(f"/dispersion_images/{folder}/2.5").json()["curves"]
    assert curve["picked_by"] == "auto"
    card = client.get(f"/quality/dispersion/card/{folder}/2.5").json()
    assert card["picked_by"] == "auto"
    assert any(text.startswith("M0 picked automatically: ") for text in _texts(card))
    overview = client.get(f"/quality/dispersion/overview/{folder}").json()
    assert "1 picked automatically" in overview["summary"]
    settings = {one["key"]: one for one in client.get(f"/quality/run/{folder}").json()["settings"]}
    assert settings["curves"]["why"] == "picked 1 automatically, 1 by hand"
    # Changed by a person after the agent's pick: theirs.
    mark_edited(windows / "xmid_2.50", Mode(wave="M", number=0))
    assert client.get(f"/dispersion_picks_by_position/{folder}").json()[0]["picked_by"] == "hand"


def test_an_inversion_saves_its_measures_beside_it(run: str) -> None:
    # The job saved them beside the window's inversion; Visualization only reads them.
    path = OUTPUT_DIR / run / "xmid_2.50" / "SeismicInversion_Measures_0000.json"
    measures = InversionMeasures.model_validate_json(path.read_text(encoding="utf-8"))
    assert measures.samples_per_chain > 0 and measures.useful_reference == USEFUL_REFERENCE
    saved = path.stat().st_mtime_ns

    overview = client.get(f"/quality/inversion/overview/{run}").json()

    assert overview["summary"].startswith("3 windows · ")
    cells = {one["x"]: one for one in overview["cells"]}
    assert cells[8.5]["status"] == "none" and cells[8.5]["hover"][-1] == "Not inverted"
    assert 0 <= cells[2.5]["value"] <= cells[2.5]["total"]
    assert overview["track"]["kind"] == "depth"
    # The window's own settings, as PAC's inversion page set them.
    card = client.get(f"/quality/inversion/card/{run}/2.5").json()
    settings = {one["key"]: one for one in card["settings"]}
    assert (settings["layers"]["value"], settings["layers"]["detail"]) == ("1", "over a half-space")
    assert settings["depth"]["value"] == "5 m at most"  # the sum of the thickness_max as run
    assert all(one["origin"] == "you" and "spread" not in one for one in settings.values())
    assert path.stat().st_mtime_ns == saved


def test_an_inversion_newer_than_its_measures_shows_none_of_them(run: str) -> None:
    window = OUTPUT_DIR / run / "xmid_5.50"
    path = window / "SeismicInversion_Measures_0000.json"
    saved = path.read_text(encoding="utf-8")
    samples = window / "SeismicInversion_Samples_0000.npz"
    older = samples.stat().st_mtime_ns - 10**9
    os.utime(path, ns=(older, older))

    overview = client.get(f"/quality/inversion/overview/{run}").json()
    card = client.get(f"/quality/inversion/card/{run}/5.5").json()

    cell = next(one for one in overview["cells"] if one["x"] == 5.5)
    assert (cell["status"], cell["hover"][-1]) == (
        "none",
        "Inverted before its measures were saved",
    )
    assert card["inverted"] is False and _texts(card) == [
        "Inverted before its measures were saved with it: invert it again to see them."
    ]
    assert (
        path.read_text(encoding="utf-8") == saved and path.stat().st_mtime_ns == older
    )  # never measured here
    path.write_text(saved, encoding="utf-8")


def test_what_an_older_inversion_lacks_is_neither_shown_nor_made(run: str) -> None:
    window = OUTPUT_DIR / run / "xmid_5.50"
    path = window / "SeismicInversion_Measures_0000.json"
    saved, band = (
        path.read_text(encoding="utf-8"),
        (window / VS_SPREAD_FILE).read_text(encoding="utf-8"),
    )
    # As an older inversion saved its measures: the depth read against a prior, neither the
    # interfaces nor the band of the models' Vs.
    older = json.dumps(
        json.loads(saved) | {"useful_reference": "curve", "useful_depth_m": 0.123, "interfaces": []}
    )
    path.write_text(older, encoding="utf-8")
    (window / VS_SPREAD_FILE).unlink()

    card = client.get(f"/quality/inversion/card/{run}/5.5").json()
    section = client.get(f"/inversion/velocity_section/{run}").json()

    # Visualization only reads: none of them shown, none made.
    profile = card["profile"]
    assert profile["informed"] is None and profile["interfaces"] == []
    assert profile["spread_depths"] == [] and profile["uncertainty"] == []
    assert not any(text.startswith("The data inform") for text in _texts(card))
    column = next(one for one in section["windows"] if one["x"] == 5.5)
    assert column["informed"] is None
    assert not (window / VS_SPREAD_FILE).exists() and path.read_text(encoding="utf-8") == older
    path.write_text(saved, encoding="utf-8")
    (window / VS_SPREAD_FILE).write_text(band, encoding="utf-8")


def test_the_figures_a_run_saved_are_listed_and_served_as_they_are(run: str) -> None:
    names = client.get(f"/quality/run_figures/{run}").json()

    # The jobs' sections, each smoothed along the line too, then their pseudo-section
    # comparisons, each by wavelength too.
    assert {
        "SeismicInversion_VelocitySection_0000.png",
        "SeismicInversion_VelocitySection_0000_lateralsmooth.png",
        "SeismicInversion_PseudoSectionComparison_0000_M0.png",
        "SeismicInversion_PseudoSectionComparison_0000_M0_wavelength.png",
        "PetroInversion_Section_0000.png",
        "PetroInversion_Section_0000_lateralsmooth.png",
        # The line at a glance.
        "SeismicInversion_LineSummary_0000.png",
    } <= set(names)
    sections = names.index("SeismicInversion_VelocitySection_0000.png")
    assert sections < names.index("SeismicInversion_PseudoSectionComparison_0000_M0.png")
    served = client.get(f"/quality/run_figure/{run}/{names[0]}")
    assert served.status_code == 200 and served.headers["content-type"] == "image/png"
    # Nothing else of the run's folder.
    assert client.get(f"/quality/run_figure/{run}/run.json").status_code == 404


def test_a_windows_and_a_records_figures_are_listed_and_served(run: str) -> None:
    manifest = json.loads((OUTPUT_DIR / run / "run.json").read_text(encoding="utf-8"))
    record = manifest["records"][0]["name"]

    # A record's preprocessed traces and its spectrum; a window's processing figures, not its
    # inversion's.
    assert client.get(f"/quality/run_figures/{run}?record={record}").json() == [
        "Spectrum_0000.png",
        "Stream_0000.png",
    ]
    served = client.get(f"/quality/run_figure/{run}/Stream_0000.png?record={record}")
    assert served.status_code == 200 and served.headers["content-type"] == "image/png"
    assert client.get(f"/quality/run_figures/{run}?xmid=2.5").json() == [
        "DispersionImage_0000.png",
        "PetroInversion_Window_0000.png",
    ]
    assert client.get(f"/quality/run_figures/{run}?record=nothing.dat").status_code == 404
    # An active window stacks images, not correlations: no gather of them.
    assert client.get(f"/quality/dispersion/gather/{run}/2.5").status_code == 404


def test_each_card_says_the_settings_it_ran_with(run: str) -> None:
    manifest = json.loads((OUTPUT_DIR / run / "run.json").read_text(encoding="utf-8"))
    record = manifest["records"][0]["name"]

    cards = {
        "record": client.get(f"/quality/records/card/{run}/{record}").json(),
        "window": client.get(f"/quality/dispersion/card/{run}/2.5").json(),
        "inversion": client.get(f"/quality/inversion/card/{run}/2.5").json(),
        "petro": client.get(f"/quality/petro/card/{run}/2.5").json(),
    }

    labels = {kind: [one["label"] for one in card["settings"]] for kind, card in cards.items()}
    # A record and a window run with the run's settings, its card's; an inversion and a soil
    # column with their own.
    assert labels["record"] == labels["window"] == []
    assert labels["inversion"] == [
        "Layers",
        "Vs bounds",
        "Thinnest layer",
        "Deepest interface",
        "Vs drop",
        "Sampling",
    ]
    assert labels["petro"] == ["Silex model"]
    origins = {one["origin"] for card in cards.values() for one in card["settings"]}
    assert origins == {"you"}


def test_an_inversion_card_shows_the_model_its_fit_and_its_chains(run: str) -> None:
    card = client.get(f"/quality/inversion/card/{run}/2.5").json()

    assert card["inverted"] is True and card["title"] == "xmid 2.5 m · 1 layer over a half-space"
    assert card["parameters"]["n_layers"] == 2
    # No trial runs: the chains' moves follow the posterior.
    assert card["tuning"] == [] and card["step_factor"] is None
    assert len(card["acceptance"]) == PARAMETERS["n_chains"]
    # The layers given: no moves of a layer count, nor tempered copies.
    assert card["moves"] == {} and card["move_steps"] == {} and card["exchanges"] is None
    # The acceptance among the measures, the chains' median: reported, the layers given.
    acceptance = [one for one in card["measures"] if one["name"] == "acceptance"]
    assert [(one["threshold"], one["unit"]) for one in acceptance] == [(None, "%")]
    profile = card["profile"]
    # The ensemble by default: each depth's median of the kept models; its fit named.
    assert profile["model"] == "ensemble" and profile["tops"][0] == 0
    assert any(
        text.startswith(("The median of the ensemble fits", "The median of the ensemble misfits"))
        for text in _texts(card)
    )
    assert len(profile["tops"]) == len(profile["vs"]) <= 401
    # The kept models' 10th and 90th percentiles at each depth (sigpipe's band, every 5 cm), as
    # the curve's band.
    depths = profile["spread_depths"]
    assert 0 < len(depths) == len(profile["spread_low"]) == len(profile["spread_high"]) <= 400
    assert depths[0] == 0.025 and depths[-1] < profile["bottom"]
    assert all(
        low <= high for low, high in zip(profile["spread_low"], profile["spread_high"], strict=True)
    )
    # Their relative uncertainty U at the same depths, %.
    assert len(profile["uncertainty"]) == len(depths)
    assert all(one >= 0 for one in profile["uncertainty"])
    # Where they place interfaces, % of them per 0.5 m from the surface down.
    assert profile["interface_dz"] == 0.5 and profile["interfaces"]
    assert all(0 <= one <= 100 for one in profile["interfaces"])
    assert profile["deepest_top"] == 5.0 and profile["bottom"] > 0
    curve = card["curve"]
    assert curve["label"] == "M0" and len(curve["observed_fs"]) == len(curve["observed_vs"]) > 0
    assert len(curve["predicted_fs"]) > 0
    # The kept models' spread around it, as the saved density figure draws it: their 10th and
    # 90th percentiles at the picked frequencies.
    assert 0 < len(curve["spread_fs"]) == len(curve["spread_low"]) == len(curve["spread_high"])
    assert all(
        low <= high for low, high in zip(curve["spread_low"], curve["spread_high"], strict=True)
    )
    rows = [row["parameter"] for row in card["convergence"]]
    # Vs at the depths the curve resolves first, where the chains are judged; then the layers'
    # own values, the noise factor.
    watched = [name for name in rows if name.startswith("vs@")]
    assert watched and rows == [*watched, "vs1", "vs2", "thick1", "noise"]
    vs1 = card["convergence"][rows.index("vs1")]
    # The resulting model beside its prior: the posterior's median within its middle 80 %.
    assert vs1["prior"] == [100, 400] and 100 <= vs1["low"] <= vs1["median"] <= vs1["high"] <= 400
    assert vs1["step"] > 0 and vs1["step_unit"] == ""  # m/s, as the layer's own
    assert card["figures"] == ["marginals", "density_curves", "dispersion_image", "chains"]
    # The median of the ensemble alone said: no layered median.
    assert not any(text.startswith("Layered median") for text in _texts(card))
    best = client.get(f"/quality/inversion/card/{run}/2.5?model=best").json()
    assert best["profile"]["model"] == "best"
    assert client.get(f"/quality/inversion/card/{run}/2.5?model=nope").status_code == 422
    unmodelled = client.get(f"/quality/inversion/card/{run}/8.5").json()
    assert unmodelled["inverted"] is False and _texts(unmodelled) == ["Not inverted."]

    chains = client.get(f"/quality/inversion/chains/{run}/2.5").json()
    assert [one["parameter"] for one in chains["traces"]] == rows
    per_chain = card["samples_per_chain"]
    for traces in chains["traces"]:
        assert len(traces["chains"]) == PARAMETERS["n_chains"]
        assert all(len(chain) == -(-per_chain // traces["step"]) for chain in traces["chains"])
        assert all(len(chain) <= 400 for chain in traces["chains"])
    vs1 = next(one for one in chains["marginals"] if one["parameter"] == "vs1")
    assert (vs1["low"], vs1["high"]) == (100, 400)
    assert all(len(counts) == 40 for counts in vs1["counts"])
    assert sum(map(sum, vs1["counts"])) == per_chain * PARAMETERS["n_chains"]
    assert client.get(f"/quality/inversion/chains/{run}/8.5").status_code == 404

    figure = client.get(f"/quality/inversion/figure/{run}/2.5/marginals")
    assert figure.status_code == 200 and figure.headers["content-type"] == "image/png"
    assert client.get(f"/quality/inversion/figure/{run}/2.5/stream").status_code == 422


def test_a_petrophysical_inversion_shows_its_soil_column_and_fit(run: str) -> None:
    overview = client.get(f"/quality/petro/overview/{run}").json()

    (model,) = client.get("/petro_inversion/models").json()
    assert overview["summary"].startswith(f"3 windows · soil model {model} · ")
    cells = {one["x"]: one for one in overview["cells"]}
    assert cells[8.5]["status"] == "none" and cells[2.5]["value"] > 0

    card = client.get(f"/quality/petro/card/{run}/2.5").json()
    (setting,) = card["settings"]
    assert setting["value"] == model and setting["detail"].startswith("trained on ")
    assert setting["origin"] == "you"
    assert card["model"] == model and card["fit"]["model"] == "petro"
    column = card["column"]
    assert len(column["soils"]) == len(column["thicknesses_m"]) == len(column["ns"])
    assert column["water_table_m"] > 0
    assert card["curve"]["label"] == "M0" and len(card["curve"]["predicted_fs"]) > 0
    # Its fit and its water table against sigpipe's soil limits.
    assert card["measures"] and card["status"] in ("pass", "note")
    assert any(text.startswith("Soil column, top down: ") for text in _texts(card))


def test_a_unit_beyond_a_limit_that_is_information_stays_within_its_limits() -> None:
    def measure(name: str, value: float, threshold: float) -> Measure:
        return Measure(name=name, value=value, threshold=threshold, bound="max", passed=False)

    # The coherent band at the image's top, a second ridge: information, said as warnings.
    warned = [measure("band_at_fmax", 1.0, 0.0), measure("competing_ridges", 0.75, 0.7)]
    assert measured_status(warned) == "pass"
    assert state_lines("pass", warned) == [
        "Within limits",
        "Warning: coherent band at the highest frequency, second ridge",
    ]
    # A ridge at the velocity range's top: beyond a limit.
    assert measured_status([*warned, measure("ridge_at_vmax", 0.5, 0.2)]) == "note"
    # Nothing against a limit: no state.
    assert measured_status([Measure(name="pulse_s", value=0.02, passed=True)]) == "none"


def test_an_unknown_folder_is_not_found() -> None:
    for path in (
        "run/nope",
        "sources/nope/2.5",
        "records/overview/nope",
        "dispersion/overview/nope",
        "dispersion/card/nope/2.5",
        "inversion/overview/nope",
        "inversion/card/nope/2.5",
        "petro/overview/nope",
        "petro/card/nope/2.5",
        "inversion/overview/..%2F..%2Fetc",
    ):
        assert client.get(f"/quality/{path}").status_code == 404, path


def test_a_curves_points_past_the_images_lines_are_measured() -> None:
    # Under λmin (two spacings, 2 m) the aliasing zone, over λmax (three window lengths, 15 m)
    # beyond the window's reach: measured on the curve. A point on each, a hair past it in
    # float32, is within it.
    receivers = tuple(Coordinate(x=2.0 + k, y=0.0, z=0.0) for k in range(6))
    curve = DispersionCurve(
        # 200 m, 15.0000004 m, 12 m, 3.2 m, 1.9999998 m, 1.5 m
        fs=np.array([1.0, 6.666666507720947, 10, 50, 75.00000762939453, 100], dtype=np.float32),
        vs=np.array([200.0, 100, 120, 160, 150, 150], dtype=np.float32),
        mode=Mode(wave="M", number=0),
        acquisition=LinearAcquisition(source=Coordinate(x=0.0, y=0.0, z=0.0), receivers=receivers),
        type=VelocityType.PHASE,
    )

    # Its image's grid: the pick measured on it (sigpipe's measure_curve).
    fs, vs = np.arange(1.0, 101.0), np.arange(50.0, 301.0)
    image = DispersionImage(
        fv_map=np.full((fs.size, vs.size), 0.5),
        fs=fs,
        vs=vs,
        type=VelocityType.PHASE,
        acquisition=curve.acquisition,
    )

    metrics = {one.name: one for one in curve_metrics(image, curve, CurveLimits())}

    for name in ("aliased_points", "beyond_reach_points"):
        assert metrics[name].value == 0.167 and not metrics[name].passed
        assert metrics[name].of == "curve" and metrics[name].over.startswith("the curve's 6 points")


def test_an_inversion_whose_data_chose_the_layers_shows_how_its_chains_moved(run: str) -> None:
    # On a copy of the run, a window inverted again with the layers chosen by the data: each
    # move's acceptance and step, the exchanges between tempered copies, the rows' steps
    # relative to their values.
    folder = _copy(run, "free")
    config = {
        "folder": folder,
        "positions": [2.5],
        "labels": ["M0"],
        "parameters": {"n_iterations": 1_500, "n_chains": 2},
        "n_workers": 1,
    }
    assert _wait(client.post("/inversion/run", json=config).json())["state"] == "succeeded"

    card = client.get(f"/quality/inversion/card/{folder}/2.5").json()

    assert {"birth", "death", "vs", "noise"} <= set(card["moves"])
    assert set(card["move_steps"]) == {"interface", "vs", "noise", "shift", "stretch"}
    assert card["exchanges"] is not None
    rows = {row["parameter"]: row for row in card["convergence"]}
    assert all(row["step_unit"] == "%" for name, row in rows.items() if name.startswith("vs@"))
    assert rows["noise"]["step_unit"] == "%" and rows["layers"]["step"] is None
    # The chains' median acceptance: a warning outside 20 to 30 % (their steps aim at 30 %).
    acceptance = [one for one in card["measures"] if one["name"] == "acceptance"]
    assert [(one["threshold"], one["bound"]) for one in acceptance] == [(20, "min"), (30, "max")]


def test_a_filter_is_said_between_the_mute_and_the_dispersion_image(run: str) -> None:
    manifest = read_manifest(OUTPUT_DIR / run)
    assert manifest is not None
    preset = manifest.preset.model_dump(mode="json")
    preset["muting"] = {"method": "mute", "vmin": 100.0, "vmax": 800.0}
    preset["filtering"] = {"method": "iir", "fmin": 5.0, "fmax": 50.0, "order": 4}
    filtered = manifest.model_copy(update={"preset": type(manifest.preset).model_validate(preset)})

    card = {one.key: one for one in processing_settings(filtered)}

    # The active line's order: the mute, then the filter, then the dispersion image and its stack.
    assert list(card) == [
        "windows",
        "records",
        "reach",
        "mute",
        "filtering",
        "band",
        "image_stacking",
    ]
    assert (card["mute"].value, card["filtering"].label, card["filtering"].value) == (
        f"100{DASH}800 m/s",
        "Filter",
        f"5{DASH}50 Hz",
    )
    assert (card["mute"].origin, card["filtering"].origin) == ("you", "you")
