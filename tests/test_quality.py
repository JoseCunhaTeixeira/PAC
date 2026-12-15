"""Visualization's API on a synthetic run (tests/synthetic.py): what a run's files give, stage
by stage (the run's card and its line, the shots each window stacks, records, images and picks,
seismic and petrophysical inversions), each unit by its measures against sigpipe's limits."""

import ast
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, NoReturn, cast

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient
from paco.workflow.record import (
    Choice,
    TriedLength,
    WorkflowRun,
    read_workflow_record,
    write_workflow_record,
)
from sigpipe.algorithms import measures as sigpipe_measures
from sigpipe.algorithms.dispersion.sections import grids_of, pseudo_section
from sigpipe.algorithms.grounds.sections.petro import petro_grid, rock_physics_grid
from sigpipe.algorithms.grounds.sections.velocity import line_section, velocity_grid
from sigpipe.algorithms.inversion.dispersion.petro.catalog import range_gaps
from sigpipe.algorithms.inversion.dispersion.seismic.chains import chain_series, inversion_chains
from sigpipe.algorithms.measures.curve import measure_curve
from sigpipe.algorithms.measures.image import coherent_columns, measure_image
from sigpipe.algorithms.measures.model import measure_inversion, measure_model
from sigpipe.algorithms.measures.pick import measure_pick
from sigpipe.algorithms.measures.signal import line_reach, measure_signal, selection_measures
from sigpipe.algorithms.measures.soil import measure_petro, measure_soil
from sigpipe.algorithms.measures.traces import trace_snrs
from sigpipe.algorithms.records.spectra import stream_spectra
from sigpipe.applications.line.folder import (
    IMAGE_FILE,
    SPECTRA_FILE,
    STREAM_FILE,
    computing,
    load_image,
    window_folder,
    xmid_of,
)
from sigpipe.applications.line.inversion import (
    CHAINS_FILE,
    RESULT_FILE,
    comparison_grids,
    inversion_comparisons,
    inversion_section,
    load_result,
)
from sigpipe.applications.line.manifest import (
    MANIFEST_FILE,
    InversionOutcome,
    PetroOutcome,
    RunManifest,
)
from sigpipe.applications.line.petro import (
    MODEL_FILE,
    PetroComparison,
    petro_comparison,
    petro_models,
    petro_sections,
)
from sigpipe.applications.line.petro import comparison_grids as petro_comparison_grids
from sigpipe.applications.line.picking import (
    CURVES_FILE,
    PseudoSections,
    load_curves,
    pseudo_sections,
    save_curves,
)
from sigpipe.applications.line.processing import LineProcessing, ProcessingMode
from sigpipe.applications.line.products import PRODUCTS, load_product, save_line, unsaved
from sigpipe.figures.style import coordination_number_colors, soil_colors
from sigpipe.objects.acquisition.window import Windowing
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.dispersion.picking import Box
from sigpipe.objects.grounds.petro_model import PetroGrid
from sigpipe.objects.grounds.sections import LineSection, RockPhysicsGrid
from sigpipe.objects.inversion.chains import (
    DEPTH_SERIES_PREFIX,
    LAYER_COUNT,
    LAYER_SHEAR_VELOCITY_PREFIX,
    LAYER_THICKNESS_PREFIX,
    NOISE_FACTOR,
)
from sigpipe.objects.measures.limits import SignalLimits
from sigpipe.objects.measures.report import (
    CurveReport,
    ImageReport,
    Measure,
    ModelReport,
    SignalReport,
    SoilReport,
    report_path,
    reported,
)
from sigpipe.objects.records.selection import Selection
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.dispersion import DispersionPhaseShift
from sigpipe.pipelines.steps.records import (
    FilterIIR,
    Mute,
    SelectionFK,
    Shift,
    WhitenOnebit,
    WhitenOnebitApodized,
)
from sigpipe.running.tasks import Stopped

from pac.api.main import app
from pac.bookkeeping import history
from pac.bookkeeping.changes import record_pick
from pac.bookkeeping.history import CHANGES_FILE, read_changes
from pac.bookkeeping.origin import EDITS_FILE, auto_at, mark_auto, mark_edited
from pac.io.dispersion_images import pick_box
from pac.io.paths import PROCESSING_DIR
from pac.io.petro_inversion import get_petro_section, get_rock_physics_section
from pac.io.quality.files import run_manifest, shot_distances
from pac.io.quality.petro import CONFIG_FILE
from pac.io.quality.runs import (
    SETTING_MARGIN_FRACTION,
    TRIAL_FIGURE,
    processing_settings,
    trial_figure,
)
from pac.io.quality.settings import step_words
from pac.io.quality.view import DASH, INFORMATION, measured_status, state_lines, xmid_text
from pac.models.inversion import InversionRunConfig
from pac.models.petro_inversion import PetroInversionRunConfig
from pac.models.visualization import ThinnedProfile
from pac.runners.inversion import run_inversion, run_petro_inversion
from pac.views import thinned_profile

from .growing import computed_so_far, finish_window
from .synthetic import BUNDLED_MODEL, ZIP, processing, silex_model_zip
from .workflow import OWN_WINDOW, as_workflow_run, own_shots_and_window

client = TestClient(app)

BOX: dict[str, Any] = {
    "min_frequency_hz": 10,
    "max_frequency_hz": 60,
    "min_velocity_m_per_s": 100,
    "max_velocity_m_per_s": 400,
    "mode": 0,
}
# A layer 1 to 5 m thick over the half-space, each Vs 100 to 400 m/s; two short chains.
PRIOR = {
    "kind": "fixed",
    "layers": [
        {"max_shear_velocity_m_per_s": 400, "max_thickness_m": 5},
        {"max_shear_velocity_m_per_s": 400, "min_thickness_m": None, "max_thickness_m": None},
    ],
}
SAMPLING = {"iteration_count": 1_000, "burn_in_count": 100, "chain_count": 2}
# What a view answers where only the run's Measure saves what it reads: a line's product not saved
# since its windows changed, a window's chains or a record's spectra saved before they were.
NOT_SAVED = {"detail": "Not saved yet. Measure the run to save it.", "needs_measuring": True}
# The line's views, each read from one of the line's products.
LINE_ROUTES = (
    "/dispersion/{folder}/pseudo_sections/0",
    "/inversion/{folder}/velocity_section",
    "/inversion/{folder}/velocity_section?lateral_smoothing=true",
    "/inversion/{folder}/pseudo_section_comparison/0",
    "/petro_inversion/{folder}/soil_section",
    "/petro_inversion/{folder}/soil_section?lateral_smoothing=true",
    "/petro_inversion/{folder}/shear_modulus_section",
    "/petro_inversion/{folder}/shear_velocity_section?lateral_smoothing=true",
    "/petro_inversion/{folder}/pseudo_section_comparison",
)
# sigpipe's measures and the line's builders: a view calling one computes what sigpipe saved.
COMPUTING = (
    measure_signal,
    selection_measures,
    line_reach,
    trace_snrs,
    measure_image,
    coherent_columns,
    measure_pick,
    measure_curve,
    measure_inversion,
    measure_model,
    measure_petro,
    measure_soil,
    stream_spectra,
    pseudo_section,
    line_section,
    velocity_grid,
    comparison_grids,
    petro_comparison_grids,
    grids_of,
    petro_models,
    petro_grid,
    rock_physics_grid,
    range_gaps,
    chain_series,
    inversion_chains,
    pseudo_sections,
    inversion_section,
    inversion_comparisons,
    petro_sections,
    petro_comparison,
)


def _wait(job: dict[str, Any]) -> dict[str, Any]:
    for _ in range(600):
        job = client.get(f"/jobs/{job['id']}").json()
        if job["state"] not in ("queued", "running"):
            return job
        time.sleep(0.5)
    raise AssertionError("the job did not end")


def _texts(card: dict[str, Any]) -> list[str]:
    return [sentence["text"] for sentence in card["sentences"]]


def _measures(card: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """A card's measures by name."""
    return {one["name"]: one for one in card["measures"]}


def _computing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """sigpipe's measures and the line's builders made to raise wherever they are bound (a
    module importing one holds its own name for it): a view that computed fails."""

    def computed(*_: object, **__: object) -> NoReturn:
        raise AssertionError("A view computed")

    for module in list(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith(("sigpipe", "pac")):
            continue
        for name, value in list(vars(module).items()):
            if any(value is one for one in COMPUTING):
                monkeypatch.setattr(module, name, computed)


def _reports(folder: str) -> dict[str, str]:
    """Every report run `folder` holds, by its path in the run, as written."""
    run_folder = PROCESSING_DIR / folder
    return {
        str(path.relative_to(run_folder)): path.read_text(encoding="utf-8")
        for path in sorted(run_folder.rglob("*_Report_*.json"))
    }


def _copy(run: str, suffix: str) -> str:
    """A copy of run `run`, for a test that changes its files."""
    folder = f"{run}-{suffix}"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    return folder


@pytest.fixture(scope="module")
def run() -> str:
    """shots processed in three windows, mode 0 picked in two, both inverted, seismically and with
    the bundled Silex model; its processing folder."""
    request = {
        "profile": "shots",
        "processing": processing("active", receiver_count=6, receiver_step=3),
        "workers": 2,
    }
    job = _wait(client.post("/jobs/processing", json=request).json())
    assert job["state"] == "succeeded"
    folder: str = job["run"]
    for xmid_m in (2.5, 5.5):
        assert (
            client.post(f"/dispersion/{folder}/windows/{xmid_m}/picks/box", json=BOX).status_code
            == 200
        )
    config = {
        "folder": folder,
        "positions_m": [2.5, 5.5],
        "modes": [0],
        "prior": PRIOR,
        "sampling": SAMPLING,
        "workers": 2,
    }
    assert _wait(client.post("/jobs/inversion", json=config).json())["state"] == "succeeded"
    petro = {
        "folder": folder,
        "positions_m": [2.5, 5.5],
        "model_name": BUNDLED_MODEL,
        "workers": 2,
    }
    assert _wait(client.post("/jobs/petro_inversion", json=petro).json())["state"] == "succeeded"
    return folder


def test_the_runs_are_listed_by_profile(run: str) -> None:
    profiles = {one["profile"]: one for one in client.get("/runs").json()}

    # Every profile, with its runs or none.
    assert set(profiles) >= {"shots", "noise"}
    assert profiles["noise"]["runs"] == [] and profiles["noise"]["record_kind"] == "field"
    entry = next(one for one in profiles["shots"]["runs"] if one["folder"] == run)
    assert entry["mode"] == "active" and entry["window_count"] == 3 and "made_by" not in entry
    assert entry["window_receiver_count"] == 6  # receivers, as the run's form set them
    started = [one["started_at"] for one in profiles["shots"]["runs"]]
    assert started == sorted(started, reverse=True)  # the newest first


def test_a_run_cards_windows_are_the_receivers_sigpipe_built_them_of(run: str) -> None:
    # A window built on receivers no rule of the run's windowing gives (as a line of uneven
    # spacing, or a window of its own): drawn on its window.json's receivers, as sigpipe built it.
    folder = _copy(run, "receivers")
    path = PROCESSING_DIR / folder / "xmid_5.50" / "window.json"
    window = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(window | {"receiver_indices": [4, 5, 6, 7]}), encoding="utf-8")

    card = client.get(f"/runs/{folder}").json()

    ends = {one["xmid_m"]: (one["first_x_m"], one["last_x_m"]) for one in card["windows"]}
    assert ends == {2.5: (0.0, 5.0), 5.5: (4.0, 7.0), 8.5: (6.0, 11.0)}


def test_a_run_card_says_who_set_each_setting(run: str) -> None:
    card = client.get(f"/runs/{run}").json()

    assert (card["profile"], card["record_kind"]) == ("shots", "field")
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
    # Its parameters apart, each a line of its tile.
    assert (windows["value"], windows["details"]) == (
        "6 receivers (5 m)",
        ["every 3 receivers (3 m)", "3 windows"],
    )
    # Set on PAC's pages, the user's: no reason said (only the workflow says why).
    assert (windows["origin"], windows["why"]) == ("you", "")
    # The phase shift as the preset has it: the preset's.
    band = settings["band"]
    assert (band["label"], band["origin"], band["why"]) == ("Dispersion image", "default", "")
    assert (band["value"], band["details"]) == (f"0{DASH}100 Hz", [f"1{DASH}1000 m/s"])
    assert (settings["reach"]["label"], settings["reach"]["value"]) == (
        "Shots used",
        "any distance",
    )
    records = settings["records"]
    assert (records["value"], records["details"], records["origin"]) == (
        "2 of 2",
        ["all used"],
        "default",
    )
    assert records["why"] == "every record, none left out"
    # The curves: how many windows were picked, and how, no one named.
    curves = settings["curves"]
    assert (curves["value"], curves["details"], curves["origin"]) == (
        "2 of 3",
        ["windows picked"],
        None,
    )
    assert curves["why"] == "picked 2 by hand"
    profiles = settings["profiles"]
    assert (profiles["label"], profiles["value"], profiles["details"]) == (
        "Vs profiles",
        "2 of 3",
        ["windows inverted"],
    )
    # The line: every receiver, both shots, each window's first and last receivers.
    assert card["receiver_positions_m"] == [float(x_m) for x_m in range(12)]
    assert card["source_positions_m"] == {"1.mseed": -2.0, "2.mseed": 13.0}
    assert [(one["xmid_m"], one["first_x_m"], one["last_x_m"]) for one in card["windows"]] == [
        (2.5, 0.0, 5.0),
        (5.5, 3.0, 8.0),
        (8.5, 6.0, 11.0),
    ]
    stages = {one["key"]: (one["done"], one["total"]) for one in card["stages"]}
    assert stages == {"records": (2, 2), "dispersion": (2, 3), "inversion": (2, 3), "petro": (2, 3)}


def test_a_window_says_which_shots_it_stacks(run: str) -> None:
    sources = client.get(f"/visualization/{run}/sources/5.5").json()

    assert (sources["first_x_m"], sources["last_x_m"], sources["receiver_count"]) == (3.0, 8.0, 6)
    assert sources["passive"] is False and sources["record_count"] == 2
    # Each shot stacked with every one of the window's receivers.
    assert [(one["name"], one["use"], one["receiver_count"]) for one in sources["shots"]] == [
        ("1.mseed", "used", 6),
        ("2.mseed", "used", 6),
    ]
    assert _texts(sources) == [
        "Its dispersion image stacks the images of 2 shots. They lie 7.5 m from its center, "
        "1 on its left, 1 on its right."
    ]


def test_a_window_says_why_it_leaves_shots_out(run: str) -> None:
    folder = _copy(run, "reach")
    target = PROCESSING_DIR / folder
    manifest = json.loads((target / "run.json").read_text(encoding="utf-8"))
    manifest["processing"]["windowing"]["max_distance_m"] = 10.0
    manifest["exclusions"] = {"records": ["1.mseed"], "traces": {}}
    (target / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    window = json.loads((target / "xmid_2.50" / "window.json").read_text(encoding="utf-8"))
    for key in ("records", "acquisitions"):
        window[key] = []
    (target / "xmid_2.50" / "window.json").write_text(json.dumps(window), encoding="utf-8")

    sources = client.get(f"/visualization/{folder}/sources/2.5").json()

    shots = {one["name"]: one for one in sources["shots"]}
    # Left out by the run, whoever wrote it there: said as the run has it.
    assert (shots["1.mseed"]["use"], shots["1.mseed"]["why"]) == (
        "excluded",
        "left out of every window",
    )
    assert shots["2.mseed"]["use"] == "far"
    assert shots["2.mseed"]["why"] == "10.5 m from its center, too far (beyond 10 m)"
    # Each reason in full, in its sentence: no hover to say it again.
    assert _texts(sources) == ["Shots not used: 1 farther than 10 m, 1 left out of every window."]
    assert sources["sentences"][0]["detail"] == ""
    card = client.get(f"/runs/{folder}").json()
    reach = next(one for one in card["settings"] if one["key"] == "reach")
    assert reach["value"] == "up to 10 m"
    # The preset bounds none: a bound typed is the user's, not the preset's.
    assert (reach["origin"], reach["why"]) == ("you", "")
    assert card["reach_m"] == [0.0, 10.0]


def test_a_shot_at_an_end_receiver_or_a_bounds_distance_to_rounding_is_said_as_sigpipe_judges(
    run: str,
) -> None:
    # As sigpipe's window_shots judges a shot, within POSITION_MARGIN_M: one at the window's end
    # receiver to a float's rounding is outside the window (not "within the window"), one at the
    # farthest distance's bound to rounding is beyond it (not "too few receivers").
    folder = _copy(run, "rounding")
    target = PROCESSING_DIR / folder
    window = json.loads((target / "xmid_2.50" / "window.json").read_text(encoding="utf-8"))
    for key in ("records", "acquisitions"):
        window[key] = []
    (target / "xmid_2.50" / "window.json").write_text(json.dumps(window), encoding="utf-8")
    manifest = json.loads((target / "run.json").read_text(encoding="utf-8"))
    # Shot 2 lies 10.5 m from the window's middle; shot 1 moved onto its first receiver.
    manifest["processing"]["windowing"]["max_distance_m"] = 10.5 + 1e-9
    receivers = manifest["profile"]["receivers"]
    (first,) = (one for one in manifest["profile"]["records"] if one["name"] == "1.mseed")
    first["source"]["x_m"] = receivers[window["receiver_indices"][0]]["x_m"] + 1e-9
    (target / "run.json").write_text(json.dumps(manifest), encoding="utf-8")

    shots = {
        one["name"]: one["use"]
        for one in client.get(f"/visualization/{folder}/sources/2.5").json()["shots"]
    }

    assert shots == {"1.mseed": "traces", "2.mseed": "far"}


def test_a_farthest_shot_of_a_kilometre_or_more_is_a_bound_as_any_other() -> None:
    # A long line's range as typed, 1_500 m: not "any distance" (as an older sigpipe's stand-in
    # for none, 1_000 m, was read before the runs holding it were converted).
    windowing = Windowing(receiver_count=24, max_distance_m=1_500.0)

    assert shot_distances(windowing) == (0.0, 1_500.0)
    assert shot_distances(windowing.replace(max_distance_m=None)) == (0.0, None)


def test_a_workflow_run_whose_windows_hold_their_own_shot_range_is_said_so(run: str) -> None:
    # A copy of the run as PACo's workflow writes one (its manifest's versions name it): its
    # window at 2.5 m with a shot range of its own, up to 6 m from its middle, stacking the one
    # shot within it.
    folder = _copy(run, "own-range")
    target = PROCESSING_DIR / folder
    manifest = json.loads((target / "run.json").read_text(encoding="utf-8"))
    manifest["versions"] = {"sigpipe": manifest["versions"]["sigpipe"], "PACo": "0.1.0"}
    manifest["windows"][0] |= {"min_distance_m": None, "max_distance_m": 6.0}
    (target / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    path = target / "xmid_2.50" / "window.json"
    window = json.loads(path.read_text(encoding="utf-8"))
    kept = window["records"].index("1.mseed")
    window |= {
        "records": ["1.mseed"],
        "acquisitions": [window["acquisitions"][kept]],
        "receiver_indices_by_record": None,
        "max_distance_m": 6.0,
    }
    path.write_text(json.dumps(window), encoding="utf-8")

    sources = client.get(f"/visualization/{folder}/sources/2.5").json()
    card = client.get(f"/runs/{folder}").json()

    # The window's own range, not the line's: the other shot beyond it.
    shots = {one["name"]: one for one in sources["shots"]}
    assert shots["1.mseed"]["use"] == "used"
    assert shots["2.mseed"]["use"] == "far"
    assert shots["2.mseed"]["why"] == "10.5 m from its center, too far (beyond 6 m)"
    assert _texts(sources)[-1] == "Shots not used: 1 farther than 6 m."
    # The run's card: the ranges told window by window, and no one reach drawn; a choice that is
    # not the preset's, the workflow's.
    settings = {one["key"]: one for one in card["settings"]}
    reach = settings["reach"]
    assert (reach["value"], reach["origin"]) == ("window by window", "workflow")
    assert reach["details"] == [
        "from each window's center",
        "1 of 3 windows with a range of its own",
        "the others any distance",
    ]
    assert card["reach_m"] is None
    # Its length not the preset's, the run's maker's: no reason where its record holds none.
    assert (settings["windows"]["origin"], settings["windows"]["why"]) == ("workflow", "")
    assert settings["band"]["origin"] == "default"


def test_windows_whose_shot_ranges_differ_by_a_floats_noise_hold_one(run: str) -> None:
    # Each window up to 6 m from its middle, the second's range computed: a float's noise past 6.
    folder = _copy(run, "noisy-range")
    path = PROCESSING_DIR / folder / "run.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for window, max_distance_m in zip(manifest["windows"], (6.0, 6.0 + 1e-12, 6.0), strict=True):
        window |= {"min_distance_m": None, "max_distance_m": max_distance_m}
    path.write_text(json.dumps(manifest), encoding="utf-8")

    card = client.get(f"/runs/{folder}").json()

    reach = next(one for one in card["settings"] if one["key"] == "reach")
    assert (reach["value"], reach["details"]) == ("up to 6 m", ["from each window's center"])
    assert card["reach_m"] == [0.0, 6.0]


def test_what_a_run_left_out_is_said_as_the_run_has_it(run: str) -> None:
    # A record and a trace left out, as PACo's workflow writes them in the run's manifest.
    folder = _copy(run, "left")
    path = PROCESSING_DIR / folder / "run.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["exclusions"] = {"records": ["1.mseed"], "traces": {"2.mseed": [3]}}
    path.write_text(json.dumps(manifest), encoding="utf-8")

    card = client.get(f"/runs/{folder}").json()
    overview = client.get(f"/visualization/{folder}/records/overview").json()
    left = client.get(f"/visualization/{folder}/records/1.mseed/card").json()
    kept = client.get(f"/visualization/{folder}/records/2.mseed/card").json()

    records = next(one for one in card["settings"] if one["key"] == "records")
    assert (records["value"], records["details"], records["origin"]) == (
        "1 of 2",
        ["1 left out"],
        None,
    )
    assert records["why"] == "left out: 1.mseed. 1 trace of 1 record left out"
    assert [one["status"] for one in overview["cells"]] == ["fail", "pass"]
    assert overview["legend"]["fail"] == "not used"
    assert overview["summary"] == "2 records · 1 within limits · 1 not used · 1 trace left out"
    assert (left["status"], _texts(left)[0]) == ("fail", "Left out of every window.")
    assert _texts(kept)[0] == "Left out of the windows: its trace at 3 m."
    assert kept["excluded_traces"] == [3]


def test_a_passive_window_stacks_every_record() -> None:
    job = _wait(
        client.post(
            "/jobs/processing",
            json={
                "profile": "noise",
                "processing": processing(
                    "passive",
                    windows={SelectionFK: SelectionFK(threshold=0.0, flip_negatives=True)},
                    receiver_count=6,
                    receiver_step=6,
                ),
                "workers": 1,
            },
        ).json()
    )
    assert job["state"] == "succeeded"
    card = client.get(f"/runs/{job['run']}").json()
    assert card["source_positions_m"] == {} and card["reach_m"] is None
    # Its settings in a passive line's order: no shots; the filter off, as by default, not said;
    # a window's images stacked, one a geometry of its stacked correlations.
    assert [one["key"] for one in card["settings"]] == [
        "windows",
        "records",
        "slicing",
        "selection",
        "whitening",
        "normalization",
        "stacking",
        "band",
        "image_stacking",
        "curves",
        "profiles",
    ]
    said = {one["key"]: (one["label"], one["value"], one["details"]) for one in card["settings"]}
    assert said["slicing"] == ("Segments", "1 s", ["every 1 s"])
    assert said["selection"] == ("Segment selection", "threshold 0", [])
    assert said["stacking"] == ("Stacking", "phase-weighted", [])
    xmid_m = card["windows"][0]["xmid_m"]

    sources = client.get(f"/visualization/{job['run']}/sources/{xmid_m}").json()

    assert sources["passive"] is True and sources["shots"] == []
    assert _texts(sources)[1] == "In a passive profile, every record serves every window."
    # Its stacked correlations' spectra, as the job saved them: each trace's, 0 to 1.
    spectra = client.get(f"/visualization/{job['run']}/dispersion/{xmid_m}/spectra").json()
    assert len(spectra["amplitudes"]) == len(spectra["positions_m"]) > 1
    assert {len(one) for one in spectra["amplitudes"]} == {len(spectra["frequencies_hz"])}
    assert max(max(one) for one in spectra["amplitudes"]) == 1.0
    assert spectra["min_frequency_hz"] is None and spectra["max_frequency_hz"] is None
    # Its fk selection, as the job saved it: every segment's ratio, kept or not; measured on its
    # card, in its table, not said again in a sentence.
    selection = Selection.model_validate(
        client.get(f"/visualization/{job['run']}/dispersion/{xmid_m}/selection").json()
    )
    assert selection.threshold == 0.0 and selection.segment_count > 0
    window = client.get(f"/visualization/{job['run']}/dispersion/{xmid_m}/card").json()
    assert not any("fk selection" in text for text in _texts(window))
    # Measured on its stacked correlations (one stack: every record serves the window alike),
    # beside the virtual source they are taken on.
    (stack,) = window["stacks"]
    assert stack["virtual_source"] is not None
    metrics = _measures(stack)
    assert metrics["fk_segments"]["value"] == selection.segment_count
    assert metrics["fk_kept"]["value"] == round(cast(float, selection.kept_fraction), 4)
    # Against sigpipe's limits: the share kept; the stacked correlations measured as a record
    # is, from the virtual source, as the job saved them.
    limits = SignalLimits()
    assert metrics["fk_kept"]["threshold"] == limits.min_fk_kept_fraction
    assert metrics["fk_kept"]["of"] == "selection"
    snr_measure = metrics["snr_db"]
    assert snr_measure["of"] == "signal" and snr_measure["threshold"] == limits.min_snr_db
    assert "the virtual source's own aside" in snr_measure["over"]
    assert {"lateral_coherence", "usable_band_hz", "dead_traces"} <= set(metrics)


def test_a_records_card_shows_its_measures_against_their_limits(run: str) -> None:
    overview = client.get(f"/visualization/{run}/records/overview").json()

    assert overview["summary"] == "2 records · 2 within limits"
    # Measured by sigpipe as it preprocessed them, each report beside its record.
    assert len(list((PROCESSING_DIR / run).glob("records/*/Stream_Report_0000.json"))) == 2
    cells = overview["cells"]
    assert [(one["key"], one["x_m"]) for one in cells] == [("1.mseed", -2.0), ("2.mseed", 13.0)]
    # The synthetic wavelet stands far above its noise.
    assert all(one["status"] == "pass" and one["value"] > 6 for one in cells)
    assert overview["track"]["limit"] == SignalLimits().min_snr_db

    card = client.get(f"/visualization/{run}/records/1.mseed/card").json()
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
    assert _texts(card) == ["Used by the 3 windows from xmid 2.5 m to xmid 8.5 m."]
    assert client.get(f"/visualization/{run}/records/nope.mseed/card").status_code == 404
    # Its spectra, preprocessed, as the job saved them: each trace's, its usable band drawn.
    spectra = client.get(f"/visualization/{run}/records/1.mseed/spectra").json()
    assert len(spectra["positions_m"]) == len(spectra["amplitudes"]) == 12
    assert spectra["frequencies_hz"][0] == 0.0
    assert spectra["min_frequency_hz"] is not None and spectra["max_frequency_hz"] is not None
    assert client.get(f"/visualization/{run}/records/nope.mseed/spectra").status_code == 404
    # A run from before the spectra were saved: the run's Measure saves them.
    saved = PROCESSING_DIR / run / "records" / "2" / SPECTRA_FILE
    kept = saved.read_bytes()
    saved.unlink()
    try:
        missing = client.get(f"/visualization/{run}/records/2.mseed/spectra")
    finally:
        saved.write_bytes(kept)
    assert (missing.status_code, missing.json()) == (404, NOT_SAVED)
    assert client.get(f"/visualization/{run}/dispersion/2.5/spectra").status_code == 404  # active


def test_a_records_card_shows_its_report(run: str) -> None:
    # Measured by sigpipe as it preprocessed the record (one definition, saved beside it): the
    # card shows its report's measures, value for value, each saying what it covers.
    unit = PROCESSING_DIR / run / "records" / "1" / STREAM_FILE
    report = SignalReport.load(report_path(unit)) if reported(unit) else None
    # An active line's: each trace's distance from the shot and its SNR.
    assert report is not None and report.trace_distances_m is not None
    assert report.trace_snrs_db is not None

    card = client.get(f"/visualization/{run}/records/1.mseed/card").json()

    shown = [(one["name"], one["value"], one["passed"], one["over"]) for one in card["measures"]]
    assert shown == [(m.name, m.value, m.passed, m.over) for m in report.measures]
    snr_measure = next(one for one in report.measures if one.name == "snr_db")
    assert snr_measure.of == "signal" and snr_measure.over is not None
    assert "; in its usable band within the images', " in snr_measure.over


def test_a_runs_images_and_picks_are_shown_by_their_measures(run: str) -> None:
    overview = client.get(f"/visualization/{run}/dispersion/overview").json()

    assert overview["summary"] == "3 windows · 2 picked by hand · 2 within limits · 1 not picked"
    cells = {one["x_m"]: one for one in overview["cells"]}
    assert cells[8.5]["status"] == "none" and cells[8.5]["value"] is None
    # A curve picked by hand, as it is; its image by its measures: beyond limits that are
    # information, still within its limits, the warning a line of its own.
    assert cells[2.5]["status"] == "pass" and cells[2.5]["value"] > 0
    image_lines = cells[2.5]["hover"][1:3]
    assert image_lines[0] == "Image: within limits"
    assert image_lines[1].startswith("Warning: ")
    assert cells[2.5]["hover"][3] == "Curve: picked by hand"
    assert (
        cells[2.5]["hover"][4].startswith("rayleigh_0: ")
        and "Curve: not picked" in (cells[8.5]["hover"])
    )
    assert cells[2.5]["hover"][5].startswith("λmax / 2 = ")
    # Its modes, a dot each under its cell; none without a curve.
    assert cells[2.5]["modes"] == [0] and cells[8.5]["modes"] == []
    # Its image and its curve apart, as their legends say.
    assert [cells[xmid_m]["parts"] for xmid_m in (2.5, 8.5)] == [
        ["pass", "hand"],
        ["pass", "none"],
    ]
    image, curve = overview["parts"]
    assert image["title"] == "Image" and image["legend"] == {"pass": "within limits"}
    assert curve["title"] == "Curve" and curve["legend"]["hand"] == "picked by hand"
    assert curve["legend"]["none"] == "not picked" and "fail" not in curve["legend"]

    card = client.get(f"/visualization/{run}/dispersion/2.5/card").json()

    # What it was made with, as the run's: the preset's shots and band.
    assert [(one["label"], one["origin"]) for one in card["settings"]] == [
        ("Shots used", "default"),
        ("Frequencies", "default"),
        ("Phase velocities", "default"),
    ]
    # Its image's measures, and its curve's, as sigpipe saved them beside them (their reports).
    window = PROCESSING_DIR / run / "xmid_2.50"
    image_file, curves_file = window / IMAGE_FILE, window / CURVES_FILE
    image_report = ImageReport.load(report_path(image_file)) if reported(image_file) else None
    curve_report = CurveReport.load(report_path(curves_file)) if reported(curves_file) else None
    assert image_report is not None and curve_report is not None
    assert [one["name"] for one in card["measures"]] == [
        one.name for one in (*image_report.measures, *curve_report.measures)
    ]
    band = image_report.coherent_band_hz
    assert band is not None and band[0] < 20 < band[1]
    measures = _measures(card)
    assert {"coherent_columns", "competing_ridges"} <= set(measures)
    assert {"sharpness", "on_data_fraction", "wavelength_ratio"} <= set(measures)
    assert {measures[name]["of"] for name in ("sharpness", "on_data_fraction")} == {"curve"}
    assert card["status"] == "pass"
    assert card["parts"] == [
        {"label": "image", "state": "pass"},
        {"label": "curve", "state": "hand"},
    ]
    assert any(text.startswith("rayleigh_0 picked by hand: ") for text in _texts(card))
    # Its image's warnings: a sentence each.
    warned = [one["text"] for one in card["sentences"] if one["mark"] == "warn"]
    assert warned and all(text.endswith(".") for text in warned)

    unpicked = client.get(f"/visualization/{run}/dispersion/8.5/card").json()
    assert unpicked["status"] == "none" and "Not picked." in _texts(unpicked)


def test_the_line_modes_say_how_each_was_picked_and_its_labels_margin(run: str) -> None:
    folder = _copy(run, "modes")
    window = PROCESSING_DIR / folder / "xmid_2.50"
    # PAC's Auto-pick of the line's modes: mode 0 and mode 1 saved, both marked automatic, its
    # history saying each mode's labels.
    image = load_image(window)
    (mode_0,) = load_curves(window)
    frequencies_hz = np.linspace(30.0, 50.0, 11)
    mode_1 = DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=np.full(frequencies_hz.size, 380.0),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=1,
        acquisition=image.acquisition,
        position=image.position,
    )
    save_curves(window, image, (mode_0, mode_1))
    mark_auto(window, wave_type="rayleigh", modes=[mode_0.mode, mode_1.mode])
    labels: dict[str, Any] = {
        "modes": {
            "rayleigh_0": {"min_frequency_hz": 8.0, "max_frequency_hz": 50.0, "margin": 12.5},
            "rayleigh_1": {"min_frequency_hz": 30.0, "max_frequency_hz": 50.0, "margin": 0.4},
        },
        "anchors": [],
    }
    for curve in (mode_0, mode_1):
        record_pick(window, "auto", curve.mode, {"labels": labels}, curve, None, ())

    texts = _texts(client.get(f"/visualization/{folder}/dispersion/2.5/card").json())

    assert any(text.startswith("rayleigh_0 picked automatically: ") for text in texts)
    assert any(
        text.startswith("Also picked automatically: rayleigh_1 (11 points") for text in texts
    )
    assert (
        f"Modes labeled along the line: rayleigh_0 at 8{DASH}50 Hz (margin 12.5), "
        f"rayleigh_1 at "
        f"30{DASH}50 Hz (margin 0.4)." in texts
    )
    assert any(text.startswith("rayleigh_1: the images leave the label open") for text in texts)

    # Mode 1 changed by hand: the user's, no label of the line's said for it.
    mark_edited(window, wave_type="rayleigh", mode=mode_1.mode)
    texts = _texts(client.get(f"/visualization/{folder}/dispersion/2.5/card").json())
    assert any(text.startswith("Also picked by hand: rayleigh_1") for text in texts)
    assert f"Modes labeled along the line: rayleigh_0 at 8{DASH}50 Hz (margin 12.5)." in texts
    assert not any("leave open" in text for text in texts)


def test_a_label_without_its_band_is_said_not_recorded_never_read_from_zero(run: str) -> None:
    folder = _copy(run, "labels-band")
    window = PROCESSING_DIR / folder / "xmid_2.50"
    (mode_0,) = load_curves(window)
    mark_auto(window, wave_type="rayleigh", modes=[mode_0.mode])
    # A record of the line's labels that holds no lowest frequency (as an older PAC wrote it).
    said: dict[str, Any] = {
        "labels": {
            "modes": {"rayleigh_0": {"max_frequency_hz": 50.0, "margin": 3.0}},
            "anchors": [],
        }
    }
    record_pick(window, "auto", mode_0.mode, said, mode_0, None, ())

    texts = _texts(client.get(f"/visualization/{folder}/dispersion/2.5/card").json())

    # Said as it is: no band recorded, none made up for it (not 0 to 50 Hz).
    assert "Modes labeled along the line: rayleigh_0 with no band recorded (margin 3)." in texts
    assert not any(f"0{DASH}50 Hz" in text for text in texts)


def test_an_inversion_saves_its_report_beside_it(run: str) -> None:
    # sigpipe saved it beside the window's inversion; Visualization only reads it.
    path = PROCESSING_DIR / run / "xmid_2.50" / "SeismicInversion_Report_0000.json"
    measures = ModelReport.load(path).inversion
    assert measures.chain_sample_count > 0
    saved = path.stat().st_mtime_ns

    overview = client.get(f"/visualization/{run}/inversion/overview").json()

    assert overview["summary"].startswith("3 windows · ")
    cells = {one["x_m"]: one for one in overview["cells"]}
    assert cells[8.5]["status"] == "none" and cells[8.5]["hover"][-1] == "Not inverted"
    assert 0 <= cells[2.5]["value"] <= cells[2.5]["total"]
    assert overview["track"]["kind"] == "depth"
    # The window's own settings, as PAC's inversion page set them.
    card = client.get(f"/visualization/{run}/inversion/2.5/card").json()
    settings = {one["key"]: one for one in card["settings"]}
    assert (settings["layers"]["value"], settings["layers"]["details"]) == (
        "1",
        ["over a half-space"],
    )
    assert settings["effort"]["details"] == ["100 burn-in", "2 chains"]
    assert settings["depth"]["value"] == "5 m at most"  # the sum of the thickness_max as run
    assert all(one["origin"] == "you" and "spread" not in one for one in settings.values())
    assert path.stat().st_mtime_ns == saved


def test_an_inversion_newer_than_its_report_shows_its_files_and_no_report(run: str) -> None:
    folder = _copy(run, "older-report")
    window = PROCESSING_DIR / folder / "xmid_5.50"
    path = window / "SeismicInversion_Report_0000.json"
    saved = path.read_text(encoding="utf-8")
    older = (window / RESULT_FILE).stat().st_mtime_ns - 10**9
    os.utime(path, ns=(older, older))

    overview = client.get(f"/visualization/{folder}/inversion/overview").json()
    card = client.get(f"/visualization/{folder}/inversion/5.5/card").json()
    measured = client.get(f"/visualization/{run}/inversion/5.5/card").json()

    cell = next(one for one in overview["cells"] if one["x_m"] == 5.5)
    assert (cell["status"], cell["hover"][-1]) == ("none", "No report")
    assert "1 without a report" in overview["summary"].split(" · ")
    assert overview["legend"]["none"] == "not inverted or no report"
    # What its files hold, as its measured card shows it; what only its report holds, not shown.
    assert card["inverted"] is True and card["no_report"] is True and card["status"] == "none"
    assert measured["no_report"] is False
    keys = ("title", "settings", "prior", "sampling", "move_acceptance_fractions", "curves")
    for key in keys:
        assert card[key] == measured[key], key
    assert card["figures"] == measured["figures"] and card["figures"]
    from_report = ("interface_fractions", "informed_depth_m")
    assert {key: value for key, value in card["profile"].items() if key not in from_report} == {
        key: value for key, value in measured["profile"].items() if key not in from_report
    }
    # Not known without its report: none, not an empty list.
    assert card["profile"]["interface_fractions"] is None
    assert card["profile"]["informed_depth_m"] is None
    assert (
        card["measures"]
        == card["convergence"]
        == card["fits"]
        == card["acceptance_fractions"]
        == []
    )
    assert set(_texts(card)) < set(_texts(measured))  # how it ran: here, nothing tuned or fixed
    assert (
        path.read_text(encoding="utf-8") == saved and path.stat().st_mtime_ns == older
    )  # never measured here


def test_what_an_older_inversion_lacks_is_neither_shown_nor_made(run: str) -> None:
    folder = _copy(run, "older-inversion")
    window = PROCESSING_DIR / folder / "xmid_5.50"
    path = window / "SeismicInversion_Report_0000.json"
    saved = path.read_text(encoding="utf-8")
    # As an older inversion still is, once converted: measured without the interfaces its kept
    # models place; and as it was saved, without the band of its models' curves.
    measured = json.loads(saved)
    measured["inversion"] |= {"interface_fractions": []}
    older = json.dumps(measured)
    result = load_result(window)
    assert result is not None
    result.replace(dispersion_spreads=()).save(window / RESULT_FILE)
    path.write_text(older, encoding="utf-8")

    card = client.get(f"/visualization/{folder}/inversion/5.5/card").json()
    # The line's section made of the inversion as it was: not saved until the line is saved
    # again of the older one (as a pick or the Measure job save it).
    assert client.get(f"/inversion/{folder}/velocity_section").json() == NOT_SAVED
    save_line(PROCESSING_DIR / folder)
    section = client.get(f"/inversion/{folder}/velocity_section").json()

    # Visualization only reads: none of them shown, none made.
    profile = card["profile"]
    assert profile["interface_fractions"] == []
    (curve,) = card["curves"]
    assert curve["spread_frequencies_hz"] == curve["spread_low_velocities_m_per_s"] == []
    # The depth informed is the one it measured, as in the run's own card and section.
    current = client.get(f"/visualization/{run}/inversion/5.5/card").json()
    assert profile["informed_depth_m"] == current["profile"]["informed_depth_m"]
    sentences = [text for text in _texts(card) if text.startswith("The data inform")]
    assert sentences == [text for text in _texts(current) if text.startswith("The data inform")]
    assert sentences
    column = next(one for one in section["windows"] if one["position_m"] == 5.5)
    own = client.get(f"/inversion/{run}/velocity_section").json()
    assert column["informed_depth_m"] == next(
        one["informed_depth_m"] for one in own["windows"] if one["position_m"] == 5.5
    )
    after = load_result(window)
    assert after is not None and after.dispersion_spreads == ()
    assert path.read_text(encoding="utf-8") == older


def test_the_figures_a_run_saved_are_listed_and_served_as_they_are(run: str) -> None:
    names = client.get(f"/visualization/{run}/figures").json()

    # The jobs' sections, each smoothed along the line too, then their pseudo-section
    # comparisons, each by wavelength too.
    assert {
        "SeismicInversion_VelocitySection_0000.png",
        "SeismicInversion_VelocitySection_0000_lateralsmooth.png",
        "SeismicInversion_PseudoSectionComparison_0000_rayleigh_0.png",
        "SeismicInversion_PseudoSectionComparison_0000_rayleigh_0_wavelength.png",
        "PetroInversion_Section_0000.png",
        "PetroInversion_Section_0000_lateralsmooth.png",
        # The line at a glance.
        "SeismicInversion_LineSummary_0000.png",
    } <= set(names)
    sections = names.index("SeismicInversion_VelocitySection_0000.png")
    assert sections < names.index("SeismicInversion_PseudoSectionComparison_0000_rayleigh_0.png")
    served = client.get(f"/visualization/{run}/figures/{names[0]}")
    assert served.status_code == 200 and served.headers["content-type"] == "image/png"
    # Nothing else of the run's folder.
    assert client.get(f"/visualization/{run}/figures/run.json").status_code == 404


def test_a_windows_and_a_records_figures_are_listed_and_served(run: str) -> None:
    manifest = json.loads((PROCESSING_DIR / run / "run.json").read_text(encoding="utf-8"))
    record = manifest["records"][0]["name"]

    # A record's preprocessed traces and its spectrum; a window's processing figures, not its
    # inversion's.
    assert client.get(f"/visualization/{run}/figures?record={record}").json() == [
        "Stream_0000.png",
        "TraceSpectra_0000.png",
    ]
    served = client.get(f"/visualization/{run}/figures/Stream_0000.png?record={record}")
    assert served.status_code == 200 and served.headers["content-type"] == "image/png"
    assert client.get(f"/visualization/{run}/figures?xmid_m=2.5").json() == [
        "DispersionImage_0000.png",
        "PetroInversion_Window_0000.png",
    ]
    assert client.get(f"/visualization/{run}/figures?record=nothing.dat").status_code == 404
    # An active window stacks images, not correlations: no gather of them.
    assert client.get(f"/visualization/{run}/dispersion/2.5/gathers").status_code == 404


def test_each_card_says_the_settings_it_ran_with(run: str) -> None:
    manifest = json.loads((PROCESSING_DIR / run / "run.json").read_text(encoding="utf-8"))
    record = manifest["records"][0]["name"]

    cards = {
        "record": client.get(f"/visualization/{run}/records/{record}/card").json(),
        "window": client.get(f"/visualization/{run}/dispersion/2.5/card").json(),
        "inversion": client.get(f"/visualization/{run}/inversion/2.5/card").json(),
        "petro": client.get(f"/visualization/{run}/petro/2.5/card").json(),
    }

    labels = {kind: [one["label"] for one in card["settings"]] for kind, card in cards.items()}
    # A record runs with neither trigger nor mute (the preset's, the run's); a window with the
    # shots it stacks and its image's band; an inversion and a soil column with their own.
    assert labels["record"] == []
    assert labels["window"] == ["Shots used", "Frequencies", "Phase velocities"]
    assert labels["inversion"] == [
        "Layers",
        "Vs bounds",
        "Thinnest layer",
        "Deepest interface",
        "Vs drop",
        "Vp/Vs",
        "Sampling",
    ]
    assert labels["petro"] == ["Silex model"]
    # The window's as the preset has them; what PAC's pages set, the user's; no reason said.
    assert {(one["origin"], one["why"]) for one in cards["window"]["settings"]} == {("default", "")}
    said = {
        (one["origin"], one["why"])
        for kind in ("inversion", "petro")
        for one in cards[kind]["settings"]
    }
    assert said == {("you", "")}


def test_the_cards_say_what_their_reports_judged_at_their_own_limits(run: str) -> None:
    # On a copy of the run, each report as sigpipe saves it at other limits than today's: a
    # normalized RMS allowed 0.01, each chain too short to tell whether they agree (their R-hat
    # within its limit), the depth informed without a limit (as when the data choose the layers),
    # a record's SNR to reach 50 dB.
    folder = _copy(run, "judged")
    window = PROCESSING_DIR / folder / "xmid_2.50"

    def judged(one: Measure) -> Measure:
        if one.name.startswith("normalized_rms_"):
            return one.replace(threshold=0.01, passed=one.value is None or one.value <= 0.01)
        if one.name == "sample_count_per_chain":
            return one.replace(threshold=1_000_000, passed=False)
        if one.name == "informed_depth_m":
            return one.replace(threshold=None, bound=None, passed=True)
        if one.name == "snr_db":
            return one.replace(threshold=50.0, passed=False)
        return one

    path = window / "SeismicInversion_Report_0000.json"
    model = ModelReport.load(path)
    model.replace(
        measures=tuple(map(judged, model.measures)),
        inversion=model.inversion.replace(informed_depth_m=0.5),
        chains_agree=False,
        converged=False,
    ).save(path)
    path = window / "PetroInversion_Report_0000.json"
    soil = SoilReport.load(path)
    soil.replace(measures=tuple(map(judged, soil.measures))).save(path)
    for path in (PROCESSING_DIR / folder / "records").glob("*/Stream_Report_0000.json"):
        signal = SignalReport.load(path)
        signal.replace(measures=tuple(map(judged, signal.measures))).save(path)

    inversion = client.get(f"/visualization/{folder}/inversion/2.5/card").json()
    petro = _texts(client.get(f"/visualization/{folder}/petro/2.5/card").json())
    records = client.get(f"/visualization/{folder}/records/overview").json()

    # Each verdict the report's, said with the limit it was judged at.
    marks = {one["text"]: one["mark"] for one in inversion["sentences"]}
    (fit,) = (text for text in marks if text.startswith("The median of the ensemble"))
    assert fit.startswith("The median of the ensemble does not fit its curve: misfit ")
    assert fit.endswith(" wavelengths, 0.01 allowed.") and marks[fit] == "warn"
    (chains,) = (text for text in marks if text.startswith("Each chain"))
    assert chains.startswith("Each chain holds too few samples to tell whether the chains agree")
    (depth,) = (text for text in marks if text.startswith("The data inform"))
    assert (
        depth.startswith("The data inform the model down to 0.5 m of the ")
        and marks[depth] == "pass"
    )
    (fit,) = (text for text in petro if text.startswith("The soil column"))
    assert fit.startswith("The soil column does not fit its curve: misfit ") and fit.endswith(
        ", 0.01 allowed."
    )
    assert records["track"]["limit"] == 50.0


def test_an_inversion_card_shows_the_model_its_fit_and_its_chains(run: str) -> None:
    card = client.get(f"/visualization/{run}/inversion/2.5/card").json()

    assert card["inverted"] is True and card["title"] == "xmid 2.5 m · 1 layer over a half-space"
    assert len(card["prior"]["layers"]) == 2
    assert len(card["acceptance_fractions"]) == SAMPLING["chain_count"]
    # The layers given: no moves of a layer count, nor tempered copies.
    assert card["move_acceptance_fractions"] == {} and card["move_step_fractions"] == {}
    assert card["exchange_fraction"] is None
    # The acceptance among the measures, the chains' median: reported, the layers given.
    acceptance = [one for one in card["measures"] if one["name"] == "acceptance"]
    assert [(one["threshold"], one["unit"]) for one in acceptance] == [(None, "")]
    profile = card["profile"]
    # The ensemble by default: each depth's median of the kept models; its fit named.
    assert profile["model"] == "ensemble" and profile["top_depths_m"][0] == 0
    assert any(
        text.startswith(("The median of the ensemble fits", "The median of the ensemble misfits"))
        for text in _texts(card)
    )
    assert len(profile["top_depths_m"]) == len(profile["shear_velocities_m_per_s"]) <= 401
    # The kept models' 10th and 90th percentiles at each depth (sigpipe's band, every 5 cm), as
    # the curve's band.
    depths_m = profile["spread_depths_m"]
    low_shear_velocities_m_per_s = profile["spread_low_shear_velocities_m_per_s"]
    high_shear_velocities_m_per_s = profile["spread_high_shear_velocities_m_per_s"]
    assert 0 < len(depths_m) == len(low_shear_velocities_m_per_s) <= 400
    assert len(high_shear_velocities_m_per_s) == len(depths_m)
    assert depths_m[0] == 0.025 and depths_m[-1] < profile["max_depth_m"]
    assert all(
        low_m_per_s <= high_m_per_s
        for low_m_per_s, high_m_per_s in zip(
            low_shear_velocities_m_per_s, high_shear_velocities_m_per_s, strict=True
        )
    )
    # Their relative uncertainty U at the same depths.
    assert len(profile["relative_uncertainties"]) == len(depths_m)
    assert all(one >= 0 for one in profile["relative_uncertainties"])
    # Where they place interfaces, the fraction of them per 0.5 m from the surface down.
    assert profile["interface_depth_step_m"] == 0.5 and profile["interface_fractions"]
    assert all(0 <= one <= 1 for one in profile["interface_fractions"])
    assert profile["max_half_space_depth_m"] == 5.0 and profile["max_depth_m"] > 0
    (curve,) = card["curves"]
    assert (curve["wave_type"], curve["velocity_type"], curve["mode"]) == ("rayleigh", "phase", 0)
    assert len(curve["observed_frequencies_hz"]) == len(curve["observed_velocities_m_per_s"]) > 0
    assert len(curve["observed_velocity_stds_m_per_s"]) == len(curve["observed_frequencies_hz"])
    assert len(curve["predicted_frequencies_hz"]) == len(curve["predicted_velocities_m_per_s"]) > 0
    # The kept models' spread around it, as the saved density figure draws it: their 10th and
    # 90th percentiles at the picked frequencies.
    low_velocities_m_per_s = curve["spread_low_velocities_m_per_s"]
    high_velocities_m_per_s = curve["spread_high_velocities_m_per_s"]
    assert 0 < len(curve["spread_frequencies_hz"]) == len(low_velocities_m_per_s)
    assert len(high_velocities_m_per_s) == len(low_velocities_m_per_s)
    assert all(
        low_m_per_s <= high_m_per_s
        for low_m_per_s, high_m_per_s in zip(
            low_velocities_m_per_s, high_velocities_m_per_s, strict=True
        )
    )
    rows = [row["parameter"] for row in card["convergence"]]
    # Vs at the depths the curve resolves first, where the chains are judged; then the layers'
    # own values, the noise factor.
    watched = [name for name in rows if name.startswith(DEPTH_SERIES_PREFIX)]
    layers = [f"{LAYER_SHEAR_VELOCITY_PREFIX}1", f"{LAYER_SHEAR_VELOCITY_PREFIX}2"]
    assert watched and rows == [*watched, *layers, f"{LAYER_THICKNESS_PREFIX}1", NOISE_FACTOR]
    vs1 = card["convergence"][rows.index(layers[0])]
    # The resulting model beside its prior: the posterior's median within its middle 80 %.
    assert vs1["prior"] == [100, 400] and 100 <= vs1["low"] <= vs1["median"] <= vs1["high"] <= 400
    assert vs1["step"] > 0 and vs1["step_relative"] is False  # m/s, as the layer's own
    assert list(card["figures"]) == ["marginals", "density_curves", "dispersion_image", "chains"]
    # The median of the ensemble alone said: no layered median.
    assert not any(text.startswith("Layered median") for text in _texts(card))
    best = client.get(f"/visualization/{run}/inversion/2.5/card?model=best").json()
    assert best["profile"]["model"] == "best"
    assert client.get(f"/visualization/{run}/inversion/2.5/card?model=nope").status_code == 422
    unmodeled = client.get(f"/visualization/{run}/inversion/8.5/card").json()
    assert unmodeled["inverted"] is False and _texts(unmodeled) == ["Not inverted."]

    chains = client.get(f"/visualization/{run}/inversion/2.5/chains").json()
    assert [one["parameter"] for one in chains["traces"]] == rows
    per_chain = card["chain_sample_count"]
    for traces in chains["traces"]:
        assert len(traces["values"]) == SAMPLING["chain_count"]
        assert all(
            len(chain) == -(-per_chain // traces["sample_step"]) for chain in traces["values"]
        )
        assert all(len(chain) <= 400 for chain in traces["values"])
    vs1 = next(one for one in chains["marginals"] if one["parameter"] == layers[0])
    assert (vs1["min_value"], vs1["max_value"]) == (100, 400)
    assert all(len(counts) == 40 for counts in vs1["counts"])
    assert sum(map(sum, vs1["counts"])) == per_chain * SAMPLING["chain_count"]
    assert client.get(f"/visualization/{run}/inversion/8.5/chains").status_code == 404

    # Its figures served as the run's others are, by their files in the window; a file of the
    # window that is no figure, not.
    window = {"xmid_m": 2.5}
    marginals = card["figures"]["marginals"]
    figure = client.get(f"/visualization/{run}/figures/{marginals}", params=window)
    assert figure.status_code == 200 and figure.headers["content-type"] == "image/png"
    other = client.get(f"/visualization/{run}/figures/{RESULT_FILE}", params=window)
    assert other.status_code == 404


# The grounds as sigpipe names them: the sections' and the profile's answers; a window's model
# from an earlier PAC named, not a server error.


def test_each_curve_an_inversion_inverted_shows_with_its_own_spread(run: str) -> None:
    # A window inverted of both velocity types of its mode (PAC makes no group velocity image; a
    # run made by sigpipe can hold one): its fit shows both curves, each with the kept models'
    # spread of its own kind, not the phase velocities'.
    folder = _copy(run, "group")
    window = PROCESSING_DIR / folder / "xmid_2.50"
    result = load_result(window)
    assert result is not None
    (observed,), (phase,) = result.observed_curves, result.dispersion_spreads
    slower = phase.replace(
        velocity_type="group",
        low_velocities_m_per_s=0.8 * phase.low_velocities_m_per_s,
        median_velocities_m_per_s=0.8 * phase.median_velocities_m_per_s,
        high_velocities_m_per_s=0.8 * phase.high_velocities_m_per_s,
    )
    result.replace(
        observed_curves=(observed, observed.replace(velocity_type="group")),
        dispersion_spreads=(phase, slower),
    ).save(window / RESULT_FILE)

    curves = client.get(f"/visualization/{folder}/inversion/2.5/card").json()["curves"]

    kinds = [(one["wave_type"], one["velocity_type"], one["mode"]) for one in curves]
    assert kinds == [("rayleigh", "phase", 0), ("rayleigh", "group", 0)]
    for curve, spread in zip(curves, (phase, slower), strict=True):
        reached = spread.reached()
        assert curve["spread_low_velocities_m_per_s"] == pytest.approx(
            reached.low_velocities_m_per_s, abs=1e-3
        )
        assert curve["spread_high_velocities_m_per_s"] == pytest.approx(
            reached.high_velocities_m_per_s, abs=1e-3
        )


def test_a_window_inverted_of_several_modes_shows_each_mode_and_its_fit(run: str) -> None:
    # A window whose inversion inverted modes 0 and 1: its fit shows both picked curves, in their
    # order, each with the curve its model gives back and the kept models' spread around it.
    folder = _copy(run, "two-modes")
    window = PROCESSING_DIR / folder / "xmid_2.50"
    result = load_result(window)
    assert result is not None
    (observed,), (spread,) = result.observed_curves, result.dispersion_spreads
    faster = 1.5
    result.replace(
        observed_curves=(
            observed,
            observed.replace(mode=1, velocities_m_per_s=faster * observed.velocities_m_per_s),
        ),
        predicted_curves={
            model: (
                *curves,
                *(
                    curve.replace(mode=1, velocities_m_per_s=faster * curve.velocities_m_per_s)
                    for curve in curves
                    if curve.mode == 0
                ),
            )
            for model, curves in result.predicted_curves.items()
        },
        dispersion_spreads=(
            spread,
            spread.replace(
                mode=1,
                low_velocities_m_per_s=faster * spread.low_velocities_m_per_s,
                median_velocities_m_per_s=faster * spread.median_velocities_m_per_s,
                high_velocities_m_per_s=faster * spread.high_velocities_m_per_s,
            ),
        ),
    ).save(window / RESULT_FILE)

    curves = client.get(f"/visualization/{folder}/inversion/2.5/card").json()["curves"]

    assert [one["mode"] for one in curves] == [0, 1]
    fundamental, higher = curves
    for name in (
        "observed_velocities_m_per_s",
        "predicted_velocities_m_per_s",
        "spread_low_velocities_m_per_s",
        "spread_high_velocities_m_per_s",
    ):
        assert len(higher[name]) == len(fundamental[name]) > 0, name
        assert higher[name] == pytest.approx(
            [faster * one for one in fundamental[name]], abs=2e-3
        ), name


def test_the_velocity_section_answers_with_sigpipes_section_as_the_page_draws_it(
    run: str,
) -> None:
    answer = client.get(f"/inversion/{run}/velocity_section").json()

    # sigpipe's LineSection, but for what the page does not draw: each window's spread of
    # velocities (thousands of depths a window) and the grid of their stds.
    LineSection.model_validate(answer)
    assert set(answer) == {
        "grid",
        "windows",
        "informed_elevations_m",
        "interface_fractions",
        "shear_velocity_uncertainties",
    }
    assert set(answer["grid"]) == {
        "positions_m",
        "elevations_m",
        "shear_velocities_m_per_s",
        "ground_elevations_m",
        "floor_elevations_m",
        "compressional_velocities_m_per_s",
        "densities_kg_per_m3",
        "kind",
    }
    assert {key for window in answer["windows"] for key in window} == {
        "position_m",
        "ground_elevation_m",
        "max_depth_m",
        "informed_depth_m",
        "interface_fractions",
    }


def test_the_soil_sections_answer_with_sigpipes_grids(run: str) -> None:
    section = client.get(f"/petro_inversion/{run}/soil_section").json()
    shear_velocities = client.get(f"/petro_inversion/{run}/shear_velocity_section")
    shear_moduli = client.get(f"/petro_inversion/{run}/shear_modulus_section")

    grid = get_petro_section(run)
    assert PetroGrid.model_validate(section["grid"]) == grid
    assert set(section) == {"grid", "soil_colors", "coordination_number_colors"} and set(
        section["grid"]
    ) == set(PetroGrid.model_fields)
    # Its soils' legend and its N's, sigpipe's: each soil's or N's colour, in the legend's order.
    legend = soil_colors(grid.soil_names.ravel().tolist())
    assert legend and list(section["soil_colors"].items()) == list(legend.items())
    numbers = coordination_number_colors(grid.coordination_numbers.ravel())
    assert numbers and section["coordination_number_colors"] == {
        str(number): color for number, color in numbers.items()
    }
    assert shear_velocities.status_code == 200
    assert RockPhysicsGrid.model_validate(shear_velocities.json()) == get_rock_physics_section(
        run, "shear_velocity_m_per_s"
    )
    # The shear moduli in pascals, as the grid holds them.
    assert shear_moduli.status_code == 200
    assert RockPhysicsGrid.model_validate(shear_moduli.json()) == get_rock_physics_section(
        run, "shear_modulus_pa"
    )
    assert client.get(f"/petro_inversion/vs_section/{run}").status_code == 404


def test_the_profile_names_its_shear_velocities(run: str) -> None:
    profile = client.get(f"/visualization/{run}/inversion/2.5/card").json()["profile"]

    assert set(profile) == {
        "model",
        "top_depths_m",
        "shear_velocities_m_per_s",
        "spread_depths_m",
        "spread_low_shear_velocities_m_per_s",
        "spread_high_shear_velocities_m_per_s",
        "relative_uncertainties",
        "interface_fractions",
        "interface_depth_step_m",
        "max_depth_m",
        "informed_depth_m",
        "max_half_space_depth_m",
    }


def test_the_profile_is_sigpipes_thinned_profile(run: str) -> None:
    profile = client.get(f"/visualization/{run}/inversion/2.5/card").json()["profile"]
    result = load_result(PROCESSING_DIR / run / "xmid_2.50")
    assert result is not None

    thinned = thinned_profile(result.models["ensemble"], result.shear_velocity_spread)

    # The layers and the kept models' spread, thinned as sigpipe thins them, as sigpipe's object.
    answered = ThinnedProfile.model_validate(
        {name: profile[name] for name in ThinnedProfile.model_fields}
    )
    assert answered == thinned and answered.top_depths_m[0] == 0


def _result_before(run: str, suffix: str) -> str:
    """A copy of run `run` whose window at 2.5 m holds its inversion as another PAC saved it: a
    field this one does not know."""
    folder = _copy(run, suffix)
    with h5py.File(PROCESSING_DIR / folder / "xmid_2.50" / RESULT_FILE, "a") as file:
        file.attrs["gone"] = json.dumps(1)
    return folder


# What PAC says of a run from an earlier PAC: to be converted, by no file a person cannot get.
EARLIER = "cannot be read. This run is from an earlier PAC and must be converted."


def test_a_model_from_before_answers_409_saying_it_must_be_converted(run: str) -> None:
    folder = _result_before(run, "model-before")

    answer = client.get(f"/visualization/{folder}/inversion/2.5/card")

    assert answer.status_code == 409
    assert answer.json()["detail"] == f"xmid_2.50/{RESULT_FILE} {EARLIER}"


def test_a_run_whose_manifest_is_from_before_is_listed_and_said_to_be_converted(run: str) -> None:
    # A copy of the run as an earlier PAC saved it, under a run's name: its run.json holding a
    # field this one does not know.
    folder = "shots/20200101-000000-0000"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    try:
        path = PROCESSING_DIR / folder / "run.json"
        manifest = json.loads(path.read_text(encoding="utf-8")) | {"gone": 1}
        path.write_text(json.dumps(manifest), encoding="utf-8")

        profiles = {one["profile"]: one for one in client.get("/runs").json()}
        answers = [
            client.get(f"/runs/{folder}"),
            client.get(f"/visualization/{folder}/records/overview"),
            client.post("/jobs/measuring", json={"folder": folder}),
        ]
        inversion = {
            "folder": folder,
            "positions_m": [2.5],
            "modes": [0],
            "prior": PRIOR,
            "sampling": SAMPLING,
            "workers": 1,
        }
        answers.append(client.post("/jobs/inversion", json=inversion))
    finally:
        shutil.rmtree(PROCESSING_DIR / folder)

    # Listed under its profile, marked to be converted; what reads it says so, as a 409.
    (entry,) = (one for one in profiles["shots"]["runs"] if one["folder"] == folder)
    assert entry["to_convert"] is True and entry["window_count"] == 3
    listed = next(one for one in profiles["shots"]["runs"] if one["folder"] == run)
    assert listed["to_convert"] is False
    for answer in answers:
        assert answer.status_code == 409, answer.url
        assert answer.json()["detail"] == f"The run's run.json {EARLIER}"


def _computed_so_far(run: str, run_id: str, finished: int) -> tuple[str, RunManifest]:
    """A copy of run `run`, run `run_id` of its profile, as sigpipe's line runner leaves it while
    it computes it, its first `finished` windows done (tests/growing.py): its folder, and `run`'s
    manifest, whose windows finish_window finishes."""
    folder = f"shots/{run_id}"
    return folder, computed_so_far(PROCESSING_DIR / run, PROCESSING_DIR / folder, finished)


@pytest.mark.parametrize("written", [None, "growing", "completed"])
def test_a_run_being_computed_is_listed_its_finished_windows_read_a_pick_measure_or_inversion_waits(
    run: str, written: str | None
) -> None:
    # A copy of the run as sigpipe's line runner holds it while it computes it (its lock held,
    # naming the runner): as it starts, no run.json yet; its first window finished, its run.json
    # growing with it, its end None; or one saying it completed (PACo's run_line writes it so
    # before its picks and the line's products, the lock still held). Being computed whatever its
    # run.json says.
    run_id = {None: "20200101-000000-c0d0", "growing": "20200101-000000-c0d1"}.get(
        written, "20200101-000000-c0de"
    )
    folder = f"shots/{run_id}"
    if written == "growing":
        folder, _ = _computed_so_far(run, run_id, 1)
    else:
        shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    if written is None:
        (PROCESSING_DIR / folder / MANIFEST_FILE).unlink()
    inversion = {
        "folder": folder,
        "positions_m": [2.5],
        "modes": [0],
        "prior": PRIOR,
        "sampling": SAMPLING,
        "workers": 1,
    }
    petro = {"folder": folder, "positions_m": [2.5], "model_name": BUNDLED_MODEL, "workers": 1}
    try:
        with computing(PROCESSING_DIR / folder):
            profiles = {one["profile"]: one for one in client.get("/runs").json()}
            reads = [
                client.get(f"/runs/{folder}"),
                client.get(f"/visualization/{folder}/dispersion/overview"),
                client.get(f"/visualization/{folder}/dispersion/2.5/card"),
            ]
            takers = [
                client.post(f"/dispersion/{folder}/windows/2.5/picks/box", json=BOX),
                client.post("/jobs/measuring", json={"folder": folder}),
                client.post("/jobs/inversion", json=inversion),
                client.post("/jobs/petro_inversion", json=petro),
            ]
    finally:
        shutil.rmtree(PROCESSING_DIR / folder)

    # Listed under its profile, marked being computed, its end not said while its lock is held; a
    # pick, a measure or an inversion on it refused, a 409 saying it waits for the run's end.
    (entry,) = (one for one in profiles["shots"]["runs"] if one["folder"] == folder)
    assert (entry["being_computed"], entry["ended"]) == (True, None)
    listed = next(one for one in profiles["shots"]["runs"] if one["folder"] == run)
    assert (listed["being_computed"], listed["ended"]) == (False, "completed")
    waits = f"Run {folder} is being computed. Pick, measure or invert when it ends."
    for answer in takers:
        assert answer.status_code == 409, answer.url
        assert answer.json()["detail"] == waits
    if written is None:
        # Nothing to read yet: its windows open once its run.json lists them.
        assert (entry["started_at"], entry["mode"], entry["window_count"]) == (None, None, 0)
        assert all(answer.status_code == 409 for answer in reads)
        return
    # Its start and its mode from its run.json; its windows that finished read, the others not
    # shown until they finish.
    windows = ["xmid_2.50"] if written == "growing" else ["xmid_2.50", "xmid_5.50", "xmid_8.50"]
    assert entry["started_at"] is not None and entry["mode"] == "active"
    assert entry["window_count"] == len(windows)
    assert all(answer.status_code == 200 for answer in reads), [one.url for one in reads]
    card, overview, _ = (answer.json() for answer in reads)
    assert (card["being_computed"], card["ended"], card["finished_at"]) == (True, None, None)
    assert [one["key"] for one in card["windows"]] == windows
    assert [cell["key"] for cell in overview["cells"]] == windows
    if written == "growing":
        tile = next(one for one in card["settings"] if one["key"] == "windows")
        assert "2 positions to come" in tile["why"]


def test_a_window_finishing_while_its_run_is_computed_is_read_once_it_finished(run: str) -> None:
    folder, manifest = _computed_so_far(run, "20200101-000000-c0d2", 1)
    try:
        with computing(PROCESSING_DIR / folder):
            before = client.get(f"/visualization/{folder}/dispersion/overview").json()
            finish_window(PROCESSING_DIR / folder, manifest, 2)
            after = client.get(f"/visualization/{folder}/dispersion/overview").json()
            card = client.get(f"/runs/{folder}").json()
            profiles = {one["profile"]: one for one in client.get("/runs").json()}
    finally:
        shutil.rmtree(PROCESSING_DIR / folder)

    assert [cell["key"] for cell in before["cells"]] == ["xmid_2.50"]
    assert [cell["key"] for cell in after["cells"]] == ["xmid_2.50", "xmid_5.50"]
    assert [one["key"] for one in card["windows"]] == ["xmid_2.50", "xmid_5.50"]
    (entry,) = (one for one in profiles["shots"]["runs"] if one["folder"] == folder)
    assert (entry["being_computed"], entry["window_count"]) == (True, 2)


def test_a_run_whose_process_was_killed_is_listed_ended_without_a_word_its_windows_open(
    run: str,
) -> None:
    # A copy of the run as its line runner leaves it when its process is killed after its first
    # window: run.json listing that window, its end None, no runner holding its lock; the others'
    # outputs staged, never committed.
    folder, _ = _computed_so_far(run, "20200101-000000-dead", 1)
    try:
        profiles = {one["profile"]: one for one in client.get("/runs").json()}
        card = client.get(f"/runs/{folder}")
        overview = client.get(f"/visualization/{folder}/dispersion/overview")
        window = client.get(f"/visualization/{folder}/dispersion/2.5/card")
        picked = client.post(f"/dispersion/{folder}/windows/2.5/picks/box", json=BOX)
    finally:
        shutil.rmtree(PROCESSING_DIR / folder)

    # Listed with its start, its end None while it is not being computed: it ended without a
    # word; the window that finished opens, and is picked.
    (entry,) = (one for one in profiles["shots"]["runs"] if one["folder"] == folder)
    assert (entry["being_computed"], entry["ended"], entry["window_count"]) == (False, None, 1)
    assert entry["started_at"] is not None
    assert card.status_code == 200
    assert (card.json()["being_computed"], card.json()["ended"]) == (False, None)
    tile = next(one for one in card.json()["settings"] if one["key"] == "windows")
    assert "2 positions not computed" in tile["why"]
    assert [cell["key"] for cell in overview.json()["cells"]] == ["xmid_2.50"]
    assert window.status_code == 200 and picked.status_code == 200


@pytest.mark.parametrize("ended", ["failed", "stopped"])
def test_a_run_that_failed_or_stopped_says_how_it_ended_and_its_finished_windows_open(
    run: str, ended: str
) -> None:
    # A copy of the run as its runner leaves one that failed or was stopped: its manifest saying
    # how it ended (and a failed run's error), the windows that had finished kept.
    folder = f"shots/20200101-000000-{'fa11' if ended == 'failed' else '5709'}"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    path = PROCESSING_DIR / folder / MANIFEST_FILE
    error = "MemoryError: the workers ran out of memory" if ended == "failed" else None
    manifest = json.loads(path.read_text(encoding="utf-8")) | {"ended": ended, "error": error}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    try:
        profiles = {one["profile"]: one for one in client.get("/runs").json()}
        card = client.get(f"/runs/{folder}")
        windows = [
            client.get(f"/visualization/{folder}/dispersion/2.5/card"),
            client.get(f"/visualization/{folder}/inversion/2.5/card"),
            client.get(f"/dispersion/{folder}/windows/2.5/picks"),
        ]
    finally:
        shutil.rmtree(PROCESSING_DIR / folder)

    (entry,) = (one for one in profiles["shots"]["runs"] if one["folder"] == folder)
    assert (entry["being_computed"], entry["ended"]) == (False, ended)
    assert card.status_code == 200
    assert (card.json()["ended"], card.json()["error"]) == (ended, error)
    for answer in windows:
        assert answer.status_code == 200, answer.url


def test_a_folder_of_the_older_layout_is_listed_to_be_converted_and_read_by_nothing(
    run: str,
) -> None:
    # An earlier PAC's layout: a profile's windows straight in its folder, without run.json.
    folder = "older-layout"
    for window in ("xmid_2.50", "xmid_5.50"):
        shutil.copytree(PROCESSING_DIR / run / window, PROCESSING_DIR / folder / window)
    try:
        profiles = {one["profile"]: one for one in client.get("/runs").json()}
        answers = [
            client.get(f"/runs/{folder}"),
            client.get(f"/dispersion/{folder}/windows"),
            client.get(f"/dispersion/{folder}/windows/2.5/picks"),
            client.get(f"/visualization/{folder}/dispersion/overview"),
            client.post("/jobs/measuring", json={"folder": folder}),
        ]
    finally:
        shutil.rmtree(PROCESSING_DIR / folder)

    # Listed under its own name, to be converted; what would read it says so, as a 409.
    (entry,) = profiles[folder]["runs"]
    assert (entry["to_convert"], entry["run_id"], entry["window_count"]) == (True, None, 2)
    for answer in answers:
        assert answer.status_code == 409, answer.url
        assert answer.json()["detail"] == f"The run's run.json {EARLIER}"


def test_a_pick_on_a_run_from_before_answers_409(run: str) -> None:
    folder = _result_before(run, "pick-before")

    # A pick elsewhere on the line: the line saved again reads every window's inversion.
    answer = client.post(f"/dispersion/{folder}/windows/8.5/picks/box", json=BOX)

    assert answer.status_code == 409 and EARLIER in answer.json()["detail"]
    # The pick saved and recorded, the line not.
    picked = load_curves(PROCESSING_DIR / folder / "xmid_8.50")
    assert [curve.mode for curve in picked] == [0]
    assert [change.how for change in read_changes(PROCESSING_DIR / folder / "xmid_8.50")] == ["box"]


def test_a_pick_says_in_its_history_what_it_made_in_full(run: str) -> None:
    folder = _copy(run, "pick-history")

    answer = client.post(f"/dispersion/{folder}/windows/8.5/picks/box", json=BOX)

    assert answer.status_code == 200, answer.text
    change = read_changes(PROCESSING_DIR / folder / "xmid_8.50")[-1]
    assert change.how == "box"
    assert set(change.result) == {"point_count", "frequency_band_hz", "wavelength_band_m"}


def test_measuring_a_run_from_before_says_it_must_be_converted(run: str) -> None:
    folder = _result_before(run, "measure-before")

    job = _wait(client.post("/jobs/measuring", json={"folder": folder}).json())

    assert job["state"] == "failed"
    assert job["error"] == f"A window's InversionResult file {EARLIER}"


def test_a_petrophysical_inversion_shows_its_soil_column_and_fit(run: str) -> None:
    overview = client.get(f"/visualization/{run}/petro/overview").json()

    assert overview["summary"].startswith(f"3 windows · Silex model {BUNDLED_MODEL} · ")
    cells = {one["x_m"]: one for one in overview["cells"]}
    assert cells[8.5]["status"] == "none" and cells[2.5]["value"] > 0

    card = client.get(f"/visualization/{run}/petro/2.5/card").json()
    (setting,) = card["settings"]
    assert setting["value"] == BUNDLED_MODEL and setting["details"][0].startswith("trained on ")
    assert setting["details"][2].startswith("covers ")
    assert setting["origin"] == "you"
    assert card["model"] == BUNDLED_MODEL and card["fit"]["model"] == "petro"
    column = card["column"]
    assert (
        len(column["soils"]) == len(column["thicknesses_m"]) == len(column["coordination_numbers"])
    )
    # Its soils' colours, sigpipe's.
    assert column["soil_colors"] == soil_colors(column["soils"])
    assert column["water_table_depth_m"] > 0
    (curve,) = card["curves"]
    assert curve["mode"] == 0 and len(curve["predicted_frequencies_hz"]) > 0
    # Its fit and its water table against sigpipe's soil limits.
    assert card["measures"] and card["status"] in ("pass", "note")
    # How far its pick was extended to the model's band at each end, in Hz, reported.
    extensions = {
        one["name"]: one for one in card["measures"] if one["name"].endswith("_extension_hz")
    }
    assert set(extensions) == {"low_frequency_extension_hz", "high_frequency_extension_hz"}
    assert all(one["unit"] == "Hz" and one["value"] >= 0 for one in extensions.values())
    sentence = next(text for text in _texts(card) if text.startswith("Soil column, top down: "))
    # Each layer's N as a number is written: a whole one without decimals.
    assert all(f"(N {n:g})" in sentence for n in column["coordination_numbers"])


def test_a_soil_column_without_its_report_shows_its_column(run: str) -> None:
    folder = _copy(run, "soil-no-report")
    (PROCESSING_DIR / folder / "xmid_2.50" / "PetroInversion_Report_0000.json").unlink()
    save_line(PROCESSING_DIR / folder)  # as upgrade_runs.py saves an older run's line

    overview = client.get(f"/visualization/{folder}/petro/overview").json()
    card = client.get(f"/visualization/{folder}/petro/2.5/card").json()
    measured = client.get(f"/visualization/{run}/petro/2.5/card").json()

    # Its cell: no report, its column's water table and soils as its file holds them.
    cell = next(one for one in overview["cells"] if one["x_m"] == 2.5)
    assert (cell["status"], cell["hover"][1]) == ("none", "No report")
    assert cell["value"] == card["column"]["water_table_depth_m"] > 0
    # What its files hold, as its measured card shows it; what only its report holds, not shown.
    assert card["no_report"] is True and card["status"] == "none"
    assert measured["no_report"] is False
    for key in ("column", "curves", "model", "settings", "gaps"):
        assert card[key] == measured[key], key
    assert card["fit"] is None and card["measures"] == []
    assert _texts(card) and set(_texts(card)) < set(_texts(measured))
    assert any(text.startswith("Soil column, top down: ") for text in _texts(card))


def test_a_unit_beyond_a_limit_that_is_information_stays_within_its_limits() -> None:
    def measure(name: str, value: float, threshold: float) -> Measure:
        return Measure(
            name=name,
            value=value,
            unit="",
            threshold=threshold,
            bound="max",
            passed=False,
            kind="number",
        )

    # The coherent band at the image's top, a second ridge: information, said as warnings.
    warned = [measure("band_at_max_frequency", 1.0, 0.0), measure("competing_ridges", 0.75, 0.7)]
    assert measured_status(warned) == "pass"
    assert state_lines("pass", warned) == [
        "Within limits",
        "Warning: coherent band reaches the highest frequency, competing ridges",
    ]
    # A ridge at the velocity range's top: beyond a limit.
    assert measured_status([*warned, measure("ridge_at_max_velocity_fraction", 0.5, 0.2)]) == "note"
    # Nothing against a limit: no state.
    assert (
        measured_status([Measure(name="pulse_s", value=0.02, unit="s", passed=True, kind="number")])
        == "none"
    )


def test_the_measures_said_apart_are_named_as_sigpipe_names_them() -> None:
    # Each measure whose limit is information, by an id sigpipe's measures write: one renamed
    # there leaves no warning said as a failure.
    written = {
        node.value
        for path in Path(sigpipe_measures.__file__).parent.glob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert set(INFORMATION) - written == set()


def test_an_unknown_folder_is_not_found() -> None:
    for path in (
        "/runs/nope",
        "/visualization/nope/sources/2.5",
        "/visualization/nope/records/overview",
        "/visualization/nope/dispersion/overview",
        "/visualization/nope/dispersion/2.5/card",
        "/visualization/nope/inversion/overview",
        "/visualization/nope/inversion/2.5/card",
        "/visualization/nope/inversion/2.5/chains",
        "/visualization/nope/petro/overview",
        "/visualization/nope/petro/2.5/card",
        "/visualization/..%2F..%2Fetc/inversion/overview",
        *(route.format(folder="nope") for route in LINE_ROUTES),
    ):
        assert client.get(path).status_code == 404, path


def test_an_inversion_whose_data_chose_the_layers_shows_how_its_chains_moved(run: str) -> None:
    # On a copy of the run, a window inverted again with the layers chosen by the data: each
    # move's acceptance and step, the exchanges between tempered copies, the rows' steps
    # relative to their values.
    folder = _copy(run, "free")
    config = {
        "folder": folder,
        "positions_m": [2.5],
        "modes": [0],
        "prior": {"kind": "free"},
        "sampling": {"iteration_count": 1_500, "chain_count": 2},
        "workers": 1,
    }
    assert _wait(client.post("/jobs/inversion", json=config).json())["state"] == "succeeded"

    card = client.get(f"/visualization/{folder}/inversion/2.5/card").json()

    assert {"birth", "death", "shear_velocity", "noise_factor"} <= set(
        card["move_acceptance_fractions"]
    )
    assert set(card["move_step_fractions"]) == {
        "interface",
        "shear_velocity",
        "noise_factor",
        "shift",
        "stretch",
    }
    assert card["exchange_fraction"] is not None
    rows = {row["parameter"]: row for row in card["convergence"]}
    watched = [row for name, row in rows.items() if name.startswith(DEPTH_SERIES_PREFIX)]
    assert watched and all(row["step_relative"] for row in watched)
    assert rows[NOISE_FACTOR]["step_relative"] and rows[LAYER_COUNT]["step"] is None
    # The chains' median acceptance: a warning outside 0.2 to 0.3 (their steps aim at 0.3).
    acceptance = [one for one in card["measures"] if one["name"] == "acceptance"]
    assert [(one["threshold"], one["bound"]) for one in acceptance] == [(0.2, "min"), (0.3, "max")]


def test_a_filter_is_said_between_the_mute_and_the_dispersion_image(run: str) -> None:
    manifest = run_manifest(run)
    muting = Mute(min_velocity_m_per_s=100.0, max_velocity_m_per_s=800.0)
    filtering = FilterIIR(min_frequency_hz=5.0, max_frequency_hz=50.0)
    sent = processing("active", Shift(), muting, filtering, receiver_count=6, receiver_step=3)
    filtered = manifest.replace(processing=LineProcessing.model_validate(sent))

    card = {one.key: one for one in processing_settings(filtered, computed=False, record=None)}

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
    assert (card["band"].origin, card["image_stacking"].origin) == ("default", "default")


def test_a_window_the_workflow_inverted_says_its_inversion_was_set_by_the_workflow(
    run: str,
) -> None:
    # A copy of the run as PACo's workflow writes one (its manifest's versions name it): its
    # window at 2.5 m inverted by the workflow (no inversion in its history), the one at 5.5 m
    # again on PAC's page (its history holds it).
    folder = _copy(run, "workflow-inverted")
    target = PROCESSING_DIR / folder
    manifest = json.loads((target / "run.json").read_text(encoding="utf-8"))
    manifest["versions"] = {"sigpipe": manifest["versions"]["sigpipe"], "PACo": "0.1.0"}
    (target / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    (target / "xmid_2.50" / CHANGES_FILE).unlink()

    unrecorded = client.get(f"/visualization/{folder}/inversion/2.5/card").json()
    # Its record: each window's bounds and iterations chosen, each with its reason.
    choices = (
        Choice(setting="prior.min_shear_velocity_m_per_s", value="80", why="from its slowest pick"),
        Choice(
            setting="prior.max_shear_velocity_m_per_s", value="600", why="from its fastest pick"
        ),
        Choice(setting="prior.max_depth_m", value="9", why="from its longest wavelength"),
        Choice(setting="sampling.iteration_count", value="1_000", why="the default: it converged"),
    )
    windows = {"xmid_2.50": choices, "xmid_5.50": choices}
    record = WorkflowRun(
        profile="shots", mode=ProcessingMode.ACTIVE, run_id=manifest["run_id"], windows=windows
    )
    write_workflow_record(record, target)

    workflow = client.get(f"/visualization/{folder}/inversion/2.5/card").json()
    by_hand = client.get(f"/visualization/{folder}/inversion/5.5/card").json()

    # Without a record of its choices: the workflow's, no reason said.
    assert {(one["origin"], one["why"]) for one in unrecorded["settings"]} == {("workflow", "")}
    # Each of its record's choices with its reason, after the bound it is for where they are
    # two; the others the workflow's as it inverts every window.
    why = _by_setting(_record(folder).windows["xmid_2.50"])
    assert {one["key"]: (one["origin"], one["why"]) for one in workflow["settings"]} == {
        "layers": ("workflow", ""),
        "vs": (
            "workflow",
            f"lowest: {why['prior.min_shear_velocity_m_per_s']}. "
            f"Highest: {why['prior.max_shear_velocity_m_per_s']}",
        ),
        "thickness": ("workflow", ""),
        "depth": ("workflow", why["prior.max_depth_m"]),
        "drop": ("workflow", ""),
        "ratio": ("workflow", ""),
        "effort": ("workflow", why["sampling.iteration_count"]),
    }
    # Inverted again on PAC's page: the user's, its record's choices older than it.
    assert {(one["origin"], one["why"]) for one in by_hand["settings"]} == {("you", "")}


def _workflow_copy(run: str, suffix: str, given: dict[str, str]) -> str:
    """A copy of run `run` as PACo's workflow writes one (its manifest's versions name it), its
    record holding the settings the user gave in the chat, `given`."""
    folder = _copy(run, suffix)
    target = PROCESSING_DIR / folder
    manifest = json.loads((target / "run.json").read_text(encoding="utf-8"))
    manifest["versions"] = {"sigpipe": manifest["versions"]["sigpipe"], "PACo": "0.1.0"}
    (target / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    record = WorkflowRun(
        profile="shots", mode=ProcessingMode.ACTIVE, run_id=manifest["run_id"], given=given
    )
    write_workflow_record(record, target)
    return folder


def test_a_workflow_runs_settings_given_in_the_chat_are_said_set_by_the_user(run: str) -> None:
    # The windows' length and the image's band given in the chat, their step and the image's
    # stacking not: chosen by the workflow, or the preset's.
    given = {"windowing.receiver_count": "6", "DispersionPhaseShift.max_frequency_hz": "60"}
    folder = _workflow_copy(run, "given", given)
    path = PROCESSING_DIR / folder / "run.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    (imaging,) = (
        step
        for step in manifest["processing"]["windows"]["steps"]
        if step["step"] == "DispersionPhaseShift"
    )
    imaging["max_frequency_hz"] = 60.0
    path.write_text(json.dumps(manifest), encoding="utf-8")

    settings = {one["key"]: one for one in client.get(f"/runs/{folder}").json()["settings"]}

    windows, band = settings["windows"], settings["band"]
    assert (windows["origin"], band["origin"], band["why"]) == ("you", "you", "")
    # Its step the workflow's, not the preset's: said apart.
    assert windows["why"] == "one window every 3 receivers (3 m), set by the workflow"
    assert band["value"] == f"0{DASH}60 Hz"
    assert settings["image_stacking"]["origin"] == "default"


def test_a_windows_inversion_settings_given_in_the_chat_are_said_set_by_the_user(
    run: str,
) -> None:
    # The window at 2.5 m inverted by the workflow (no inversion in its history), its deepest
    # interface and its iterations given in the chat.
    given = {"prior.max_depth_m": "5", "sampling.iteration_count": "1000"}
    folder = _workflow_copy(run, "given-inversion", given)
    (PROCESSING_DIR / folder / "xmid_2.50" / CHANGES_FILE).unlink()

    card = client.get(f"/visualization/{folder}/inversion/2.5/card").json()

    workflow = ("workflow", "")
    assert {one["key"]: (one["origin"], one["why"]) for one in card["settings"]} == {
        "layers": workflow,
        "vs": workflow,
        "thickness": workflow,
        "depth": ("you", ""),
        "drop": workflow,
        "ratio": workflow,
        "effort": ("you", ""),
    }


def test_a_runs_silex_model_is_said_set_by_whoever_inverted_its_soils_with_it(run: str) -> None:
    # Copies of the run as PACo's workflow writes one, its soils inverted by PACo's chat (its
    # comparison saved, no configuration of PAC's page) or by PAC's page (its configuration naming
    # the model). The chat's model said not to cover the curve at 5.5 m.
    chat = _workflow_copy(run, "soils-by-chat", {})
    (PROCESSING_DIR / chat / CONFIG_FILE).unlink()
    path = PROCESSING_DIR / chat / PetroComparison.FILE
    comparison = PetroComparison.load(path)
    comparison.replace(coverage={**comparison.coverage, "xmid_5.50": ("too_slow",)}).save(path)
    page = _workflow_copy(run, "soils-by-page", {})

    def model(folder: str) -> dict[str, Any]:
        """The Silex model setting of run `folder`'s card at 2.5 m."""
        (setting,) = client.get(f"/visualization/{folder}/petro/2.5/card").json()["settings"]
        return setting

    by_chat, by_page = model(chat), model(page)
    # Who chose it, its tag; the curve it leaves out.
    assert comparison.card is not None
    slowest_m_per_s, _ = comparison.card.velocities_allowed_m_per_s
    said = f"the others: 1 slower than {slowest_m_per_s:.0f} m/s"
    assert (by_chat["origin"], by_chat["why"]) == ("workflow", said)
    # As PAC's page says it in a run of its own.
    assert by_page == model(run) and by_page["origin"] == "you"


def test_a_records_own_trigger_and_mute_are_said_record_by_record(run: str) -> None:
    # The workflow's run: its first record shifted and muted by steps of its own.
    manifest = run_manifest(run)
    sent = LineProcessing.model_validate(processing("active"))
    detrends, saving = sent.records.steps[:2], sent.records.steps[2:]
    muting = Mute(min_velocity_m_per_s=100.0)
    own = sent.records.replace(steps=(Shift(trigger_time_s=0.02), *detrends, muting, *saving))
    names = [record.name for record in manifest.records]
    ran = manifest.replace(
        processing=sent.replace(record_steps={names[0]: own}),
        versions={**manifest.versions, "PACo": "0.1.0"},
    )

    card = {one.key: one for one in processing_settings(ran, computed=False, record=None)}

    assert (card["trigger"].value, card["mute"].value) == ("record by record", "record by record")
    assert card["mute"].details == (f"1 of {len(names)} records with its own",)
    assert (card["mute"].origin, card["band"].origin) == ("workflow", "default")


def test_a_windows_own_band_is_said_window_by_window(run: str) -> None:
    # The workflow's run: its first window imaged in a band of its own.
    manifest = run_manifest(run)
    sent = LineProcessing.model_validate(processing("active"))
    imaging = sent.windows.first(DispersionPhaseShift)
    assert imaging is not None
    banded = imaging.replace(min_frequency_hz=8.0, max_frequency_hz=40.0)
    own = sent.windows.replace(
        steps=tuple(banded if step is imaging else step for step in sent.windows.steps)
    )
    folders = [window.folder for window in manifest.windows]
    ran = manifest.replace(
        processing=sent.replace(window_steps={folders[0]: own}),
        versions={**manifest.versions, "PACo": "0.1.0"},
    )

    card = {one.key: one for one in processing_settings(ran, computed=False, record=None)}

    assert card["band"].value == "window by window"
    # The line's velocity grid, every window's, on a line of its own.
    assert card["band"].details == (f"1 of {len(folders)} windows with its own", f"1{DASH}1000 m/s")
    assert (card["band"].origin, card["image_stacking"].origin) == ("workflow", "default")


@pytest.fixture(scope="module")
def workflow(run: str) -> str:
    """The run as PACo's workflow makes one (tests/workflow.py's own_shots_and_window): each shot
    shifted and muted by steps of its own, the window at 2.5 m with a shot range and a band of
    its own, the line's length and velocity grid chosen, each with its reason; its folder."""
    folder = f"{run}-workflow"
    own_shots_and_window(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    return folder


def _record(folder: str) -> WorkflowRun:
    """Run `folder`'s record, as PACo's workflow wrote it."""
    record = read_workflow_record(PROCESSING_DIR / folder)
    assert record is not None
    return record


def _by_setting(choices: tuple[Choice, ...]) -> dict[str, str]:
    """The reasons of the workflow's `choices`, by their settings' names."""
    return {one.setting: one.why for one in choices}


def _settings(card: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """A card's settings by their keys."""
    return {one["key"]: one for one in card["settings"]}


def test_a_workflow_runs_record_says_its_trigger_and_mute_and_why(workflow: str) -> None:
    why = _by_setting(_record(workflow).records["1.mseed"])

    card = client.get(f"/visualization/{workflow}/records/1.mseed/card").json()
    gather = client.get(f"/visualization/{workflow}/records/1.mseed/gather").json()

    settings = _settings(card)
    assert list(settings) == ["trigger", "mute"]
    # Its own delay, the workflow's, its reason as the record says it; the other shot's beside.
    trigger = settings["trigger"]
    assert (trigger["value"], trigger["details"]) == ("delay 4 ms", ["other shots: 6 ms"])
    assert (trigger["origin"], trigger["why"]) == ("workflow", why["Shift.trigger_time_s"])
    # Its mute: what it keeps, then each reason once, after the parts it is for.
    mute = settings["mute"]
    assert (mute["value"], mute["origin"]) == ("from 150 m/s", "workflow")
    assert mute["details"] == [
        "signal width 0.02 s",
        "taper 10 samples",
        "other shots: slowest 180 m/s",
    ]
    slowest, taper = why["Mute.min_velocity_m_per_s"], why["Mute.taper_sample_count"]
    assert why["Mute.pulse_duration_s"] == slowest
    assert mute["why"] == f"slowest and signal width: {slowest}. Taper: {taper}"
    # For the gather's overlay: its mute in seconds of the record (sampled at 1000 Hz), each
    # trace's distance from its shot, at -2 m.
    assert card["muting"] == {
        "min_time_s": None,
        "max_time_s": None,
        "min_velocity_m_per_s": 150.0,
        "max_velocity_m_per_s": None,
        "pulse_duration_s": 0.02,
        "taper_duration_s": pytest.approx(0.01),
    }
    assert gather["offsets_m"] == [float(x_m + 2) for x_m in range(12)]


def test_a_workflow_runs_window_says_its_shots_and_band_and_why(workflow: str) -> None:
    record = _record(workflow)
    own, line = _by_setting(record.windows[OWN_WINDOW]), _by_setting(record.line)

    card = _settings(client.get(f"/visualization/{workflow}/dispersion/2.5/card").json())
    other = _settings(client.get(f"/visualization/{workflow}/dispersion/5.5/card").json())

    assert list(card) == ["reach", "frequencies", "velocities"]
    # Its own shot range, each end's reason after it; the other windows', the line's.
    reach = card["reach"]
    assert (reach["value"], reach["origin"]) == (f"1{DASH}12 m", "workflow")
    assert reach["details"] == ["from its center", "other windows: any distance"]
    nearest, farthest = own["windowing.min_distance_m"], own["windowing.max_distance_m"]
    assert reach["why"] == f"nearest shot: {nearest}. Farthest shot: {farthest}"
    # Its own band, one reason for both its ends; the others' as the line's.
    frequencies = card["frequencies"]
    assert (frequencies["label"], frequencies["value"]) == ("Frequencies", f"5{DASH}60 Hz")
    assert frequencies["details"] == [
        "other windows: lowest frequency 0 Hz, highest frequency 100 Hz"
    ]
    assert (frequencies["origin"], frequencies["why"]) == (
        "workflow",
        own["DispersionPhaseShift.min_frequency_hz"],
    )
    # The line's velocity grid, chosen for the line: its reason at every window.
    for velocities in (card["velocities"], other["velocities"]):
        assert (velocities["label"], velocities["value"]) == (
            "Phase velocities",
            f"1{DASH}1000 m/s",
        )
        assert velocities["details"] == []
        assert (velocities["origin"], velocities["why"]) == (
            "workflow",
            line["DispersionPhaseShift.max_velocity_m_per_s"],
        )
    # A window the workflow chose nothing for: the preset's, the other windows' spread beside.
    assert (other["reach"]["origin"], other["reach"]["why"]) == ("default", "")
    assert other["reach"]["details"] == [
        "from its center",
        f"other windows: nearest shot 0{DASH}1 m, farthest shot 12 m",
    ]
    assert (other["frequencies"]["origin"], other["frequencies"]["why"]) == ("default", "")


def test_a_workflow_runs_card_says_why_it_chose_the_lines_settings(workflow: str) -> None:
    line = _by_setting(_record(workflow).line)

    settings = _settings(client.get(f"/runs/{workflow}").json())

    windows, band = settings["windows"], settings["band"]
    assert (windows["origin"], windows["why"]) == ("workflow", line["windowing.receiver_count"])
    # Its band window by window, the line's velocity grid on a line of its own, its reason said
    # as the grid's.
    assert band["value"] == "window by window"
    assert band["details"] == ["1 of 3 windows with its own", f"1{DASH}1000 m/s"]
    assert band["origin"] == "workflow"
    assert band["why"] == f"highest velocity: {line['DispersionPhaseShift.max_velocity_m_per_s']}"
    # Each shot's own trigger and mute: their reasons on each record's card.
    for key in ("trigger", "mute"):
        assert (settings[key]["value"], settings[key]["origin"], settings[key]["why"]) == (
            "record by record",
            "workflow",
            "",
        )


def test_a_setting_given_in_the_chat_is_said_the_users_at_every_unit(run: str) -> None:
    # Every shot's mute given in the chat (the records' steps hold it, no shot its own); the
    # window at 2.5 m's highest frequency given, its lowest chosen.
    given = {"Mute.min_velocity_m_per_s": "100", "DispersionPhaseShift.max_frequency_hz": "60"}
    folder = f"{run}-given-units"
    made = own_shots_and_window(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    manifest = run_manifest(folder)
    processing_ = manifest.processing
    records = processing_.records
    muted = records.replace(
        steps=(*records.steps[:2], Mute(min_velocity_m_per_s=100.0), *records.steps[2:])
    )
    manifest.replace(processing=processing_.replace(records=muted, record_steps={})).save(
        PROCESSING_DIR / folder / "run.json"
    )
    record = made.replace(
        given=given,
        records={},
        windows={
            OWN_WINDOW: tuple(
                one
                for one in made.windows[OWN_WINDOW]
                if one.setting != "DispersionPhaseShift.max_frequency_hz"
            )
        },
    )
    write_workflow_record(record, PROCESSING_DIR / folder)

    shot = _settings(client.get(f"/visualization/{folder}/records/1.mseed/card").json())
    window = _settings(client.get(f"/visualization/{folder}/dispersion/2.5/card").json())
    tiles = _settings(client.get(f"/runs/{folder}").json())

    # The user's, no reason: on the record's card and the run's.
    assert (shot["mute"]["value"], shot["mute"]["details"]) == ("from 100 m/s", [])
    assert (shot["mute"]["origin"], shot["mute"]["why"]) == ("you", "")
    assert (tiles["mute"]["origin"], tiles["mute"]["why"]) == ("you", "")
    # A setting of which the workflow chose a part: its reason, the part given said the user's.
    lowest = _by_setting(record.windows[OWN_WINDOW])["DispersionPhaseShift.min_frequency_hz"]
    assert window["frequencies"]["origin"] == "workflow"
    assert window["frequencies"]["why"] == (
        f"lowest frequency: {lowest}. Highest frequency: set by the user"
    )


def test_a_hand_runs_record_says_its_mute_the_users_without_a_reason(run: str) -> None:
    # A mute set on PAC's Active page, every record's.
    folder = _copy(run, "muted")
    manifest = run_manifest(folder)
    records = manifest.processing.records
    muting = Mute(min_velocity_m_per_s=100.0, max_velocity_m_per_s=800.0)
    muted = records.replace(steps=(*records.steps[:2], muting, *records.steps[2:]))
    manifest.replace(processing=manifest.processing.replace(records=muted)).save(
        PROCESSING_DIR / folder / "run.json"
    )

    card = client.get(f"/visualization/{folder}/records/1.mseed/card").json()

    (mute,) = card["settings"]
    assert (mute["value"], mute["details"], mute["origin"], mute["why"]) == (
        f"100{DASH}800 m/s",
        [],
        "you",
        "",
    )
    # One sample kept after the slowest arrival, where the mute leaves it to sigpipe; no taper.
    assert card["muting"] == {
        "min_time_s": None,
        "max_time_s": None,
        "min_velocity_m_per_s": 100.0,
        "max_velocity_m_per_s": 800.0,
        "pulse_duration_s": pytest.approx(0.001),
        "taper_duration_s": 0.0,
    }
    # A run without a mute: none to draw.
    assert client.get(f"/visualization/{run}/records/1.mseed/card").json()["muting"] is None


def test_a_workflow_runs_passive_window_says_its_segments_and_selection_and_why() -> None:
    job = _wait(
        client.post(
            "/jobs/processing",
            json={
                "profile": "noise",
                "processing": processing(
                    "passive",
                    windows={SelectionFK: SelectionFK(threshold=0.0, flip_negatives=True)},
                    receiver_count=6,
                    receiver_step=6,
                ),
                "workers": 1,
            },
        ).json()
    )
    assert job["state"] == "succeeded"
    first = run_manifest(job["run"]).windows[0]
    segments = "the slowest wave crossing the window 3 times, segments end to end"
    selection = "the strictest keeping at least 20 of its segments"

    def change(manifest: RunManifest) -> RunManifest:
        windows = manifest.processing.windows
        strict = SelectionFK(threshold=0.25, flip_negatives=True)
        own = windows.replace(
            steps=tuple(strict if isinstance(step, SelectionFK) else step for step in windows.steps)
        )
        return manifest.replace(
            processing=manifest.processing.replace(window_steps={first.folder: own})
        )

    def record(manifest: RunManifest) -> WorkflowRun:
        return WorkflowRun(
            profile="noise",
            mode=ProcessingMode.PASSIVE,
            run_id=manifest.run_id,
            line=(
                Choice(setting="SliceSegments.segment_duration_s", value="1", why=segments),
                Choice(setting="SliceSegments.segment_step_s", value="1", why=segments),
            ),
            windows={
                first.folder: (
                    Choice(setting="SelectionFK.threshold", value="0.25", why=selection),
                )
            },
        )

    folder = f"{job['run']}-workflow"
    made = as_workflow_run(PROCESSING_DIR / job["run"], PROCESSING_DIR / folder, record, change)

    card = _settings(client.get(f"/visualization/{folder}/dispersion/{first.xmid_m}/card").json())
    shot = client.get(f"/visualization/{folder}/records/1.mseed/card").json()

    # No shots, no shot range; its segments the line's, its selection its own.
    assert list(card) == ["slicing", "selection", "frequencies", "velocities"]
    assert (card["slicing"]["value"], card["slicing"]["details"]) == ("1 s", ["every 1 s"])
    assert (card["slicing"]["origin"], card["slicing"]["why"]) == (
        "workflow",
        _by_setting(made.line)["SliceSegments.segment_duration_s"],
    )
    assert (card["selection"]["value"], card["selection"]["details"]) == (
        "threshold 0.25",
        ["other windows: 0"],
    )
    assert (card["selection"]["origin"], card["selection"]["why"]) == (
        "workflow",
        _by_setting(made.windows[first.folder])["SelectionFK.threshold"],
    )
    # A passive record: neither trigger nor mute, nothing to say.
    assert shot["settings"] == [] and shot["muting"] is None


def _history(folder: str, xmid_m: float) -> list[tuple[datetime | None, str, str]]:
    """Window `xmid_m` of run `folder`'s history, as its card says it: when, who, what."""
    card = client.get(f"/visualization/{folder}/dispersion/{xmid_m}/card").json()
    return [
        (None if one["at"] is None else datetime.fromisoformat(one["at"]), one["who"], one["text"])
        for one in card["history"]
    ]


def test_a_hand_runs_window_history_starts_with_the_users_run(run: str) -> None:
    started_at = run_manifest(run).started_at
    changes = read_changes(PROCESSING_DIR / run / "xmid_2.50")

    history = _history(run, 2.5)

    # Its run, the user's (made on PAC's pages), then each change PAC's pages made to it, at its
    # time: its pick, its Vs profile, its soils.
    assert history[0] == (started_at, "you", "Run started (active)")
    assert [(at, who) for at, who, _ in history[1:]] == [(one.at, "you") for one in changes]
    picked, inverted, soils = (text for *_, text in history[1:])
    pick, model = changes[0].result, changes[1].result
    assert picked.startswith(f"rayleigh_0 picked by hand (box): {pick['point_count']} points, ")
    assert inverted.startswith(f"Vs profile inverted: {model['layer_count']} layers down to ")
    assert soils == f"Soils inverted with {BUNDLED_MODEL}"
    # A window nothing was done to since its run: its run alone.
    assert [text for *_, text in _history(run, 8.5)] == ["Run started (active)"]


def test_a_workflow_runs_window_history_says_what_it_did_then_what_the_user_did(run: str) -> None:
    # A copy of the run as PACo's workflow writes one: mode 0 picked and inverted at 2.5 and
    # 5.5 m, as its record says; at 8.5 m, none read as mode 0. Its window at 2.5 m changed by no
    # one since (its history gone), its soils inverted by PACo's chat, which records none; the
    # one at 5.5 m picked and inverted again on PAC's pages (its history kept).
    picked = Choice(
        setting="rayleigh_0",
        value="5 to 40 Hz",
        why="Auto-pick along the line, margin 2 over the next best labeling",
    )
    bounded = Choice(setting="prior.max_depth_m", value="9", why="from its longest wavelength")
    unread = Choice(
        setting="rayleigh_0",
        value="none",
        why="none of its ridges reads as mode 0 beside its neighbours",
    )

    def record(manifest: RunManifest) -> WorkflowRun:
        return WorkflowRun(
            profile="shots",
            mode=ProcessingMode.ACTIVE,
            run_id=manifest.run_id,
            windows={
                "xmid_2.50": (picked, bounded),
                "xmid_5.50": (picked, bounded),
                "xmid_8.50": (unread,),
            },
        )

    folder = f"{run}-workflow-history"
    as_workflow_run(PROCESSING_DIR / run, PROCESSING_DIR / folder, record)
    manifest = run_manifest(folder)
    assert manifest.finished_at is not None
    ended_at = manifest.finished_at
    window = PROCESSING_DIR / folder / "xmid_2.50"
    (window / CHANGES_FILE).unlink()
    # Its soils' file dated an hour after the run's end, the only date saying when; its curve's and
    # Vs profile's files new (as a copy of the folder dates them): the record's time kept.
    soils_at = ended_at.replace(microsecond=0) + timedelta(hours=1)
    os.utime(window / MODEL_FILE, (soils_at.timestamp(), soils_at.timestamp()))
    for name in (CURVES_FILE, RESULT_FILE):
        os.utime(window / name)
    changes = read_changes(PROCESSING_DIR / folder / "xmid_5.50")

    # Its run, the workflow's; what it did in the window, as its record says, at the run's end;
    # its soils at their file's date, by the run's maker.
    assert _history(folder, 2.5) == [
        (manifest.started_at, "workflow", "Run started (active)"),
        (ended_at, "workflow", "rayleigh_0 picked automatically: 5 to 40 Hz"),
        (ended_at, "workflow", "Vs profile inverted"),
        (soils_at, "workflow", "Soils inverted"),
    ]
    # Picked and inverted again on PAC's pages: the user's, after the workflow's, at their times.
    history = _history(folder, 5.5)
    assert [(at, who) for at, who, _ in history[1:3]] == [(ended_at, "workflow")] * 2
    assert [(at, who) for at, who, _ in history[3:]] == [(one.at, "you") for one in changes]
    # None read as mode 0: why, as its record says.
    assert _history(folder, 8.5)[1:] == [
        (ended_at, "workflow", f"rayleigh_0 not picked: {unread.why}")
    ]


def test_a_stopped_workflow_runs_window_says_what_it_holds_when_its_records_say(run: str) -> None:
    # A copy of the run as PACo's workflow writes one, stopped while it inverted its windows: its
    # record as the run started (the settings given: none), its window at 2.5 m picked and
    # inverted, nothing recording it (no change, no record of picks), no soils.
    def record(manifest: RunManifest) -> WorkflowRun:
        return WorkflowRun(profile="shots", mode=ProcessingMode.ACTIVE, run_id=manifest.run_id)

    folder = f"{run}-workflow-stopped"
    as_workflow_run(PROCESSING_DIR / run, PROCESSING_DIR / folder, record)
    window = PROCESSING_DIR / folder / "xmid_2.50"
    for name in (CHANGES_FILE, EDITS_FILE, MODEL_FILE):
        (window / name).unlink()
    started_at = run_manifest(folder).started_at.replace(microsecond=0)
    dates = [started_at + timedelta(minutes=minutes) for minutes in (10, 20)]
    for name, at in zip((CURVES_FILE, RESULT_FILE), dates, strict=True):
        os.utime(window / name, (at.timestamp(), at.timestamp()))

    # What it holds, by the run's maker, at its files' dates: nothing else says when.
    assert _history(folder, 2.5)[1:] == [
        (dates[0], "workflow", "rayleigh_0 picked automatically"),
        (dates[1], "workflow", "Vs profile inverted"),
    ]
    # Its mode 0's pick recorded (as PAC's records of picks say an automatic one): its time,
    # not its file's.
    mark_auto(window, wave_type="rayleigh", modes=[0])
    picked_at = auto_at(window, wave_type="rayleigh", mode=0)
    history = _history(folder, 2.5)
    assert (picked_at, "workflow", "rayleigh_0 picked automatically") in history
    assert (dates[0], "workflow", "rayleigh_0 picked automatically") not in history


def test_a_workflow_runs_card_lists_the_window_lengths_it_tried(run: str, workflow: str) -> None:
    record = _record(workflow)
    kept = run_manifest(workflow).processing.windowing.receiver_count

    tried = client.get(f"/runs/{workflow}").json()["tried_lengths"]

    # Every length it tried, shortest first, the run's own kept: each one's trial windows passed
    # of those tried and its images, each said passed or not, as its record says.
    assert [(one["window_receiver_count"], one["kept"]) for one in tried] == [
        (one.window_receiver_count, one.window_receiver_count == kept)
        for one in record.tried_lengths
    ]
    for one, length in zip(tried, record.tried_lengths, strict=True):
        assert (one["passed_count"], one["compared_count"]) == (
            sum(length.passed),
            len(length.windows),
        )
        assert [image["passed"] for image in one["images"]] == list(length.passed)
        assert [image["xmid_m"] for image in one["images"]] == [2.5, 5.5, 8.5]
    # A run PAC's pages made: none.
    assert client.get(f"/runs/{run}").json()["tried_lengths"] == []


def test_a_lengths_images_are_a_few_spread_along_the_line_of_those_saved(run: str) -> None:
    # A length compared at seven windows, one's image not saved; another whose images are gone.
    windows = tuple(window_folder(1.5 + index) for index in range(7))
    passed = (True, False, True, False, True, False, True)

    def record(manifest: RunManifest) -> WorkflowRun:
        return WorkflowRun(
            profile="shots",
            mode=ProcessingMode.ACTIVE,
            run_id=manifest.run_id,
            tried_lengths=(
                TriedLength(window_receiver_count=4, windows=windows, passed=passed),
                TriedLength(window_receiver_count=8, windows=windows[:2], passed=passed[:2]),
            ),
        )

    folder = f"{run}-lengths"
    as_workflow_run(PROCESSING_DIR / run, PROCESSING_DIR / folder, record)
    for window in (*windows[:1], *windows[2:]):
        image = trial_figure(PROCESSING_DIR / folder, 4, window)
        image.parent.mkdir(parents=True)
        shutil.copyfile(PROCESSING_DIR / folder / "xmid_2.50" / TRIAL_FIGURE, image)

    shorter, longer = client.get(f"/runs/{folder}").json()["tried_lengths"]

    # Four of the six saved, the first and the last among them, each with its verdict; neither
    # length the run's own (6 receivers).
    assert [(one["xmid_m"], one["passed"]) for one in shorter["images"]] == [
        (1.5, True),
        (4.5, False),
        (5.5, True),
        (7.5, True),
    ]
    assert (shorter["passed_count"], shorter["compared_count"], shorter["kept"]) == (4, 7, False)
    assert (longer["images"], longer["passed_count"], longer["kept"]) == ([], 1, False)


def test_a_trial_image_is_served_and_nothing_else(workflow: str) -> None:
    length = _record(workflow).tried_lengths[0]
    count, (window, gone) = length.window_receiver_count, length.windows[:2]

    served = client.get(f"/visualization/{workflow}/trials/{count}/{xmid_of(window)}")

    assert served.status_code == 200 and served.headers["content-type"] == "image/png"
    assert served.content == trial_figure(PROCESSING_DIR / workflow, count, window).read_bytes()
    # A window or a length its record does not list: none. One it lists whose image is gone: not
    # there. A path out of the run: no window's middle.
    trial_figure(PROCESSING_DIR / workflow, count, gone).unlink()
    for path in (f"{count}/99.5", f"{count + 1}/{xmid_of(window)}", f"{count}/{xmid_of(gone)}"):
        assert client.get(f"/visualization/{workflow}/trials/{path}").status_code == 404
    assert client.get(f"/visualization/{workflow}/trials/{count}/%2E%2E").status_code == 422


def test_a_stage_switched_off_is_said_none_by_the_user(run: str) -> None:
    manifest = run_manifest(run)
    sent = LineProcessing.model_validate(processing("passive"))
    unwhitened = manifest.replace(
        processing=sent.replace(windows=sent.windows.without(WhitenOnebit))
    )

    card = {one.key: one for one in processing_settings(unwhitened, computed=False, record=None)}

    assert (card["whitening"].value, card["whitening"].origin) == ("none", "you")
    assert (card["normalization"].value, card["normalization"].origin) == ("one-bit", "default")
    assert "filtering" not in card  # off in the preset and the run


def test_a_setting_a_floats_noise_off_the_presets_is_the_presets(run: str) -> None:
    manifest = run_manifest(run)
    sent = LineProcessing.model_validate(processing("active"))
    band = next(step for step in sent.windows.steps if isinstance(step, DispersionPhaseShift))

    def origin(max_frequency_hz: float) -> str | None:
        """Who set the dispersion image's band, its top at `max_frequency_hz`."""
        changed = band.replace(max_frequency_hz=max_frequency_hz)
        line = processing("active", windows={DispersionPhaseShift: changed})
        ran = manifest.replace(processing=LineProcessing.model_validate(line))
        card = {one.key: one for one in processing_settings(ran, computed=False, record=None)}
        return card["band"].origin

    # Its top a float's rounding off the preset's (as 0.1 + 0.2 is off 0.3): the preset's; a
    # margin and more off it: the user's.
    assert origin(band.max_frequency_hz * (0.1 + 0.2) / 0.3) == "default"
    assert origin(band.max_frequency_hz * (1 + 2 * SETTING_MARGIN_FRACTION)) == "you"


def test_each_step_is_said_from_its_values() -> None:
    active = LineProcessing.model_validate(
        processing(
            "active",
            Shift(),
            Mute(
                min_time_s=0.01,
                max_time_s=0.5,
                min_velocity_m_per_s=100.0,
                max_velocity_m_per_s=800.0,
            ),
            windows={
                DispersionPhaseShift: DispersionPhaseShift(
                    wave_type="rayleigh",
                    min_frequency_hz=4.0,
                    max_frequency_hz=60.0,
                    min_velocity_m_per_s=80.0,
                    max_velocity_m_per_s=700.0,
                )
            },
        )
    )
    passive = LineProcessing.model_validate(
        processing(
            "passive",
            windows={
                SelectionFK: SelectionFK(
                    threshold=0.2, min_velocity_m_per_s=100.0, max_velocity_m_per_s=800.0
                ),
                WhitenOnebit: WhitenOnebitApodized(min_frequency_hz=5.0, max_frequency_hz=50.0),
            },
        )
    )
    said_active = (active.records, active.windows)
    said_passive = (passive.records, passive.windows)

    assert step_words("mute", said_active) == ("Mute", (f"100{DASH}800 m/s", f"0.01{DASH}0.5 s"))
    assert step_words("band", said_active) == (
        "Dispersion image",
        (f"4{DASH}60 Hz", f"80{DASH}700 m/s"),
    )
    assert step_words("selection", said_passive) == (
        "Segment selection",
        ("threshold 0.2", f"100{DASH}800 m/s"),
    )
    assert step_words("whitening", said_passive) == (
        "Whitening",
        ("one-bit, tapered", f"5{DASH}50 Hz"),
    )
    # The trigger, said with its mute; a trigger without one: its delay.
    assert step_words("trigger", said_active) is None
    shifted = Pipeline(steps=(Shift(trigger_time_s=0.0026),))
    assert step_words("trigger", (shifted,)) == ("Trigger", ("delay 2.6 ms",))


def test_a_windows_place_is_said_one_way_to_the_millimetre() -> None:
    # As the front end's xmidText: windows half a receiver spacing apart, float sums rounded.
    assert [xmid_text(xmid_m) for xmid_m in (2.5, 103.25, 0.125, 100.0, 12_345.5, 0.1 + 0.2)] == [
        "xmid 2.5 m",
        "xmid 103.25 m",
        "xmid 0.125 m",
        "xmid 100 m",
        "xmid 12\u202f345.5 m",
        "xmid 0.3 m",
    ]


def test_every_view_reads_what_was_saved_and_computes_nothing(
    run: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _computing_raises(monkeypatch)

    for path in (
        f"/runs/{run}",
        f"/visualization/{run}/sources/2.5",
        f"/visualization/{run}/records/overview",
        f"/visualization/{run}/records/1.mseed/card",
        f"/visualization/{run}/records/1.mseed/spectra",
        f"/visualization/{run}/dispersion/overview",
        *(f"/visualization/{run}/dispersion/{xmid_m}/card" for xmid_m in (2.5, 5.5, 8.5)),
        f"/visualization/{run}/inversion/overview",
        f"/visualization/{run}/inversion/2.5/card",
        f"/visualization/{run}/inversion/2.5/chains",
        f"/visualization/{run}/petro/overview",
        f"/visualization/{run}/petro/2.5/card",
        *(route.format(folder=run) for route in LINE_ROUTES),
        f"/dispersion/{run}/modes",
        f"/dispersion/{run}/picked",
    ):
        assert client.get(path).status_code == 200, path


def test_a_run_saved_without_its_reports_says_so_until_it_is_measured(run: str) -> None:
    folder = _copy(run, "unmeasured")
    made = _reports(run)
    for path in made:
        (PROCESSING_DIR / folder / path).unlink()

    # Its card counts its units saved without their report: 2 records, 3 images, 2 M0s, 2
    # inversions and 2 soil columns.
    assert client.get(f"/runs/{folder}").json()["unmeasured_count"] == len(made) == 11
    # Each stage says so, and each unit's card: no report, what its files hold shown.
    records = client.get(f"/visualization/{folder}/records/overview").json()
    assert records["summary"] == "2 records · 2 without a report"
    assert records["legend"] == {"none": "no report"}
    windows = client.get(f"/visualization/{folder}/dispersion/overview").json()
    assert windows["summary"] == "3 windows · 2 picked by hand · 3 without a report"
    for stage in ("inversion", "petro"):
        overview = client.get(f"/visualization/{folder}/{stage}/overview").json()
        assert "2 without a report" in overview["summary"].split(" · "), stage
    units = {"records": "1.mseed", "dispersion": "2.5", "inversion": "2.5", "petro": "2.5"}
    cards = {
        stage: client.get(f"/visualization/{folder}/{stage}/{unit}/card").json()
        for stage, unit in units.items()
    }
    for stage, card in cards.items():
        assert card["status"] == "none" and card["measures"] == [], stage
        assert card["no_report"] is True, stage
    assert cards["records"]["windows"] == ["xmid_2.50", "xmid_5.50", "xmid_8.50"]
    assert _texts(cards["dispersion"])[0].startswith("rayleigh_0 picked by hand: ")
    assert cards["inversion"]["profile"] and cards["inversion"]["curves"]
    assert cards["petro"]["column"] and cards["petro"]["curves"]

    measuring = client.post("/jobs/measuring", json={"folder": folder}).json()
    # A measuring takes no stop: asked one, it says so and goes on.
    refused = client.post(f"/jobs/{measuring['id']}/stop")
    job = _wait(measuring)

    assert refused.status_code == 409 and "cannot be stopped" in refused.json()["detail"]
    assert job["kind"] == "measuring" and job["state"] == "succeeded"
    # Every report written again as the run's jobs wrote it.
    assert _reports(folder) == made
    assert client.get(f"/runs/{folder}").json()["unmeasured_count"] == 0
    for stage, unit in units.items():
        assert (
            client.get(f"/visualization/{folder}/{stage}/overview").json()["summary"]
            == client.get(f"/visualization/{run}/{stage}/overview").json()["summary"]
        ), stage
        card = client.get(f"/visualization/{folder}/{stage}/{unit}/card").json()
        assert card["no_report"] is False and card["measures"], stage


def test_the_runs_jobs_leave_its_line_saved(run: str) -> None:
    run_folder = PROCESSING_DIR / run

    # Each of the line's products saved, made of its windows as they are.
    assert unsaved(run_folder) == ()
    assert all((run_folder / kind.FILE).exists() for kind in PRODUCTS)
    comparison = load_product(run_folder, PetroComparison)
    assert comparison is not None and comparison.card is not None
    assert comparison.card.name == BUNDLED_MODEL


def test_a_run_inverted_with_an_imported_model_names_it_and_is_measured_with_it(
    run: str, imported_models: Path
) -> None:
    folder = _copy(run, "imported-model")
    assert client.post(
        "/petro_inversion/models", content=silex_model_zip("site_a"), headers=ZIP
    ).is_success
    config = {"folder": folder, "positions_m": [2.5], "model_name": "site_a", "workers": 1}

    job = _wait(client.post("/jobs/petro_inversion", json=config).json())

    # The line saved with the imported model's card, its name on the page.
    assert job["state"] == "succeeded" and job["errors"] == []
    comparison = load_product(PROCESSING_DIR / folder, PetroComparison)
    assert comparison is not None and comparison.card is not None
    assert comparison.card.name == "site_a"
    summary = client.get(f"/visualization/{folder}/petro/overview").json()["summary"]
    assert summary.startswith("3 windows · Silex model site_a · ")
    card = client.get(f"/visualization/{folder}/petro/2.5/card").json()
    assert card["model"] == "site_a" and card["settings"][0]["value"] == "site_a"
    # Measured again with it, the model the run's configuration names; without it, saying so.
    assert (
        _wait(client.post("/jobs/measuring", json={"folder": folder}).json())["state"]
        == "succeeded"
    )
    shutil.rmtree(imported_models / "site_a")
    failed = _wait(client.post("/jobs/measuring", json={"folder": folder}).json())
    assert failed["state"] == "failed" and "Unknown Silex model 'site_a'" in failed["error"]


@pytest.mark.parametrize("petro", [False, True], ids=["seismic", "petrophysical"])
def test_a_stopped_job_leaves_the_line_made_of_the_window_that_finished(
    run: str, petro: bool
) -> None:
    folder = _copy(run, f"stopped-{petro}")
    stop = threading.Event()

    def on_progress(done: int, _total: int, _error: object) -> None:
        # Stopped once its first window finished, the other's under way.
        if done >= 1:
            stop.set()

    with pytest.raises(Stopped) as raised:
        if petro:
            config = {
                "folder": folder,
                "positions_m": [2.5, 5.5],
                "model_name": BUNDLED_MODEL,
                "workers": 1,
            }
            run_petro_inversion(PetroInversionRunConfig.model_validate(config), on_progress, stop)
        else:
            config = {
                "folder": folder,
                "positions_m": [2.5, 5.5],
                "modes": [0],
                "prior": PRIOR,
                "sampling": SAMPLING,
                "workers": 1,
            }
            run_inversion(InversionRunConfig.model_validate(config), on_progress, stop)

    # The window that finished kept, as sigpipe says it; the line made of the windows as the job
    # left them.
    finished = cast(tuple[InversionOutcome | PetroOutcome, ...], raised.value.kept)
    assert [one.error_type for one in finished] == [None]
    assert unsaved(PROCESSING_DIR / folder) == ()


def test_a_pick_saves_the_line_before_its_answer(run: str) -> None:
    folder = _copy(run, "picked")
    run_folder = PROCESSING_DIR / folder

    # Mode 0 picked in the window not inverted.
    assert client.post(f"/dispersion/{folder}/windows/8.5/picks/box", json=BOX).status_code == 200

    assert unsaved(run_folder) == ()
    sections = load_product(run_folder, PseudoSections)
    assert sections is not None
    assert sections.model_dump_json(exclude={"made_of"}) == pseudo_sections(
        run_folder
    ).model_dump_json(exclude={"made_of"})


def test_a_picks_figures_are_drawn_to_their_end_when_pac_exits(
    run: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _copy(run, "exiting")
    drawing = threading.Event()
    release = threading.Event()

    def draw(*_: object) -> None:
        drawing.set()
        release.wait(10)

    monkeypatch.setattr(history, "save_line_figures", draw)

    # A pick answered on a daemon thread, as the test client's workers are.
    worker = threading.Thread(target=pick_box, args=(folder, 8.5, Box(**BOX)), daemon=True)
    worker.start()
    worker.join()

    assert drawing.wait(10)
    figures = [one for one in threading.enumerate() if one.name.startswith("line figures")]
    release.set()
    # Its figures' thread is no daemon, whoever started it: PAC's exit waits for it.
    assert figures and not any(one.daemon for one in figures)


def test_two_picks_at_once_leave_the_line_made_of_both(run: str) -> None:
    folder = _copy(run, "two-picks")
    box = Box(**BOX).replace(min_frequency_hz=12)

    def pick(xmid_m: float) -> DispersionCurve:
        return pick_box(folder, xmid_m, box)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(pick, (2.5, 8.5)))

    assert unsaved(PROCESSING_DIR / folder) == ()


def test_a_run_saved_before_its_line_says_so_until_it_is_measured(run: str) -> None:
    folder = _copy(run, "unsaved")
    run_folder = PROCESSING_DIR / folder
    read = [
        *(route.format(folder=folder) for route in LINE_ROUTES),
        f"/visualization/{folder}/inversion/2.5/chains",
        f"/visualization/{folder}/petro/overview",
        f"/visualization/{folder}/petro/2.5/card",
    ]
    before = {path: client.get(path).json() for path in read}
    for kind in PRODUCTS:
        (run_folder / kind.FILE).unlink()
    (run_folder / "xmid_2.50" / CHAINS_FILE).unlink()

    # Each line view and the chains say what only the run's Measure saves, and the run's card
    # what it lacks.
    for path in (route.format(folder=folder) for route in LINE_ROUTES):
        answer = client.get(path)
        assert (answer.status_code, answer.json()) == (404, NOT_SAVED), path
    chains = client.get(f"/visualization/{folder}/inversion/2.5/chains")
    assert (chains.status_code, chains.json()) == (404, NOT_SAVED)
    card = client.get(f"/runs/{folder}").json()
    assert card["unmeasured_count"] == 1
    assert card["unsaved"] == [
        "pseudo-sections",
        "velocity section",
        "comparison of picked and modeled curves",
        "soil sections",
        "soil columns' fit",
    ]

    job = _wait(client.post("/jobs/measuring", json={"folder": folder}).json())

    assert job["state"] == "succeeded"
    card = client.get(f"/runs/{folder}").json()
    assert (card["unmeasured_count"], card["unsaved"]) == (0, [])
    for path in read:
        assert client.get(path).json() == before[path], path


def test_a_line_with_one_window_left_needs_two_and_is_saved(run: str) -> None:
    folder = _copy(run, "one-left")

    # Mode 0 picked again in 5.5: its inversion and soil column set aside, the line saved again.
    assert client.post(f"/dispersion/{folder}/windows/5.5/picks/box", json=BOX).status_code == 200

    for path, sentence in (
        (f"/inversion/{folder}/velocity_section", "Needs 2 inverted windows."),
        (
            f"/inversion/{folder}/pseudo_section_comparison/0",
            "Needs 2 windows with a pick and a model.",
        ),
        (f"/petro_inversion/{folder}/soil_section", "Needs 2 windows with a soil column."),
        (
            f"/petro_inversion/{folder}/shear_velocity_section",
            "Needs 2 windows with a soil column.",
        ),
        (
            f"/petro_inversion/{folder}/pseudo_section_comparison",
            "Needs 2 windows with a pick and a soil column.",
        ),
    ):
        answer = client.get(path)
        assert (answer.status_code, answer.json()) == (404, {"detail": sentence}), path
    assert client.get(f"/runs/{folder}").json()["unsaved"] == []
