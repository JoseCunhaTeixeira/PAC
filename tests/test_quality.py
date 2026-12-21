"""Visualization's API on a synthetic run (tests/synthetic.py): what a run's files give, stage
by stage (the run's card and its profile, the shots each window stacks, records, images and picks,
seismic and petrophysical inversions), each unit by its measures against sigpipe's limits."""

import ast
import json
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NoReturn, cast

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient
from paco.assistant.record import (
    ASSISTANT_FILE,
    Event,
    Failure,
    Mark,
    WindowCheck,
    write_assistant_record,
)
from paco.assistant.session import SESSIONS_FOLDER
from paco.assistant.session import save as save_session
from paco.assistant.session import start as start_session
from sigpipe.algorithms import measures as sigpipe_measures
from sigpipe.algorithms.dispersion.sections import grids_of, pseudo_section
from sigpipe.algorithms.grounds.sections.petro import petro_grid, rock_physics_grid
from sigpipe.algorithms.grounds.sections.velocity import profile_section, velocity_grid
from sigpipe.algorithms.inversion.dispersion.petro.catalog import range_gaps
from sigpipe.algorithms.inversion.dispersion.seismic import transdimensional
from sigpipe.algorithms.inversion.dispersion.seismic.chains import chain_series, inversion_chains
from sigpipe.algorithms.measures.curve import measure_curve
from sigpipe.algorithms.measures.image import coherent_columns, measure_image
from sigpipe.algorithms.measures.model import measure_inversion, measure_model
from sigpipe.algorithms.measures.pick import measure_pick
from sigpipe.algorithms.measures.signal import measure_signal, profile_reach, selection_measures
from sigpipe.algorithms.measures.soil import measure_petro, measure_soil
from sigpipe.algorithms.measures.traces import trace_snrs
from sigpipe.algorithms.records.spectra import stream_spectra
from sigpipe.applications.profile.folder import (
    IMAGE_FILE,
    STREAM_FILE,
    ProfileProduct,
    Stage,
    computing,
    load_image,
)
from sigpipe.applications.profile.inversion import (
    CHAINS_FILE,
    RESULT_FILE,
    InversionSection,
    comparison_grids,
    inversion_comparisons,
    inversion_section,
    load_result,
)
from sigpipe.applications.profile.manifest import (
    MANIFEST_FILE,
    InversionOutcome,
    PetroOutcome,
    RunManifest,
)
from sigpipe.applications.profile.petro import (
    PetroComparison,
    petro_comparison,
    petro_models,
    petro_sections,
)
from sigpipe.applications.profile.petro import comparison_grids as petro_comparison_grids
from sigpipe.applications.profile.picking import (
    CURVES_FILE,
    PseudoSections,
    load_curves,
    pseudo_sections,
    save_curves,
)
from sigpipe.applications.profile.processing import ProcessingMode, ProfileProcessing
from sigpipe.applications.profile.products import (
    PRODUCTS,
    load_product,
    save_profile_products,
    unsaved,
)
from sigpipe.figures.style import coordination_number_colors, soil_colors
from sigpipe.objects.acquisition.window import Windowing
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.dispersion.picking import Box
from sigpipe.objects.grounds.petro_model import PetroGrid
from sigpipe.objects.grounds.sections import ProfileSection, RockPhysicsGrid
from sigpipe.objects.grounds.velocity_model import VelocityGrid
from sigpipe.objects.inversion.chains import (
    DEPTH_SERIES_PREFIX,
    LAYER_COUNT,
    LAYER_SHEAR_VELOCITY_PREFIX,
    LAYER_THICKNESS_PREFIX,
    NOISE_FACTOR,
)
from sigpipe.objects.measures.report import (
    CurveReport,
    ImageReport,
    Measure,
    ModelReport,
    SignalReport,
    SoilReport,
    report_path,
)
from sigpipe.objects.records.selection import Selection
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.dispersion import (
    DispersionPhaseShift,
    StackImagesLinear,
    StackImagesRidgeEntropy,
    StackImagesRoot,
)
from sigpipe.pipelines.steps.records import (
    FilterIIR,
    Mute,
    SelectionFK,
    Shift,
    StackLinear,
    StackPhaseWeighted,
    StackRoot,
    WhitenOnebit,
    WhitenOnebitApodized,
)
from sigpipe.running.tasks import Stopped

from pac.api import jobs
from pac.api.main import app
from pac.api.routers import modeling as modeling_routes
from pac.bookkeeping import history
from pac.bookkeeping.changes import record_pick
from pac.bookkeeping.history import Change, Method, read_changes, record_change
from pac.bookkeeping.origin import mark_auto, mark_edited
from pac.io.dispersion_images import pick_box
from pac.io.drawings import DRAWING_FILE, SECTION_GRID_FILE
from pac.io.paths import PROCESSING_DIR
from pac.io.petro_inversion import get_petro_section, get_rock_physics_section
from pac.io.quality import inversion as inversion_quality
from pac.io.quality.files import run_manifest, shot_distances
from pac.io.quality.runs import SETTING_MARGIN_FRACTION, processing_settings
from pac.io.quality.settings import step_words
from pac.io.quality.view import (
    DASH,
    INFORMATION,
    measured_status,
    number,
    state_lines,
    xmid_text,
)
from pac.models.inversion import InversionRunConfig
from pac.models.jobs import WindowError
from pac.models.petro_inversion import PetroInversionRunConfig
from pac.models.visualization import ThinnedColumn
from pac.runners.inversion import run_inversion, run_petro_inversion
from pac.views import thinned_column

from .assistant_runs import (
    CURVE_REFUSAL,
    INVERSION_CHOICES,
    MODEL_REFUSAL,
    assistant_run,
    checked_run,
    old_workflow_run,
)
from .growing import computed_so_far, finish_window
from .synthetic import BUNDLED_MODEL, ZIP, processing, silex_model_zip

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
# What a view answers where only the run's Measure saves what it reads: a profile's product not
# saved since its windows changed, a window's chains or a record's spectra saved before they were.
NOT_SAVED = {"detail": "Not saved yet. Measure the run to save it.", "needs_measuring": True}
# The profile's views, each read from one of the profile's products.
PROFILE_ROUTES = (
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
# sigpipe's measures and the profile's builders: a view calling one computes what sigpipe saved.
COMPUTING = (
    measure_signal,
    selection_measures,
    profile_reach,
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
    profile_section,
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


def _facts(card: dict[str, Any]) -> dict[tuple[str, str], str]:
    """A card's facts (or a window's shots'), by what each describes and its label: its value."""
    return {(one["of"], one["label"]): one["value"] for one in card["facts"]}


def _levels(card: dict[str, Any]) -> dict[tuple[str, str], tuple[str, str]]:
    """A card's facts, by what each describes and its label: its value and its level."""
    return {(one["of"], one["label"]): (one["value"], one["level"]) for one in card["facts"]}


def _paco(card: dict[str, Any]) -> list[tuple[str, str, str]]:
    """A card's rows of PACo's checks: each mark's words, what it did, its level."""
    return [
        (one["label"], one["value"], one["level"]) for one in card["facts"] if one["of"] == "paco"
    ]


def _computing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """sigpipe's measures and the profile's builders made to raise wherever they are bound (a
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


def test_a_run_the_ai_agent_dropped_is_listed_replaced(run: str) -> None:
    profile, _, run_id = run.partition("/")
    assistant = start_session(profile, ProcessingMode.ACTIVE, PROCESSING_DIR)
    save_session(assistant.replace(replaced_runs=(run_id,)), PROCESSING_DIR)
    try:
        profiles = {one["profile"]: one for one in client.get("/runs").json()}
        entry = next(one for one in profiles[profile]["runs"] if one["folder"] == run)
        assert entry["replaced"] is True
    finally:
        shutil.rmtree(PROCESSING_DIR / profile / SESSIONS_FOLDER / assistant.id)


def test_a_run_cards_windows_are_the_receivers_sigpipe_built_them_of(run: str) -> None:
    # A window built on receivers no rule of the run's windowing gives (as a profile of uneven
    # spacing, or a window of its own): drawn on its window.json's receivers, as sigpipe built it.
    folder = _copy(run, "receivers")
    path = PROCESSING_DIR / folder / "xmid_5.50" / "window.json"
    window = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(window | {"receiver_indices": [4, 5, 6, 7]}), encoding="utf-8")

    card = client.get(f"/runs/{folder}").json()

    ends = {one["xmid_m"]: (one["first_x_m"], one["last_x_m"]) for one in card["windows"]}
    assert ends == {2.5: (0.0, 5.0), 5.5: (4.0, 7.0), 8.5: (6.0, 11.0)}


def test_a_run_card_says_each_setting(run: str) -> None:
    card = client.get(f"/runs/{run}").json()

    assert (card["profile"], card["record_kind"]) == ("shots", "field")
    # The old workflow's trials gone (a PACo run's history and reasons its own:
    # test_a_paco_run_says_so_with_its_history_and_reasons).
    assert not {"tried", "tried_lengths", "reasons"} & set(card)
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
    band = settings["band"]
    assert band["label"] == "Dispersion image"
    assert (band["value"], band["details"]) == (f"0{DASH}100 Hz", [f"1{DASH}1000 m/s"])
    assert (settings["reach"]["label"], settings["reach"]["value"]) == (
        "Shots used",
        "any distance",
    )
    records = settings["records"]
    assert (records["value"], records["details"]) == ("2 of 2", ["all used"])
    # The curves: how many windows were picked.
    curves = settings["curves"]
    assert (curves["value"], curves["details"]) == ("2 of 3", ["windows picked"])
    profiles = settings["profiles"]
    assert (profiles["label"], profiles["value"], profiles["details"]) == (
        "Vs profiles",
        "2 of 3",
        ["windows inverted"],
    )
    # The profile: every receiver, both shots, each window's first and last receivers.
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
    assert _facts(sources) == {
        ("shots", "Stacked"): "2 shots",
        ("shots", "From its center"): "7.5 m",
        ("shots", "On its left"): "1",
        ("shots", "On its right"): "1",
    }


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
    # Refused by the run's cleaning, whoever wrote it there: said one way, as its record's card.
    assert (shots["1.mseed"]["use"], shots["1.mseed"]["why"]) == (
        "excluded",
        "refused by the cleaning",
    )
    assert shots["2.mseed"]["use"] == "far"
    assert shots["2.mseed"]["why"] == "10.5 m from its center, too far (beyond 10 m)"
    # Each reason in full, in its row: no hover to say it again.
    assert _facts(sources) == {
        ("shots", "Stacked"): "none",
        ("shots", "Not used: farther than 10 m"): "1 shot",
        ("shots", "Not used: refused by the cleaning"): "1 shot",
    }
    card = client.get(f"/runs/{folder}").json()
    reach = next(one for one in card["settings"] if one["key"] == "reach")
    assert reach["value"] == "up to 10 m"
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
    # A long profile's range as typed, 1_500 m: not "any distance" (as an older sigpipe's stand-in
    # for none, 1_000 m, was read before the runs holding it were converted).
    windowing = Windowing(receiver_count=24, max_distance_m=1_500.0)

    assert shot_distances(windowing) == (0.0, 1_500.0)
    assert shot_distances(windowing.replace(max_distance_m=None)) == (0.0, None)


def test_an_old_workflow_run_whose_windows_hold_their_own_shot_range_is_said_so(run: str) -> None:
    # A copy of the run as PACo's old workflow made one (its manifest's versions name it): its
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

    # The window's own range, not the profile's: the other shot beyond it.
    shots = {one["name"]: one for one in sources["shots"]}
    assert shots["1.mseed"]["use"] == "used"
    assert shots["2.mseed"]["use"] == "far"
    assert shots["2.mseed"]["why"] == "10.5 m from its center, too far (beyond 6 m)"
    assert _facts(sources)[("shots", "Not used: farther than 6 m")] == "1 shot"
    # The run's card: the ranges told window by window, and no one reach drawn.
    settings = {one["key"]: one for one in card["settings"]}
    reach = settings["reach"]
    assert reach["value"] == "window by window"
    assert reach["details"] == [
        "from each window's center",
        "1 of 3 windows with a range of its own",
        "the others any distance",
    ]
    assert card["reach_m"] is None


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
    assert (records["value"], records["details"]) == ("1 of 2", ["1 refused"])
    # The record left out by the cleaning refused, its badge saying why.
    assert [one["status"] for one in overview["cells"]] == ["refused", "pass"]
    assert overview["legend"]["refused"] == "refused"
    assert overview["summary"] == "2 records · 1 within limits · 1 refused · 1 trace left out"
    assert (left["status"], left["why"]) == ("refused", "Refused by the cleaning")
    assert _levels(left)[("windows", "Refused by")] == ("the cleaning", "error")
    assert _facts(kept)[("windows", "Traces left out at")] == "3 m"
    assert kept["excluded_traces"] == [3]
    # The windows it serves in one row, named as every page names a window: by its xmid.
    assert re.fullmatch(
        r"\d+ windows?, xmid [\d.]+(\u2013[\d.]+)? m", _facts(kept)[("windows", "Used by")]
    )
    assert ("windows", "Xmids") not in _facts(kept)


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
    # Its settings in a passive profile's order: no shots; the filter off, as by default, not said;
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
    # Each named as the Computing page names it.
    assert said["slicing"] == ("Slicing", "1 s", ["every 1 s"])
    assert (said["whitening"][0], said["normalization"][0]) == (
        "Spectral whitening",
        "Temporal normalization",
    )
    assert said["selection"] == ("Segment selection", "threshold 0", [])
    assert said["stacking"] == ("Correlation stacking", "phase-weighted", ["\u03bd 2"])
    xmid_m = card["windows"][0]["xmid_m"]

    sources = client.get(f"/visualization/{job['run']}/sources/{xmid_m}").json()

    assert sources["passive"] is True and sources["shots"] == []
    (stacked,) = sources["facts"]
    assert (stacked["of"], stacked["label"]) == ("records", "Stacked")
    assert stacked["tip"] == "In a passive profile, every record serves every window"
    # Its stacked correlations' spectra, as the job saved them: each trace's, 0 to 1.
    spectra = client.get(f"/visualization/{job['run']}/dispersion/{xmid_m}/spectra").json()
    assert len(spectra["amplitudes"]) == len(spectra["positions_m"]) > 1
    assert {len(one) for one in spectra["amplitudes"]} == {len(spectra["frequencies_hz"])}
    assert max(max(one) for one in spectra["amplitudes"]) == 1.0
    assert spectra["min_frequency_hz"] is None and spectra["max_frequency_hz"] is None
    # Its fk selection, as the job saved it: every segment's ratio, kept or not; measured on its
    # card, in its table, not said again in a row of its own.
    selection = Selection.model_validate(
        client.get(f"/visualization/{job['run']}/dispersion/{xmid_m}/selection").json()
    )
    assert selection.threshold == 0.0 and selection.segment_count > 0
    window = client.get(f"/visualization/{job['run']}/dispersion/{xmid_m}/card").json()
    assert any(one["of"] == "selection" for one in window["measures"])
    assert all(of != "selection" for of, _ in _facts(window))


def test_a_runs_images_and_picks_are_shown_by_their_measures(run: str) -> None:
    overview = client.get(f"/visualization/{run}/dispersion/overview").json()

    assert overview["summary"] == "3 windows · 2 picked by hand · 2 within limits · 1 not picked"
    cells = {one["x_m"]: one for one in overview["cells"]}
    assert cells[8.5]["status"] == "none" and cells[8.5]["value"] is None
    # A curve picked by hand, as it is; its image by its measures: beyond limits that are
    # information, still within its limits, the information a line of its own.
    assert cells[2.5]["status"] == "pass" and cells[2.5]["value"] > 0
    image_lines = cells[2.5]["hover"][1:3]
    assert image_lines[0] == "Image: within limits"
    assert image_lines[1].startswith("For information: ")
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
    assert curve["title"] == "Curve"
    assert curve["legend"] == {"hand": "picked by hand", "none": "not picked"}

    card = client.get(f"/visualization/{run}/dispersion/2.5/card").json()

    # What it was made with, as the run's: the preset's shots and band.
    assert [one["label"] for one in card["settings"]] == [
        "Shots used",
        "Frequencies",
        "Phase velocities",
    ]
    facts = _facts(card)
    assert facts[("rayleigh_0", "Picked")] == "by hand" and ("rayleigh_0", "Points") in facts
    # Its image's measures in its table, those beyond limits that are information among them.
    assert any(one["of"] == "image" and not one["passed"] for one in card["measures"])

    unpicked = client.get(f"/visualization/{run}/dispersion/8.5/card").json()
    assert unpicked["status"] == "none" and _facts(unpicked)[("curve", "Picked")] == "no"


def test_a_window_whose_only_curve_is_a_higher_modes_is_counted_not_picked(run: str) -> None:
    folder = _copy(run, "higher-mode")
    window = PROCESSING_DIR / folder / "xmid_8.50"
    image = load_image(window)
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
    save_curves(window, image, (mode_1,))

    overview = client.get(f"/visualization/{folder}/dispersion/overview").json()

    # The windows counted by their mode 0, as their states are: the counts add up to them; its
    # mode 1, picked by hand, named in its hover and dotted under its cell.
    assert overview["summary"] == "3 windows · 2 picked by hand · 2 within limits · 1 not picked"
    cell = next(one for one in overview["cells"] if one["x_m"] == 8.5)
    assert cell["status"] == "none" and cell["modes"] == [1]
    assert "Curve: not picked" in cell["hover"] and "Picked: rayleigh_1" in cell["hover"]


def test_the_profile_modes_say_how_each_was_picked_and_its_labels_margin(run: str) -> None:
    folder = _copy(run, "modes")
    window = PROCESSING_DIR / folder / "xmid_2.50"
    # PAC's Auto-pick of the profile's modes: mode 0 and mode 1 saved, both marked automatic, its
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

    facts = _facts(client.get(f"/visualization/{folder}/dispersion/2.5/card").json())
    names = ("rayleigh_0", "rayleigh_1")

    assert facts[("rayleigh_0", "Picked")] == "automatically"
    assert (facts[("rayleigh_1", "Picked")], facts[("rayleigh_1", "Points")]) == (
        "automatically",
        "11",
    )
    labeled = [(facts[(mode, "Labeled at")], facts[(mode, "Label margin")]) for mode in names]
    assert labeled == [(f"8{DASH}50 Hz", "12.5"), (f"30{DASH}50 Hz", "0.4")]
    assert facts[("rayleigh_1", "Label")] == "open: relabel by hand"
    assert ("rayleigh_0", "Label") not in facts

    # Mode 1 changed by hand: the user's, no label of the profile's said for it.
    mark_edited(window, wave_type="rayleigh", mode=mode_1.mode)
    facts = _facts(client.get(f"/visualization/{folder}/dispersion/2.5/card").json())
    assert facts[("rayleigh_1", "Picked")] == "by hand"
    assert facts[("rayleigh_0", "Labeled at")] == f"8{DASH}50 Hz"
    assert {("rayleigh_1", label) for label in ("Labeled at", "Label margin", "Label")}.isdisjoint(
        facts
    )


def test_a_label_without_its_band_is_said_not_recorded_never_read_from_zero(run: str) -> None:
    folder = _copy(run, "labels-band")
    window = PROCESSING_DIR / folder / "xmid_2.50"
    (mode_0,) = load_curves(window)
    mark_auto(window, wave_type="rayleigh", modes=[mode_0.mode])
    # A record of the profile's labels that holds no lowest frequency (as an older PAC wrote it).
    said: dict[str, Any] = {
        "labels": {
            "modes": {"rayleigh_0": {"max_frequency_hz": 50.0, "margin": 3.0}},
            "anchors": [],
        }
    }
    record_pick(window, "auto", mode_0.mode, said, mode_0, None, ())

    facts = _facts(client.get(f"/visualization/{folder}/dispersion/2.5/card").json())

    # Said as it is: no band recorded, none made up for it (not 0 to 50 Hz).
    labeled = (facts[("rayleigh_0", "Labeled at")], facts[("rayleigh_0", "Label margin")])
    assert labeled == ("no band recorded", "3")
    assert not any(f"0{DASH}50 Hz" in value for value in facts.values())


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
    assert all("spread" not in one for one in settings.values())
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
    assert {key: value for key, value in card["column"].items() if key not in from_report} == {
        key: value for key, value in measured["column"].items() if key not in from_report
    }
    # Not known without its report: none, not an empty list.
    assert card["column"]["interface_fractions"] is None
    assert card["column"]["informed_depth_m"] is None
    assert (
        card["measures"]
        == card["convergence"]
        == card["fits"]
        == card["acceptance_fractions"]
        == []
    )
    # What its files hold (here nothing fixed); the depth modeled, its report's, not shown.
    assert _facts(card).items() < _facts(measured).items()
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
    # The profile's section made of the inversion as it was: not saved until the profile is saved
    # again of the older one (as a pick or the Measure job save it).
    assert client.get(f"/inversion/{folder}/velocity_section").json() == NOT_SAVED
    save_profile_products(PROCESSING_DIR / folder)
    section = client.get(f"/inversion/{folder}/velocity_section").json()

    # Visualization only reads: none of them shown, none made.
    column = card["column"]
    assert column["interface_fractions"] == []
    (curve,) = card["curves"]
    assert curve["spread_frequencies_hz"] == curve["spread_low_velocities_m_per_s"] == []
    # The depth informed is the one it measured, as in the run's own card and section.
    current = client.get(f"/visualization/{run}/inversion/5.5/card").json()
    assert column["informed_depth_m"] == current["column"]["informed_depth_m"]
    informed = [one for one in card["measures"] if one["name"] == "informed_depth_m"]
    assert informed == [one for one in current["measures"] if one["name"] == "informed_depth_m"]
    assert informed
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

    # The jobs' sections, each smoothed along the profile too, then their pseudo-section
    # comparisons, each by wavelength too.
    assert {
        "SeismicInversion_VelocitySection_0000.png",
        "SeismicInversion_VelocitySection_0000_lateralsmooth.png",
        "SeismicInversion_PseudoSectionComparison_0000_rayleigh_0.png",
        "SeismicInversion_PseudoSectionComparison_0000_rayleigh_0_wavelength.png",
        "PetroInversion_Section_0000.png",
        "PetroInversion_Section_0000_lateralsmooth.png",
        # The profile at a glance.
        "SeismicInversion_ProfileSummary_0000.png",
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
    # An active window stacks images, not correlations: none of them, no spectra of them, no fk
    # selection; each said empty, a window's usual state, not a missing page.
    assert client.get(f"/visualization/{run}/dispersion/2.5/gathers").json() == []
    assert client.get(f"/visualization/{run}/dispersion/2.5/spectra").json() is None
    assert client.get(f"/visualization/{run}/dispersion/2.5/selection").json() is None
    assert client.get(f"/visualization/{run}/dispersion/99/selection").status_code == 404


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
    # No reason said: PAC's pages chose them.
    assert not any(
        one["why"] for kind in ("window", "inversion", "petro") for one in cards[kind]["settings"]
    )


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
    petro = client.get(f"/visualization/{folder}/petro/2.5/card").json()
    records = client.get(f"/visualization/{folder}/records/overview").json()

    # Each verdict the report's, at the limit it was judged at: its measures, its table's rows.
    assert [Measure.model_validate(one) for one in inversion["measures"]] == [
        judged(one) for one in model.measures
    ]
    assert [Measure.model_validate(one) for one in petro["measures"]] == [
        judged(one) for one in soil.measures
    ]
    # The depth modeled, its report's, a row beside the depth informed.
    depth_m = model.inversion.max_depth_m
    assert _facts(inversion)[("model", "Depth modeled")] == f"{number(depth_m)} m"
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
    column = card["column"]
    # The ensemble by default: each depth's median of the kept models; its fit named.
    assert column["model"] == "ensemble" and column["top_depths_m"][0] == 0
    assert any(one["of"] == "fit" for one in card["measures"])
    assert len(column["top_depths_m"]) == len(column["shear_velocities_m_per_s"]) <= 401
    # The kept models' 10th and 90th percentiles at each depth (sigpipe's band, every 5 cm), as
    # the curve's band.
    depths_m = column["spread_depths_m"]
    low_shear_velocities_m_per_s = column["spread_low_shear_velocities_m_per_s"]
    high_shear_velocities_m_per_s = column["spread_high_shear_velocities_m_per_s"]
    assert 0 < len(depths_m) == len(low_shear_velocities_m_per_s) <= 400
    assert len(high_shear_velocities_m_per_s) == len(depths_m)
    assert depths_m[0] == 0.025 and depths_m[-1] < column["max_depth_m"]
    assert all(
        low_m_per_s <= high_m_per_s
        for low_m_per_s, high_m_per_s in zip(
            low_shear_velocities_m_per_s, high_shear_velocities_m_per_s, strict=True
        )
    )
    # Their relative uncertainty U at the same depths.
    assert len(column["relative_uncertainties"]) == len(depths_m)
    assert all(one >= 0 for one in column["relative_uncertainties"])
    # Where they place interfaces, the fraction of them per 0.5 m from the surface down.
    assert column["interface_depth_step_m"] == 0.5 and column["interface_fractions"]
    assert all(0 <= one <= 1 for one in column["interface_fractions"])
    assert column["max_half_space_depth_m"] == 5.0 and column["max_depth_m"] > 0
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
    best = client.get(f"/visualization/{run}/inversion/2.5/card?model=best").json()
    assert best["column"]["model"] == "best"
    assert client.get(f"/visualization/{run}/inversion/2.5/card?model=nope").status_code == 422
    unmodeled = client.get(f"/visualization/{run}/inversion/8.5/card").json()
    assert unmodeled["inverted"] is False
    assert _facts(unmodeled) == {("model", "Model"): "not inverted"}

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


# The grounds as sigpipe names them: the sections' and the column's answers; a window's model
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

    # sigpipe's ProfileSection, but for what the page does not draw: each window's spread of
    # velocities (thousands of depths a window) and the grid of their stds.
    ProfileSection.model_validate(answer)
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


def test_the_column_names_its_shear_velocities(run: str) -> None:
    column = client.get(f"/visualization/{run}/inversion/2.5/card").json()["column"]

    assert set(column) == {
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


def test_the_column_is_sigpipes_thinned_column(run: str) -> None:
    column = client.get(f"/visualization/{run}/inversion/2.5/card").json()["column"]
    result = load_result(PROCESSING_DIR / run / "xmid_2.50")
    assert result is not None

    thinned = thinned_column(result.models["ensemble"], result.shear_velocity_spread)

    # The layers and the kept models' spread, thinned as sigpipe thins them, as sigpipe's object.
    answered = ThinnedColumn.model_validate(
        {name: column[name] for name in ThinnedColumn.model_fields}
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
    """A copy of run `run`, run `run_id` of its profile, as sigpipe's profile runner leaves it while
    it computes it, its first `finished` windows done (tests/growing.py): its folder, and `run`'s
    manifest, whose windows finish_window finishes."""
    folder = f"shots/{run_id}"
    return folder, computed_so_far(PROCESSING_DIR / run, PROCESSING_DIR / folder, finished)


@pytest.mark.parametrize("written", [None, "growing", "completed"])
def test_a_run_being_computed_is_listed_its_finished_windows_read_a_pick_measure_or_inversion_waits(
    run: str, written: str | None
) -> None:
    # A copy of the run as sigpipe's profile runner holds it while it computes it (its lock held,
    # naming the runner): as it starts, no run.json yet; its first window finished, its run.json
    # growing with it, its end None; or one saying it completed (PACo's run_profile writes it so
    # before its picks and the profile's products, the lock still held). Being computed whatever its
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
    # A copy of the run as its profile runner leaves it when its process is killed after its first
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

    # A pick elsewhere on the profile: the profile saved again reads every window's inversion.
    answer = client.post(f"/dispersion/{folder}/windows/8.5/picks/box", json=BOX)

    assert answer.status_code == 409 and EARLIER in answer.json()["detail"]
    # The pick saved and recorded, the profile not.
    picked = load_curves(PROCESSING_DIR / folder / "xmid_8.50")
    assert [curve.mode for curve in picked] == [0]
    assert [change.how for change in read_changes(PROCESSING_DIR / folder / "xmid_8.50")] == ["box"]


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
    assert card["measures"] and card["status"] in ("pass", "beyond")
    # How far its pick was extended to the model's band at each end, in Hz, reported.
    extensions = {
        one["name"]: one for one in card["measures"] if one["name"].endswith("_extension_hz")
    }
    assert set(extensions) == {"low_frequency_extension_hz", "high_frequency_extension_hz"}
    assert all(one["unit"] == "Hz" and one["value"] >= 0 for one in extensions.values())
    layers = [value for (_, label), value in _facts(card).items() if label.startswith("Layer ")]
    # A row a layer, its N as a number is written: a whole one without decimals.
    numbers = column["coordination_numbers"]
    assert len(layers) == len(column["soils"]) == len(numbers)
    assert all(value.endswith(f", N {n:g}") for value, n in zip(layers, numbers, strict=True))
    # Its water table said once: its report's measure, no fact beside it.
    assert any(one["name"] == "water_table_depth_m" for one in card["measures"])
    assert ("soil", "Water table") not in _facts(card)


def test_a_soil_column_without_its_report_shows_its_column(run: str) -> None:
    folder = _copy(run, "soil-no-report")
    (PROCESSING_DIR / folder / "xmid_2.50" / "PetroInversion_Report_0000.json").unlink()
    save_profile_products(
        PROCESSING_DIR / folder
    )  # as upgrade_runs.py saves an older run's profile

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
    # Its facts its files' alone, its water table among them (no measure says it).
    assert _facts(card)[("soil", "Water table")].endswith(" m")
    assert ("soil", "Layer 1") in _facts(card)
    assert {
        key: value for key, value in _facts(card).items() if key != ("soil", "Water table")
    } == (_facts(measured))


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

    # The coherent band at the image's top, a second ridge: information, said so.
    warned = [measure("band_at_max_frequency", 1.0, 0.0), measure("competing_ridges", 0.75, 0.7)]
    assert measured_status(warned) == "pass"
    assert state_lines("pass", warned) == [
        "Within limits",
        "For information: coherent band reaches the highest frequency, competing ridges",
    ]
    # A ridge at the velocity range's top: beyond a limit.
    assert (
        measured_status([*warned, measure("ridge_at_max_velocity_fraction", 0.5, 0.2)]) == "beyond"
    )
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
        *(route.format(folder="nope") for route in PROFILE_ROUTES),
    ):
        assert client.get(path).status_code == 404, path
    # A path out of the processing folder: no run's spelling, refused as a body's is.
    assert client.get("/visualization/..%2F..%2Fetc/inversion/overview").status_code == 422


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


def test_a_step_past_its_parameter_s_whole_range_is_said_as_sigpipe_says_it() -> None:
    # sigpipe's rule (its own tests hold it), the card's moves and series said by it: never
    # written again in PAC.
    assert inversion_quality.whole_range_moves is transdimensional.whole_range_moves


def test_a_filter_is_said_between_the_mute_and_the_dispersion_image(run: str) -> None:
    manifest = run_manifest(run)
    muting = Mute(min_velocity_m_per_s=100.0, max_velocity_m_per_s=800.0)
    filtering = FilterIIR(min_frequency_hz=5.0, max_frequency_hz=50.0)
    sent = processing("active", Shift(), muting, filtering, receiver_count=6, receiver_step=3)
    filtered = manifest.replace(processing=ProfileProcessing.model_validate(sent))

    card = {one.key: one for one in processing_settings(filtered)}

    # The active profile's order: the mute, then the filter, then the dispersion image and its
    # stack.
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
        "Spectral filtering",
        f"5{DASH}50 Hz",
    )


def test_a_runs_silex_model_says_the_curves_it_leaves_out(run: str) -> None:
    # A copy of the run, its Silex model said not to cover the curve at 5.5 m.
    folder = _copy(run, "soils-left-out")
    path = PROCESSING_DIR / folder / PetroComparison.FILE
    comparison = PetroComparison.load(path)
    comparison.replace(coverage={**comparison.coverage, "xmid_5.50": ("too_slow",)}).save(path)

    (setting,) = client.get(f"/visualization/{folder}/petro/2.5/card").json()["settings"]

    assert comparison.card is not None
    slowest_m_per_s, _ = comparison.card.velocities_allowed_m_per_s
    assert setting["why"] == f"the others: 1 slower than {slowest_m_per_s:.0f} m/s"


def test_a_records_own_trigger_and_mute_are_said_record_by_record(run: str) -> None:
    # The workflow's run: its first record shifted and muted by steps of its own.
    manifest = run_manifest(run)
    sent = ProfileProcessing.model_validate(processing("active"))
    detrends, saving = sent.records.steps[:2], sent.records.steps[2:]
    muting = Mute(min_velocity_m_per_s=100.0)
    own = sent.records.replace(steps=(Shift(trigger_time_s=0.02), *detrends, muting, *saving))
    names = [record.name for record in manifest.records]
    ran = manifest.replace(
        processing=sent.replace(record_steps={names[0]: own}),
        versions={**manifest.versions, "PACo": "0.1.0"},
    )

    card = {one.key: one for one in processing_settings(ran)}

    assert (card["trigger"].value, card["mute"].value) == ("record by record", "record by record")
    assert card["mute"].details == (f"1 of {len(names)} records with its own",)


def test_a_windows_own_band_is_said_window_by_window(run: str) -> None:
    # An old workflow's run: its first window imaged in a band of its own.
    manifest = run_manifest(run)
    sent = ProfileProcessing.model_validate(processing("active"))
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

    card = {one.key: one for one in processing_settings(ran)}

    assert card["band"].value == "window by window"
    # The profile's velocity grid, every window's, on a line of its own.
    assert card["band"].details == (f"1 of {len(folders)} windows with its own", f"1{DASH}1000 m/s")


@pytest.fixture(scope="module")
def workflow(run: str) -> str:
    """The run as PACo's old workflow made one (tests/assistant_runs.py's old_workflow_run): each
    shot shifted and muted by steps of its own, the window at 2.5 m with a shot range and a band
    of its own, its record and the lengths it tried beside it; its folder."""
    folder = f"{run}-workflow"
    old_workflow_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    return folder


# Every unit a card: the run's records, windows, inversions and soils.
UNITS = (
    "records/1.mseed",
    "records/2.mseed",
    "dispersion/2.5",
    "dispersion/5.5",
    "inversion/2.5",
    "petro/2.5",
)


def test_no_card_names_who_set_a_setting(run: str, workflow: str) -> None:
    # The run's tiles and every card's settings say their values, not who set them.
    for folder in (run, workflow):
        cards = [
            client.get(f"/runs/{folder}").json(),
            *(client.get(f"/visualization/{folder}/{unit}/card").json() for unit in UNITS),
        ]
        settings = [setting for card in cards for setting in card["settings"]]
        assert settings and all("origin" not in setting for setting in settings)


def test_a_window_card_has_no_history_nor_badge_of_its_own(run: str, workflow: str) -> None:
    # A window's card: what its image and curves hold, their measures and its settings, no
    # history, no badge of its own (its image's and its curves' stand beside its image).
    for folder in (run, workflow):
        card = client.get(f"/visualization/{folder}/dispersion/2.5/card").json()
        assert card["facts"] and card["measures"] and card["settings"]
        assert {"history", "parts", "stacks"}.isdisjoint(card)
        assert card["status"] == "none"


def test_every_card_holds_its_measures(run: str, checked: str) -> None:
    manifest = RunManifest.load(PROCESSING_DIR / run / MANIFEST_FILE)
    (record,) = (one for one in manifest.records if one.name == "1.mseed")
    signal = SignalReport.load(report_path(PROCESSING_DIR / run / record.folder / STREAM_FILE))
    window = PROCESSING_DIR / checked / "xmid_5.50"
    image = ImageReport.load(report_path(window / IMAGE_FILE))
    curve = CurveReport.load(report_path(window / CURVES_FILE))

    records = client.get(f"/visualization/{run}/records/1.mseed/card").json()
    windows = client.get(f"/visualization/{checked}/dispersion/5.5/card").json()

    # A record's: its signal report's. A window's: its image's, then its mode 0's under the
    # mode's name, which titles its table.
    assert signal.measures and image.measures and curve.measures
    assert [Measure.model_validate(one) for one in records["measures"]] == list(signal.measures)
    assert [Measure.model_validate(one) for one in windows["measures"]] == [
        *image.measures,
        *(one.replace(of="rayleigh_0") for one in curve.measures),
    ]


def test_a_card_names_its_measures_whose_limit_is_information(run: str) -> None:
    card = client.get(f"/visualization/{run}/dispersion/2.5/card").json()

    # Its image's coherent band at its frequencies' ends: information, its rows said so.
    names = list(dict.fromkeys(one["name"] for one in card["measures"]))
    assert card["information"] == [name for name in names if name in INFORMATION]
    assert {"band_at_min_frequency", "band_at_max_frequency"} <= set(card["information"])


def test_no_card_holds_sentences(run: str) -> None:
    # What a card says that no measure holds is a fact, a row of its tables (its value, no
    # limit): no sentence on any card, nor on a window's shots, which its card shows.
    units = {"records": "1.mseed", "dispersion": "2.5", "inversion": "2.5", "petro": "2.5"}
    answers = [
        *(
            client.get(f"/visualization/{run}/{stage}/{unit}/card").json()
            for stage, unit in units.items()
        ),
        client.get(f"/visualization/{run}/sources/5.5").json(),
    ]

    for answer in answers:
        assert "sentences" not in answer and answer["facts"]


def test_the_inversion_card_keeps_its_checks_and_reasons(run: str) -> None:
    # A copy of the run as PACo's assistant writes one (assistant_run): its window at 2.5 m
    # inverted by the assistant, the one at 5.5 m again on PAC's page.
    folder = f"{run}-assistant"
    assistant_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)

    card = client.get(f"/visualization/{folder}/inversion/2.5/card").json()
    by_hand = client.get(f"/visualization/{folder}/inversion/5.5/card").json()

    # Its checks, and each of its record's choices with its reason, after the bound it is for
    # where they are two.
    why = {one.setting: one.why for one in INVERSION_CHOICES}
    assert card["measures"]
    assert {one["key"]: one["why"] for one in card["settings"]} == {
        "layers": "",
        "vs": f"lowest: {why['prior.min_shear_velocity_m_per_s']}. "
        f"Highest: {why['prior.max_shear_velocity_m_per_s']}",
        "thickness": "",
        "depth": why["prior.max_depth_m"],
        "drop": "",
        "ratio": "",
        "effort": why["sampling.iteration_count"],
    }
    # Inverted again on PAC's page: its record's choices older than it, none said.
    assert by_hand["measures"] and not any(one["why"] for one in by_hand["settings"])


def test_a_run_card_names_the_windows_the_assistant_left_out(run: str) -> None:
    folder = f"{run}-left-out"
    assistant_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)

    card = client.get(f"/runs/{folder}").json()

    # Its window at 8.5 m left out by the user at the assistant's picks; a run of PAC's, none.
    assert card["left_out_m"] == [8.5]
    assert client.get(f"/runs/{run}").json()["left_out_m"] == []


@pytest.fixture(scope="module")
def checked(run: str) -> str:
    """The run as PACo writes one once its checks judged it (tests/assistant_runs.py's
    checked_run); its processing folder."""
    folder = f"{run}-checked"
    checked_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    return folder


def _cells(folder: str, stage: str) -> dict[float, dict[str, Any]]:
    """Run `folder`'s cells of `stage` along the profile, by their middle."""
    overview = client.get(f"/visualization/{folder}/{stage}/overview").json()
    return {one["x_m"]: one for one in overview["cells"]}


def test_a_refused_curve_says_refused_with_why(checked: str) -> None:
    cell = _cells(checked, "dispersion")[5.5]
    card = client.get(f"/visualization/{checked}/dispersion/5.5/card").json()

    # Refused by PACo's check, its file as PACo saved it: the window refused, why said.
    assert cell["status"] == "refused" and cell["parts"][1] == "refused"
    assert "Curve: refused" in cell["hover"] and CURVE_REFUSAL in cell["hover"]
    assert card["curve_badges"] == {"rayleigh_0": {"status": "refused", "why": CURVE_REFUSAL}}
    # PACo's check a row of its Checks, an error.
    assert _paco(card) == [(CURVE_REFUSAL, "refused", "error")]


def test_a_curve_taken_back_says_beyond_limits_and_kept_by_you(checked: str) -> None:
    kept = client.get(f"/visualization/{checked}/dispersion/2.5/card").json()

    # PACo's refusal overruled: a warning, its row and its badge.
    assert kept["curve_badges"]["rayleigh_0"] == {"status": "beyond", "why": "Kept by you"}
    assert _paco(kept) == [(CURVE_REFUSAL, "refused, kept by you", "warning")]
    assert _cells(checked, "dispersion")[2.5]["parts"][1] == "beyond"


def test_paco_s_marks_are_rows_at_their_level_a_flag_beyond_limits(run: str) -> None:
    # A copy of the run PACo checked, its curve at 5.5 m flagged with a faint ridge and noted for
    # its aliasing zone.
    folder = f"{run}-marked"
    record = checked_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    flag, note = "Its ridge is faint.", "Under 4 m, its wavelengths may alias."
    marked = WindowCheck(
        verdict="marked",
        marks=(Mark(check="faint_ridge", said=flag), Mark(check="aliasing_zone", said=note)),
    )
    noted = WindowCheck(verdict="passed", marks=(Mark(check="aliasing_zone", said=note),))
    curves = {**record.curves, "xmid_5.50": marked, "xmid_2.50": noted}
    write_assistant_record(record.replace(curves=curves, taken_back=()), PROCESSING_DIR / folder)

    flagged = client.get(f"/visualization/{folder}/dispersion/5.5/card").json()
    informed = client.get(f"/visualization/{folder}/dispersion/2.5/card").json()
    measured = CurveReport.load(report_path(PROCESSING_DIR / folder / "xmid_2.50" / CURVES_FILE))

    # A flag a warning, its badge beyond limits and its words on hover; a note an information,
    # the curve as its measures are.
    assert _paco(flagged) == [(flag, "marked", "warning"), (note, "note", "info")]
    assert flagged["curve_badges"]["rayleigh_0"] == {"status": "beyond", "why": flag}
    assert _cells(folder, "dispersion")[5.5]["parts"][1] == "beyond"
    assert _paco(informed) == [(note, "note", "info")]
    status = measured_status(measured.measures)
    assert informed["curve_badges"]["rayleigh_0"] == {"status": status, "why": ""}


def test_the_dispersion_card_badges_its_image_and_each_curve(checked: str) -> None:
    card = client.get(f"/visualization/{checked}/dispersion/5.5/card").json()
    cell = _cells(checked, "dispersion")[5.5]

    # Its image by its measures, as its cell's first part; a badge for each curve measured, by its
    # mode's name (its mode 0). The card's own none: its badges stand beside its image.
    assert card["image_status"] == cell["parts"][0] and card["image_status"] in ("pass", "beyond")
    assert list(card["curve_badges"]) == ["rayleigh_0"]
    assert card["status"] == "none"


def test_a_refused_model_says_refused_and_left_out_of_the_section(checked: str) -> None:
    cell = _cells(checked, "inversion")[2.5]
    card = client.get(f"/visualization/{checked}/inversion/2.5/card").json()

    # Refused by PACo's check, its file as PACo saved it: why, and out of the profile's section.
    why = f"{MODEL_REFUSAL} Left out of the profile's section."
    assert (card["status"], card["why"]) == ("refused", why)
    assert cell["status"] == "refused" and why in cell["hover"]
    assert _paco(card) == [(MODEL_REFUSAL, "refused", "error")]


def test_a_model_inverted_again_by_hand_says_its_measures_and_inverted_by_you(
    run: str, checked: str
) -> None:
    again = client.get(f"/visualization/{checked}/inversion/5.5/card").json()
    # The same model in PAC's own run: by its measures, nothing said.
    own = client.get(f"/visualization/{run}/inversion/5.5/card").json()

    # Its file no longer as PACo saved it: the user's, PACo's refusal gone, its row too.
    assert (again["status"], again["why"]) == (own["status"], "Inverted by you")
    assert own["why"] == "" and _paco(again) == []
    assert _cells(checked, "inversion")[5.5]["status"] == own["status"]


def test_a_hand_pick_is_kept_apart_as_picked(run: str) -> None:
    cell = _cells(run, "dispersion")[2.5]
    card = client.get(f"/visualization/{run}/dispersion/2.5/card").json()
    report = CurveReport.load(report_path(PROCESSING_DIR / run / "xmid_2.50" / CURVES_FILE))

    # Picked by hand on PAC's page: the user's, as they picked it, not judged by its measures
    # (none in its table); its window as its image is.
    assert card["curve_badges"]["rayleigh_0"] == {"status": "hand", "why": ""}
    assert cell["parts"][1] == "hand" and cell["status"] == cell["parts"][0]
    assert report.measures and all(one["of"] != "rayleigh_0" for one in card["measures"])
    assert _facts(card)[("rayleigh_0", "Picked")] == "by hand"


def test_a_model_paco_failed_to_invert_says_failed(run: str) -> None:
    # A copy of the run PACo checked, its inversion of the window at 8.5 m failed.
    folder = f"{run}-failed-model"
    record = checked_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    error = "ValueError: no mode 0 at its picks"
    failed = record.replace(failures=(Failure(where="xmid_8.50", error=error),))
    write_assistant_record(failed, PROCESSING_DIR / folder)

    card = client.get(f"/visualization/{folder}/inversion/8.5/card").json()
    cell = _cells(folder, "inversion")[8.5]

    why = f"Failed to invert: {error}"
    assert (card["status"], card["why"]) == ("failed", why)
    assert cell["status"] == "failed" and why in cell["hover"]


def test_a_record_that_failed_to_preprocess_says_failed(run: str) -> None:
    folder = _copy(run, "record-failed")
    path = PROCESSING_DIR / folder / "run.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["records"][0].update(status="failed", error="ValueError: unreadable")
    path.write_text(json.dumps(manifest), encoding="utf-8")

    overview = client.get(f"/visualization/{folder}/records/overview").json()
    card = client.get(f"/visualization/{folder}/records/1.mseed/card").json()

    why = "Failed to preprocess: ValueError: unreadable"
    assert (card["status"], card["why"]) == ("failed", why)
    assert overview["cells"][0]["status"] == "failed" and why in overview["cells"][0]["hover"]
    assert overview["legend"]["failed"] == "failed"


def test_a_window_outside_the_silex_models_range_says_refused(run: str) -> None:
    # A copy of the run, its Silex model said not to cover the window at 8.5 m, which holds no
    # soil column: the range check refused it.
    folder = _copy(run, "soils-refused")
    path = PROCESSING_DIR / folder / PetroComparison.FILE
    comparison = PetroComparison.load(path)
    comparison.replace(coverage={**comparison.coverage, "xmid_8.50": ("too_slow",)}).save(path)

    card = client.get(f"/visualization/{folder}/petro/8.5/card").json()

    assert comparison.card is not None
    slowest_m_per_s, _ = comparison.card.velocities_allowed_m_per_s
    why = f"Outside the model's range: slower than {slowest_m_per_s:.0f} m/s"
    assert (card["status"], card["why"]) == ("refused", why)
    assert _cells(folder, "petro")[8.5]["status"] == "refused"
    assert _levels(card)[("soil", "Silex model's range")][1] == "error"


def test_an_older_run_badges_by_its_measures_alone(run: str) -> None:
    # A run PACo wrote before its checks (assistant_run's: its record holds none).
    folder = f"{run}-older"
    assistant_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)

    for stage in ("dispersion", "inversion"):
        statuses = {xmid_m: cell["status"] for xmid_m, cell in _cells(run, stage).items()}
        assert {
            xmid_m: cell["status"] for xmid_m, cell in _cells(folder, stage).items()
        } == statuses
    # Its window inverted again on PAC's page: no model of PACo's to tell it from.
    assert client.get(f"/visualization/{folder}/inversion/5.5/card").json()["why"] == ""


def test_an_old_workflow_run_still_displays(workflow: str) -> None:
    # A run PACo's old workflow made: its card, every stage and every unit shown, its record
    # (workflow.json) and the lengths it tried ignored, nothing deleted from it.
    folder = PROCESSING_DIR / workflow
    files = {path.relative_to(folder) for path in folder.rglob("*")}
    assert {Path("workflow.json"), Path("trials")} <= files

    card = client.get(f"/runs/{workflow}").json()

    assert "tried_lengths" not in card and not any(one["why"] for one in card["settings"])
    for stage in ("records", "dispersion", "inversion", "petro"):
        assert client.get(f"/visualization/{workflow}/{stage}/overview").status_code == 200
    for unit in UNITS:
        assert client.get(f"/visualization/{workflow}/{unit}/card").status_code == 200
    assert files <= {path.relative_to(folder) for path in folder.rglob("*")}


def _settings(card: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """A card's settings by their keys."""
    return {one["key"]: one for one in card["settings"]}


def test_an_old_workflow_runs_record_says_its_own_trigger_and_mute(workflow: str) -> None:
    card = client.get(f"/visualization/{workflow}/records/1.mseed/card").json()
    gather = client.get(f"/visualization/{workflow}/records/1.mseed/gather").json()

    settings = _settings(card)
    assert list(settings) == ["trigger", "mute"]
    # Its own delay; the other shot's beside.
    trigger = settings["trigger"]
    assert (trigger["value"], trigger["details"]) == ("delay 4 ms", ["other shots: 6 ms"])
    # Its own mute: what it keeps; the other shot's beside.
    mute = settings["mute"]
    assert mute["value"] == "from 150 m/s"
    assert mute["details"] == [
        "signal width 0.02 s",
        "taper 10 samples",
        "other shots: slowest 180 m/s",
    ]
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


def test_an_old_workflow_runs_window_says_its_own_shots_and_band(workflow: str) -> None:
    card = _settings(client.get(f"/visualization/{workflow}/dispersion/2.5/card").json())
    other = _settings(client.get(f"/visualization/{workflow}/dispersion/5.5/card").json())

    assert list(card) == ["reach", "frequencies", "velocities"]
    # Its own shot range; the other windows', the profile's.
    assert (card["reach"]["value"], card["reach"]["details"]) == (
        f"1{DASH}12 m",
        ["from its center", "other windows: any distance"],
    )
    # Its own band; the others' as the profile's.
    frequencies = card["frequencies"]
    assert (frequencies["label"], frequencies["value"]) == ("Frequencies", f"5{DASH}60 Hz")
    assert frequencies["details"] == [
        "other windows: lowest frequency 0 Hz, highest frequency 100 Hz"
    ]
    # The profile's velocity grid, at every window.
    for velocities in (card["velocities"], other["velocities"]):
        assert (velocities["label"], velocities["value"], velocities["details"]) == (
            "Phase velocities",
            f"1{DASH}1000 m/s",
            [],
        )
    # A window with no range of its own: the profile's, the other windows' spread beside.
    assert other["reach"]["details"] == [
        "from its center",
        f"other windows: nearest shot 0{DASH}1 m, farthest shot 12 m",
    ]


def test_an_old_workflow_runs_card_says_its_units_own_settings(workflow: str) -> None:
    settings = _settings(client.get(f"/runs/{workflow}").json())

    # Its band window by window, the profile's velocity grid on a line of its own.
    assert (settings["band"]["value"], settings["band"]["details"]) == (
        "window by window",
        ["1 of 3 windows with its own", f"1{DASH}1000 m/s"],
    )
    # Each shot's own trigger and mute.
    assert settings["trigger"]["value"] == settings["mute"]["value"] == "record by record"


def test_a_hand_runs_record_says_its_mute(run: str) -> None:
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
    assert (mute["value"], mute["details"], mute["why"]) == (f"100{DASH}800 m/s", [], "")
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


def test_an_old_workflow_runs_passive_window_says_its_own_selection() -> None:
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
    # A copy of the run as PACo's old workflow made one: the first window's segment selection its
    # own.
    folder = _copy(job["run"], "workflow")
    manifest = run_manifest(folder)
    windows = manifest.processing.windows
    strict = SelectionFK(threshold=0.25, flip_negatives=True)
    own = windows.replace(
        steps=tuple(strict if isinstance(step, SelectionFK) else step for step in windows.steps)
    )
    manifest.replace(processing=manifest.processing.replace(window_steps={first.folder: own})).save(
        PROCESSING_DIR / folder / "run.json"
    )

    card = _settings(client.get(f"/visualization/{folder}/dispersion/{first.xmid_m}/card").json())
    shot = client.get(f"/visualization/{folder}/records/1.mseed/card").json()

    # No shots, no shot range; its segments the profile's, its selection its own.
    assert list(card) == ["slicing", "selection", "frequencies", "velocities"]
    assert (card["slicing"]["value"], card["slicing"]["details"]) == ("1 s", ["every 1 s"])
    assert (card["selection"]["value"], card["selection"]["details"]) == (
        "threshold 0.25",
        ["other windows: 0"],
    )
    # A passive record: neither trigger nor mute, nothing to say.
    assert shot["settings"] == [] and shot["muting"] is None


def test_a_stage_switched_off_is_said_off_as_the_page_says_it(run: str) -> None:
    manifest = run_manifest(run)
    sent = ProfileProcessing.model_validate(processing("passive"))
    unwhitened = manifest.replace(
        processing=sent.replace(windows=sent.windows.without(WhitenOnebit))
    )

    card = {one.key: one for one in processing_settings(unwhitened)}

    assert (card["whitening"].value, card["normalization"].value) == ("off", "one-bit")
    assert "filtering" not in card  # off in the preset and the run


def test_a_windows_band_a_floats_noise_off_the_profiles_is_the_profiles(run: str) -> None:
    manifest = run_manifest(run)
    sent = ProfileProcessing.model_validate(processing("active"))
    imaging = sent.windows.first(DispersionPhaseShift)
    assert imaging is not None
    first = manifest.windows[0].folder

    def band(max_frequency_hz: float) -> str:
        """The run's band, its first window's top at `max_frequency_hz`."""
        changed = imaging.replace(max_frequency_hz=max_frequency_hz)
        own = sent.windows.replace(
            steps=tuple(changed if step is imaging else step for step in sent.windows.steps)
        )
        ran = manifest.replace(processing=sent.replace(window_steps={first: own}))
        card = {one.key: one for one in processing_settings(ran)}
        return card["band"].value

    # Its top a float's rounding off the profile's (as 0.1 + 0.2 is off 0.3): the profile's; a
    # margin and more off it: its own.
    assert band(imaging.max_frequency_hz * (0.1 + 0.2) / 0.3) != "window by window"
    assert band(imaging.max_frequency_hz * (1 + 2 * SETTING_MARGIN_FRACTION)) == "window by window"


def test_each_step_is_said_from_its_values() -> None:
    active = ProfileProcessing.model_validate(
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
    passive = ProfileProcessing.model_validate(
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

    assert step_words("mute", said_active) == (
        "Signal muting",
        (f"100{DASH}800 m/s", f"0.01{DASH}0.5 s"),
    )
    assert step_words("band", said_active) == (
        "Dispersion image",
        (f"4{DASH}60 Hz", f"80{DASH}700 m/s"),
    )
    assert step_words("selection", said_passive) == (
        "Segment selection",
        ("threshold 0.2", f"100{DASH}800 m/s"),
    )
    assert step_words("whitening", said_passive) == (
        "Spectral whitening",
        ("one-bit, tapered", f"5{DASH}50 Hz"),
    )
    # The trigger, said with its mute; a trigger without one: its delay.
    assert step_words("trigger", said_active) is None
    shifted = Pipeline(steps=(Shift(trigger_time_s=0.0026),))
    assert step_words("trigger", (shifted,)) == ("Trigger", ("delay 2.6 ms",))


def test_every_stacking_is_said_by_its_name_and_the_values_it_ran_with() -> None:
    # PACo stacks a profile's images by ridge entropy too: the card names it, never "none". Two runs
    # differing by a stack's value alone read apart, in the pages' words (Root n, Power's nu).
    said = {
        step.step: step_words(stage, (Pipeline(steps=(step,)),))
        for stage, steps in (
            ("stacking", (StackLinear(), StackRoot(root_order=3), StackPhaseWeighted())),
            (
                "image_stacking",
                (StackImagesLinear(), StackImagesRoot(root_order=3), StackImagesRidgeEntropy()),
            ),
        )
        for step in steps
    }

    assert said == {
        "StackLinear": ("Correlation stacking", ("linear",)),
        "StackRoot": ("Correlation stacking", ("root", "n 3")),
        "StackPhaseWeighted": ("Correlation stacking", ("phase-weighted", "\u03bd 2")),
        "StackImagesLinear": ("Dispersion image stacking", ("linear",)),
        "StackImagesRoot": ("Dispersion image stacking", ("root", "n 3")),
        "StackImagesRidgeEntropy": ("Dispersion image stacking", ("ridge entropy", "sharpness 5")),
    }


def test_a_filter_is_said_with_its_kind_and_order() -> None:
    filtering = Pipeline(steps=(FilterIIR(min_frequency_hz=5.0, max_frequency_hz=120.0, order=6),))

    assert step_words("filtering", (filtering,)) == (
        "Spectral filtering",
        (f"5{DASH}120 Hz", "IIR, order 6"),
    )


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
        *(route.format(folder=run) for route in PROFILE_ROUTES),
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
    assert _facts(cards["dispersion"])[("rayleigh_0", "Picked")] == "by hand"
    assert cards["inversion"]["column"] and cards["inversion"]["curves"]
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
        # Its checks, on every card.
        assert card["no_report"] is False and card["measures"], stage


def test_the_runs_jobs_leave_its_profile_saved(run: str) -> None:
    run_folder = PROCESSING_DIR / run

    # Each of the profile's products saved, made of its windows as they are.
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

    # The profile saved with the imported model's card, its name on the page.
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
def test_a_stopped_job_leaves_the_profile_made_of_the_window_that_finished(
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

    # The window that finished kept, as sigpipe says it; the profile made of the windows as the job
    # left them.
    finished = cast(tuple[InversionOutcome | PetroOutcome, ...], raised.value.kept)
    assert [one.error_type for one in finished] == [None]
    assert unsaved(PROCESSING_DIR / folder) == ()


def test_a_pick_saves_the_profile_before_its_answer(run: str) -> None:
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

    monkeypatch.setattr(history, "save_profile_figures", draw)

    # A pick answered on a daemon thread, as the test client's workers are.
    worker = threading.Thread(target=pick_box, args=(folder, 8.5, Box(**BOX)), daemon=True)
    worker.start()
    worker.join()

    assert drawing.wait(10)
    figures = [one for one in threading.enumerate() if one.name.startswith("profile figures")]
    release.set()
    # Its figures' thread is no daemon, whoever started it: PAC's exit waits for it.
    assert figures and not any(one.daemon for one in figures)


def test_quick_picks_wait_for_one_redraw_of_the_profile(
    run: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_folder = PROCESSING_DIR / _copy(run, "redraws")
    drawing = threading.Event()
    release = threading.Event()
    drawn: list[tuple[type[ProfileProduct], ...]] = []

    def draw(_: Path, kinds: tuple[type[ProfileProduct], ...]) -> None:
        drawn.append(kinds)
        drawing.set()
        release.wait(10)

    monkeypatch.setattr(history, "save_profile_products", lambda *_: (PseudoSections,))  # pyright: ignore[reportUnknownLambdaType]
    monkeypatch.setattr(history, "save_profile_figures", draw)

    history.profile_changed(run_folder)
    assert drawing.wait(10)
    # Four picks while the first's figures are drawn: one redraw waits for them all.
    for _ in range(4):
        history.profile_changed(run_folder)
    release.set()
    for figures in [one for one in threading.enumerate() if one.name.startswith("profile figures")]:
        figures.join(10)

    assert drawn == [(PseudoSections,), (PseudoSections,)]


def test_two_picks_at_once_leave_the_profile_made_of_both(run: str) -> None:
    folder = _copy(run, "two-picks")
    box = Box(**BOX).replace(min_frequency_hz=12)

    def pick(xmid_m: float) -> DispersionCurve:
        return pick_box(folder, xmid_m, box)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(pick, (2.5, 8.5)))

    assert unsaved(PROCESSING_DIR / folder) == ()


def test_a_run_saved_before_its_profile_says_so_until_it_is_measured(run: str) -> None:
    folder = _copy(run, "unsaved")
    run_folder = PROCESSING_DIR / folder
    read = [
        *(route.format(folder=folder) for route in PROFILE_ROUTES),
        f"/visualization/{folder}/inversion/2.5/chains",
        f"/visualization/{folder}/petro/overview",
        f"/visualization/{folder}/petro/2.5/card",
    ]
    before = {path: client.get(path).json() for path in read}
    for kind in PRODUCTS:
        (run_folder / kind.FILE).unlink()
    (run_folder / "xmid_2.50" / CHAINS_FILE).unlink()

    # Each profile view and the chains say what only the run's Measure saves, and the run's card
    # what it lacks.
    for path in (route.format(folder=folder) for route in PROFILE_ROUTES):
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


def test_a_profile_with_one_window_left_needs_two_and_is_saved(run: str) -> None:
    folder = _copy(run, "one-left")

    # Mode 0 picked again in 5.5: its inversion and soil column set aside, the profile saved again.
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


def test_a_paco_run_says_so_with_its_history(run: str) -> None:
    # A copy of the run PACo checked, its record its session's history (after every change PAC's
    # pages made of the run copied), each event with who decided it.
    folder = f"{run}-history"
    record = checked_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    at = datetime.now(UTC)
    question = "shots/assistant/session/question_1.json"
    history = (
        Event(at=at, kind="cleaning", said="The cleaning leaves nothing out.", by="paco"),
        Event(
            at=at + timedelta(minutes=1),
            kind="step",
            said="Window length: 24 receivers",
            by="user",
            question=question,
        ),
        Event(
            at=at + timedelta(minutes=2), kind="profile", said="The profile computed.", by="paco"
        ),
    )
    write_assistant_record(record.replace(history=history), PROCESSING_DIR / folder)

    card = client.get(f"/runs/{folder}").json()

    # Made with PACo: each event where it happened, who decided it and what it did, as its record
    # says them; a step at its title, its row kept, its question file to open again.
    assert card["made_by"] == "paco" and "reasons" not in card
    assert [
        (datetime.fromisoformat(one["at"]), one["where"], one["who"], one["said"], one["question"])
        for one in card["history"]
    ] == [
        (at, "Records", "paco", "The cleaning leaves nothing out.", None),
        (at + timedelta(minutes=1), "Window length", "user", "24 receivers", question),
        (at + timedelta(minutes=2), "Profile", "paco", "The profile computed.", None),
    ]


def test_a_paco_record_that_does_not_read_leaves_the_run_shown_without_it(run: str) -> None:
    folder = _copy(run, "unread-record")
    # A record holding a field this PACo does not know, as an earlier PACo's could.
    (PROCESSING_DIR / folder / ASSISTANT_FILE).write_text(
        json.dumps({"curves_saved_ns": {}}), encoding="utf-8"
    )

    answers = [
        client.get(f"/runs/{folder}"),
        client.get(f"/visualization/{folder}/dispersion/overview"),
        client.get(f"/visualization/{folder}/dispersion/8.5/card"),
        client.get(f"/visualization/{folder}/inversion/overview"),
        client.get(f"/visualization/{folder}/inversion/8.5/card"),
    ]

    assert [answer.status_code for answer in answers] == [200] * 5


def test_a_hand_pick_after_paco_joins_the_history(run: str) -> None:
    # A copy of the run PACo checked, PACo's last word now; the curve at 8.5 m then picked by hand
    # on PAC's page, its mode 0 deleted at 5.5 m and the model there inverted again.
    folder = f"{run}-picked-after"
    record = checked_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    at = datetime.now(UTC)
    inverted = Event(at=at, kind="inversion", said="Inverted 2 windows.", by="paco")
    write_assistant_record(record.replace(history=(inverted,)), PROCESSING_DIR / folder)
    changes = {
        "xmid_8.50": Change(at=at + timedelta(minutes=3), stage="picking", how="lasso", mode=0),
        "xmid_5.50": Change(at=at + timedelta(minutes=1), stage="picking", how="delete", mode=0),
    }
    for unit, change in changes.items():
        record_change(PROCESSING_DIR / folder / unit, change)
    later = Change(at=at + timedelta(minutes=2), stage="inversion", how="inversion")
    record_change(PROCESSING_DIR / folder / "xmid_5.50", later)

    card = client.get(f"/runs/{folder}").json()

    # PACo's event, then the user's changes since, in time; those PAC's pages made before it
    # (the run copied's) not.
    assert [(one["where"], one["who"], one["said"]) for one in card["history"]] == [
        ("Inversion", "paco", "Inverted 2 windows."),
        ("xmid 5.5 m", "user", "rayleigh_0 deleted"),
        ("xmid 5.5 m", "user", "inverted"),
        ("xmid 8.5 m", "user", "rayleigh_0 picked by hand"),
    ]


def test_a_hand_pick_in_the_session_joins_its_history_in_time(run: str) -> None:
    # A copy of the run PACo checked: its profile computed, a curve then picked by hand in the
    # picks' popup, then PACo's inversion.
    folder = f"{run}-picked-in-session"
    record = checked_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    at = datetime.now(UTC)
    computed = Event(at=at, kind="profile", said="The profile computed.", by="paco")
    inverted = Event(
        at=at + timedelta(minutes=2), kind="inversion", said="Inverted 2 windows.", by="paco"
    )
    write_assistant_record(record.replace(history=(computed, inverted)), PROCESSING_DIR / folder)
    record_change(
        PROCESSING_DIR / folder / "xmid_8.50",
        Change(at=at + timedelta(minutes=1), stage="picking", how="lasso", mode=0),
    )

    card = client.get(f"/runs/{folder}").json()

    # The pick where it was made, between PACo's words; the run copied's own changes not.
    assert [(one["where"], one["who"], one["said"]) for one in card["history"]] == [
        ("Profile", "paco", "The profile computed."),
        ("xmid 8.5 m", "user", "rayleigh_0 picked by hand"),
        ("Inversion", "paco", "Inverted 2 windows."),
    ]


def test_a_pac_runs_history_is_its_profile_then_your_changes(run: str) -> None:
    card = client.get(f"/runs/{run}").json()

    # Made on PAC's pages, by the user: its profile computed, then each change made of it, in time,
    # the same change made to several windows in a row one line, where they are.
    assert card["made_by"] == "user" and "reasons" not in card
    assert [(one["where"], one["who"], one["said"]) for one in card["history"]] == [
        ("Profile", "user", "The profile computed: 3 windows."),
        ("xmid 2.5\u20135.5 m (2 windows)", "user", "rayleigh_0 picked by hand"),
        ("xmid 2.5\u20135.5 m (2 windows)", "user", "inverted"),
        ("xmid 2.5\u20135.5 m (2 windows)", "user", "soil column inverted"),
    ]
    times = [datetime.fromisoformat(one["at"]) for one in card["history"]]
    assert times == sorted(times)


def test_a_runs_maker_is_what_its_versions_name(run: str) -> None:
    # Copies of the run: one as PACo wrote its runs before 2026-12-10 (its versions name it
    # "paco"), one made by code (its versions sigpipe's alone).
    for suffix, versions, made_by in (
        ("paco-before", {"paco": "0.1.0"}, "paco"),
        ("code", {}, None),
    ):
        folder = _copy(run, suffix)
        target = PROCESSING_DIR / folder
        manifest = json.loads((target / "run.json").read_text(encoding="utf-8"))
        manifest["versions"] = {"sigpipe": manifest["versions"]["sigpipe"], **versions}
        (target / "run.json").write_text(json.dumps(manifest), encoding="utf-8")

        card = client.get(f"/runs/{folder}").json()

        # PACo's, however its name was written; or no one known: no maker, its profile computed by
        # no one said.
        assert card["made_by"] == made_by, suffix
        assert (card["history"][0]["where"], card["history"][0]["who"]) == ("Profile", made_by)


def test_a_change_repeated_on_its_windows_is_one_line_with_its_count(run: str) -> None:
    # A copy of the run; on PAC's pages, the model at 5.5 m inverted three times, the curve at
    # 2.5 m deleted and picked again twice, then the windows at 2.5 m and 8.5 m inverted.
    folder = _copy(run, "repeated")
    at = datetime.now(UTC)
    changes: list[tuple[str, Stage, Method, int | None]] = [
        ("xmid_5.50", "inversion", "inversion", None),
        ("xmid_5.50", "inversion", "inversion", None),
        ("xmid_5.50", "inversion", "inversion", None),
        ("xmid_2.50", "picking", "delete", 0),
        ("xmid_2.50", "picking", "lasso", 0),
        ("xmid_2.50", "picking", "delete", 0),
        ("xmid_2.50", "picking", "lasso", 0),
        ("xmid_2.50", "inversion", "inversion", None),
        ("xmid_8.50", "inversion", "inversion", None),
    ]
    for minutes, (unit, stage, how, mode) in enumerate(changes, start=1):
        change = Change(at=at + timedelta(minutes=minutes), stage=stage, how=how, mode=mode)
        record_change(PROCESSING_DIR / folder / unit, change)

    history = client.get(f"/runs/{folder}").json()["history"]

    # A change repeated one line, its count said; a curve deleted then picked one line, picked
    # again; windows apart from each other said so, among the windows between them.
    assert [(one["where"], one["who"], one["said"]) for one in history[-3:]] == [
        ("xmid 5.5 m", "user", "inverted (3 times)"),
        ("xmid 2.5 m", "user", "rayleigh_0 picked again by hand (2 times)"),
        ("xmid 2.5\u20138.5 m (2 of 3 windows)", "user", "inverted"),
    ]
    assert datetime.fromisoformat(history[-3]["at"]) == at + timedelta(minutes=1)


def test_a_curve_deleted_is_picked_again_where_nothing_came_between(run: str) -> None:
    # A copy of the run PACo computed; on PAC's pages the curve at 2.5 m deleted, PACo inverting
    # the profile meanwhile, then the curve picked again by hand.
    folder = f"{run}-deleted-then-picked"
    record = checked_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    at = datetime.now(UTC)
    computed = Event(at=at, kind="profile", said="The profile computed.", by="paco")
    inverted = Event(at=at + timedelta(minutes=2), kind="inversion", said="Inverted.", by="paco")
    write_assistant_record(record.replace(history=(computed, inverted)), PROCESSING_DIR / folder)
    changes: list[tuple[int, Method]] = [(1, "delete"), (3, "lasso")]
    for minutes, how in changes:
        change = Change(at=at + timedelta(minutes=minutes), stage="picking", how=how, mode=0)
        record_change(PROCESSING_DIR / folder / "xmid_2.50", change)

    card = client.get(f"/runs/{folder}").json()

    # Each change at its time, the inversion between: never read as if it inverted the new curve.
    assert [(one["where"], one["said"]) for one in card["history"]] == [
        ("Profile", "The profile computed."),
        ("xmid 2.5 m", "rayleigh_0 deleted"),
        ("Inversion", "Inverted."),
        ("xmid 2.5 m", "rayleigh_0 picked by hand"),
    ]


def test_a_change_made_again_to_a_window_is_a_line_of_its_own(run: str) -> None:
    # A copy of the run PACo inverted; the models at 2.5 m and 5.5 m then inverted again on PAC's
    # page, then the one at 5.5 m once more.
    folder = f"{run}-inverted-again"
    record = checked_run(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    at = datetime.now(UTC)
    inverted = Event(at=at, kind="inversion", said="Inverted 2 windows.", by="paco")
    write_assistant_record(record.replace(history=(inverted,)), PROCESSING_DIR / folder)
    for minutes, unit in ((1, "xmid_2.50"), (2, "xmid_5.50"), (3, "xmid_5.50")):
        change = Change(at=at + timedelta(minutes=minutes), stage="inversion", how="inversion")
        record_change(PROCESSING_DIR / folder / unit, change)

    card = client.get(f"/runs/{folder}").json()

    # Each window once a line: the two inverted in a row one line, the one inverted again another.
    assert [(one["where"], one["who"], one["said"]) for one in card["history"]] == [
        ("Inversion", "paco", "Inverted 2 windows."),
        ("xmid 2.5\u20135.5 m (2 windows)", "user", "inverted"),
        ("xmid 5.5 m", "user", "inverted"),
    ]


def test_a_drawing_begun_over_a_runs_section_lies_over_it_placed_as_its_profile(
    run: str, modeling_folder: Path
) -> None:
    records = client.get("/profiles/shots").json()["records"]
    for smoothing in (False, True):
        name = f"over-{'smoothed' if smoothing else 'raw'}"
        section = {"folder": run, "lateral_smoothing": smoothing, "density_kg_per_m3": 1_900}
        answer = client.post("/modeling/drawings", json={"name": name, "section": section})
        assert answer.status_code == 201, answer.text
        made = answer.json()
        assert made["drawing"]["background"] == {"kind": "grid", "path": SECTION_GRID_FILE}
        assert made["drawing"]["surface"] is None  # the profile is level
        grid = VelocityGrid.load(modeling_folder / name / SECTION_GRID_FILE)
        # Visualization's section, Vs for Vs, its highest ground the drawing's top; Vp 1.77 times
        # Vs (the inversion's ratio); 1 900 kg/m³ wherever a Vs is.
        shown = client.get(
            f"/inversion/{run}/velocity_section", params={"lateral_smoothing": smoothing}
        ).json()["grid"]
        np.testing.assert_allclose(grid.positions_m, shown["positions_m"])
        np.testing.assert_allclose(
            grid.elevations_m, np.array(shown["elevations_m"]) - max(shown["ground_elevations_m"])
        )
        np.testing.assert_allclose(
            grid.shear_velocities_m_per_s,
            np.array(shown["shear_velocities_m_per_s"], dtype=float),
            rtol=1e-6,
        )
        held = np.isfinite(grid.shear_velocities_m_per_s)
        assert grid.compressional_velocities_m_per_s is not None
        assert grid.densities_kg_per_m3 is not None
        np.testing.assert_allclose(
            grid.compressional_velocities_m_per_s[held],
            1.77 * grid.shear_velocities_m_per_s[held],
            rtol=1e-5,
        )
        assert (grid.densities_kg_per_m3[held] == np.float32(1_900)).all()
        # Placed as the shots profile: its 12 receivers, its shots at -2 and 13 m, its records'
        # length and sampling.
        profile = made["profile"]
        assert profile["receivers"]["positions_m"] == [float(x) for x in range(12)]
        assert profile["shots"]["positions_m"] == [-2.0, 13.0]
        assert profile["record"]["duration_s"] == max(record["duration_s"] for record in records)
        assert profile["record"]["sampling_frequency_hz"] == records[0]["sampling_frequency_hz"]
        # Opened as any drawing.
        assert client.get(f"/modeling/drawings/{name}").status_code == 200


def test_the_runs_saved_section_holds_no_vp_until_a_drawing_asks_it(
    run: str, modeling_folder: Path
) -> None:
    # The section the inversion saved, Visualization's: nothing made for a modeling. A drawing
    # asks its Vp when it is begun, the run's file untouched.
    file = PROCESSING_DIR / run / InversionSection.FILE
    before = file.read_bytes()
    saved = load_product(PROCESSING_DIR / run, InversionSection)
    assert saved is not None and saved.plain is not None and saved.smoothed is not None
    assert saved.plain.grid.compressional_velocities_m_per_s is None
    assert saved.smoothed.grid.compressional_velocities_m_per_s is None

    section = {"folder": run, "lateral_smoothing": True, "density_kg_per_m3": 2_000}
    answer = client.post("/modeling/drawings", json={"name": "asked-vp", "section": section})

    assert answer.status_code == 201, answer.text
    grid = VelocityGrid.load(modeling_folder / "asked-vp" / SECTION_GRID_FILE)
    assert grid.compressional_velocities_m_per_s is not None
    assert file.read_bytes() == before


def test_a_drawing_from_a_section_refused_leaves_nothing(
    run: str, modeling_folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    section = {"folder": run, "lateral_smoothing": False, "density_kg_per_m3": 1_900}
    # A name taken, a drawing's or a field profile's: 409, the drawing there untouched.
    assert client.post("/modeling/drawings", json={"name": "taken"}).status_code == 201
    kept = (modeling_folder / "taken" / DRAWING_FILE).read_bytes()
    for name in ("taken", "shots"):
        answer = client.post("/modeling/drawings", json={"name": name, "section": section})
        assert answer.status_code == 409, answer.text
    assert (modeling_folder / "taken" / DRAWING_FILE).read_bytes() == kept
    assert not (modeling_folder / "taken" / SECTION_GRID_FILE).exists()
    # A density not positive, a file and a section at once: 422.
    for density_kg_per_m3 in (0, -5):
        bad = section | {"density_kg_per_m3": density_kg_per_m3}
        answer = client.post("/modeling/drawings", json={"name": "bad", "section": bad})
        assert answer.status_code == 422, answer.text
    both = {"name": "bad", "start": "layers.yaml", "section": section}
    assert client.post("/modeling/drawings", json=both).status_code == 422
    # No such run: 404. A run with one window inverted has no section: 422.
    missing = section | {"folder": "shots/none"}
    answer = client.post("/modeling/drawings", json={"name": "bad", "section": missing})
    assert answer.status_code == 404, answer.text
    single = _copy(run, "one-inverted")
    (PROCESSING_DIR / single / "xmid_5.50" / RESULT_FILE).unlink()
    one = section | {"folder": single}
    answer = client.post("/modeling/drawings", json={"name": "bad", "section": one})
    assert answer.status_code == 422 and "Needs 2 inverted windows." in answer.text

    # Refused once its grid is written (its mesh, here): its folder erased.
    def refused(*_: object) -> None:
        raise ValueError("The mesh is refused.")

    with monkeypatch.context() as patched:
        patched.setattr(modeling_routes, "save", refused)
        answer = client.post("/modeling/drawings", json={"name": "bad", "section": section})
    assert answer.status_code == 422 and "The mesh is refused." in answer.text
    # A job inverting the run: 409 until it ends.
    began, release = threading.Event(), threading.Event()

    def inverting(*_: object) -> list[WindowError]:
        began.set()
        assert release.wait(10)
        return []

    held_run = _copy(run, "held-by-a-job")
    inversion = {"folder": held_run, "positions_m": [2.5], "workers": 1, "modes": [0]}
    inversion |= {"prior": PRIOR, "sampling": SAMPLING}
    monkeypatch.setattr(jobs, "run_inversion", inverting)
    job = client.post("/jobs/inversion", json=inversion).json()
    assert began.wait(10)
    try:
        held = section | {"folder": held_run}
        answer = client.post("/modeling/drawings", json={"name": "bad", "section": held})
    finally:
        release.set()
    _wait(job)
    assert answer.status_code == 409 and "inversion job" in answer.text

    assert not (modeling_folder / "bad").exists()
    for folder in (single, held_run):
        shutil.rmtree(PROCESSING_DIR / folder)
