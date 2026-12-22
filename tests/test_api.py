"""The API on two synthetic profiles (tests/synthetic.py), page by page: a profile's settings,
a run, its dispersion images and picks, an inversion and its section, a run erased. sigpipe's MASW
layer computes; these tests check what PAC asks of it and what the pages read back."""

import inspect
import json
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any
from urllib.parse import quote

import h5py
import numpy as np
import obspy
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from httpx2 import Response
from paco.jobs import JOBS, Job
from pydantic import ValidationError
from sigpipe.algorithms.dispersion.picking.corridor import pick_corridor
from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.algorithms.inversion.dispersion.petro.catalog import MODEL_FILES
from sigpipe.applications.profile.folder import IMAGE_FILE, REPLACED_FOLDER, computing, load_image
from sigpipe.applications.profile.inversion import RESULT_FILE
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest, WindowOutcome
from sigpipe.applications.profile.picking import CURVES_FILE, load_curves
from sigpipe.applications.profile.processing import ProcessingMode, ProfileProcessing, read_record
from sigpipe.figures.style import soil_colors
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.picking import Picking
from sigpipe.objects.dispersion.sections import ComparisonGrids, PseudoSection
from sigpipe.objects.grounds.petro_model import PetroGrid
from sigpipe.objects.grounds.sections import ProfileSection, RockPhysicsGrid
from sigpipe.objects.inversion.inversion import (
    SAVE_EVERY,
    FixedLayers,
    FreeLayers,
    LayerPrior,
    Sampling,
    fewest_iteration_count,
)
from sigpipe.objects.inversion.silex import SilexCard
from sigpipe.pipelines.steps.dispersion import (
    DispersionPhaseShift,
    StackImagesLinear,
    StackImagesRoot,
)
from sigpipe.pipelines.steps.records import (
    IIR_MAX_FREQUENCY_NYQUIST_FRACTION,
    FilterIIR,
    Mute,
    SelectionFK,
    Shift,
    StackPhaseWeighted,
    StackRoot,
    WhitenOnebit,
    WhitenOnebitApodized,
)

from pac.api import jobs
from pac.api.checks import check_processing_request
from pac.api.main import app
from pac.bookkeeping import locks
from pac.bookkeeping.history import read_changes
from pac.bookkeeping.locks import run_lock
from pac.io import silex_models
from pac.io.paths import PROCESSING_DIR, RECORDS_DIR
from pac.io.profiles import load_profile
from pac.models import request as request_models
from pac.models.inversion import InversionRunConfig
from pac.models.jobs import WindowError
from pac.models.modeling import ModelingRequest
from pac.models.petro_inversion import PetroInversionRunConfig
from pac.models.processing import ProcessingRequest
from pac.presets import preset
from pac.runners.computing import window_error
from pac.views import GATHER_SAMPLES, gather_view

from .synthetic import (
    BUNDLED_MODEL,
    RECEIVER_COUNT,
    SAMPLING_FREQUENCY_HZ,
    SOURCE_POSITIONS_M,
    ZIP,
    processing,
    silex_model_zip,
)

client = TestClient(app)
# A reach Auto-pick is asked: wavelengths up to one window length, under those mode 0 reaches in
# the test run's windows.
REACH_IN_WINDOW_LENGTHS = 1.0
# A layer 1 to 5 m thick over the half-space, each Vs 100 to 400 m/s, as the form sends it.
TWO_LAYERS = {
    "kind": "fixed",
    "layers": [
        {"max_shear_velocity_m_per_s": 400, "max_thickness_m": 5},
        {"max_shear_velocity_m_per_s": 400, "min_thickness_m": None, "max_thickness_m": None},
    ],
}


def _wait(job: dict[str, Any]) -> dict[str, Any]:
    for _ in range(600):
        job = client.get(f"/jobs/{job['id']}").json()
        if job["state"] not in ("queued", "running"):
            return job
        time.sleep(0.5)
    raise AssertionError("the job did not end")


def _inverted(folder: str, stage: str) -> list[bool]:
    """Whether each window of run `folder` holds `stage`'s result (inversion, petro), as
    Visualization's overview of the stage says, by position."""
    cells = client.get(f"/visualization/{folder}/{stage}/overview").json()["cells"]
    return [cell["status"] != "none" for cell in cells]


def test_the_profiles_are_the_records_folders_field_profiles() -> None:
    assert client.get("/profiles").json() == [
        {"name": "noise", "record_kind": "field"},
        {"name": "shots", "record_kind": "field"},
    ]


def test_a_profile_is_sigpipes_profile_of_its_records_and_receivers() -> None:
    shots = Profile.model_validate(client.get("/profiles/shots").json())

    assert shots == load_profile("shots")[1] and shots.kind == "active"
    assert [record.name for record in shots.records] == sorted(SOURCE_POSITIONS_M)
    assert {record.sampling_frequency_hz for record in shots.records} == {SAMPLING_FREQUENCY_HZ}
    assert [record.source.x_m for record in shots.records if record.source is not None] == [
        SOURCE_POSITIONS_M[name] for name in sorted(SOURCE_POSITIONS_M)
    ]
    # The files' triggers: none said in these (MiniSEED; a SEG-2 file says its DELAY).
    assert [record.trigger_time_s for record in shots.records] == [None] * len(SOURCE_POSITIONS_M)
    assert len(shots.receivers) == RECEIVER_COUNT
    noise = Profile.model_validate(client.get("/profiles/noise").json())
    assert noise.kind == "passive" and [record.source for record in noise.records] == [None]
    assert client.get("/profiles/nope").status_code == 404


def test_a_records_spectrum_is_previewed_for_its_filter() -> None:
    shots = load_profile("shots")[1]

    spectrum = client.get(f"/profiles/shots/records/{shots.records[0].name}/spectra").json()

    # Each trace's, the whole of it (0 to Nyquist), each scaled to its own largest.
    frequencies_hz, amplitudes = spectrum["frequencies_hz"], spectrum["amplitudes"]
    assert frequencies_hz == sorted(frequencies_hz) and frequencies_hz[0] == 0.0
    assert frequencies_hz[-1] == SAMPLING_FREQUENCY_HZ / 2
    assert len(amplitudes) == RECEIVER_COUNT
    assert {len(row) for row in amplitudes} == {len(frequencies_hz)}
    assert all(max(row) == 1.0 and min(row) >= 0.0 for row in amplitudes)
    # At its receivers along the profile, sigpipe's TraceSpectra, no band drawn over it.
    assert spectrum["positions_m"] == [receiver.x_m for receiver in shots.receivers]
    assert spectrum["min_frequency_hz"] is None and spectrum["max_frequency_hz"] is None
    assert client.get("/profiles/shots/records/nope.dat/spectra").status_code == 404


@pytest.mark.parametrize("norm", ["trace", "global"])
@pytest.mark.parametrize(
    ("profile_name", "file", "source_position_m"),
    [("shots", "1.mseed", -2.0), ("noise", "1.mseed", None)],
)
def test_a_records_gather_is_sigpipes_view_of_it(
    profile_name: str, file: str, source_position_m: float | None, norm: str
) -> None:
    folder, profile = load_profile(profile_name)
    stream = read_record(folder, profile, profile.record(file))
    view = gather_view(stream, GATHER_SAMPLES, per_trace=norm == "trace")

    gather = client.get(
        f"/profiles/{profile_name}/records/{file}/gather", params={"norm": norm}
    ).json()

    # Each trace at its receiver, the shot where a shot was (a passive record has none); the
    # noise's 4 000 samples resampled to 1 000, its time step 4 times as long.
    assert gather["name"] == file and gather["excluded"] == []
    assert gather["positions_m"] == [receiver.x_m for receiver in profile.receivers]
    assert gather["source_position_m"] == source_position_m
    assert gather["time_step_s"] == 1 / view.sampling_frequency_hz
    assert np.array(gather["traces"]).shape == view.amplitudes.shape
    assert view.amplitudes.shape[1] <= GATHER_SAMPLES
    # Its values as sigpipe gives them, to the hundredth.
    assert np.allclose(gather["traces"], view.amplitudes, atol=0.006)
    peaks = np.abs(gather["traces"]).max(axis=1)
    assert np.all(peaks == 1.0) if norm == "trace" else peaks.max() == 1.0
    assert client.get(f"/profiles/{profile_name}/records/nope.dat/gather").status_code == 404


def test_a_record_that_does_not_read_is_answered_as_a_missing_one() -> None:
    # A copy of the shots whose first record's header reads (as many traces as receivers) but
    # whose traces make no record: its last one shorter than the others.
    folder = RECORDS_DIR / "uneven"
    shutil.copytree(RECORDS_DIR / "shots", folder)
    try:
        traces = obspy.read(folder / "1.mseed")
        traces[-1].data = traces[-1].data[:-100]
        traces.write(folder / "1.mseed", format="MSEED")

        answers = [
            client.get(f"/profiles/uneven/records/1.mseed/{route}")
            for route in ("gather", "spectra")
        ]

        assert [answer.status_code for answer in answers] == [404, 404]
        assert (
            answers[0]
            .json()["detail"]
            .startswith("Profile 'uneven': record 1.mseed cannot be loaded (")
        )
    finally:
        shutil.rmtree(folder)


def test_no_route_but_the_chats_runs_on_the_event_loop() -> None:
    # FastAPI runs a plain def route in its threadpool and an async one on the event loop, where
    # a file read or written holds every other request back: only the chat's await their model.
    routes = [
        *app.routes,
        *(
            route
            for name, module in list(sys.modules.items())
            if name.startswith("pac.api.routers.") and name != "pac.api.routers.agent"
            for route in module.router.routes
        ),
    ]
    on_the_loop = [
        route.path
        for route in routes
        if isinstance(route, APIRoute) and inspect.iscoroutinefunction(route.endpoint)
    ]

    assert on_the_loop == []


def test_answers_come_compressed_to_a_browser_that_takes_them_so() -> None:
    # A modeled profile's model holds each cell's values (megabytes of JSON): sent compressed, as
    # every answer of more than a few hundred bytes; a figure (a PNG, compressed already) as it is.
    answer = client.get("/openapi.json", headers={"Accept-Encoding": "gzip"})

    assert answer.status_code == 200
    assert answer.headers["content-encoding"] == "gzip"
    assert answer.json()["paths"]
    assert (
        "content-encoding"
        not in client.get("/openapi.json", headers={"Accept-Encoding": "identity"}).headers
    )


# A profile in a request is one of the profiles': a name reaching out of their folders, as
# "../records" (the records folder itself), is refused as an unknown profile is; in a route's
# path, its separators route it nowhere.
@pytest.mark.parametrize("name", ["../records", "shots/..", "/tmp"])
def test_a_profile_named_outside_the_profiles_folders_is_refused(name: str) -> None:
    request = {"profile": name, "processing": processing("active", receiver_count=6)}
    jobs = _job_ids()

    started = client.post("/jobs/processing", json=request)
    windows = client.post(
        f"/profiles/{quote(name, safe='')}/windows", json={"receiver_count": 6, "receiver_step": 3}
    )

    assert started.status_code == 422 and "No profile named" in started.json()["detail"]
    assert windows.status_code == 404
    assert _job_ids() == jobs  # no job was started


def test_a_record_named_outside_the_profiles_folders_is_not_served() -> None:
    # "../records" as the browser sends it: the profile ".." and a file named records, which
    # exists (the records folder itself).
    for route in ("gather", "spectra"):
        refused = client.get(f"/profiles/%2e%2e/records/records/{route}")
        assert refused.status_code == 404 and "No profile named" in refused.json()["detail"]


def test_get_preset_answers_the_saved_pipeline() -> None:
    answer = client.get("/presets/passive-active").json()

    assert ProfileProcessing.model_validate(answer["processing"]) == preset(
        ProcessingMode.PASSIVE_ACTIVE
    )
    # Each step a form switches to, with its defaults: a value the data give left to None; a
    # field without a default absent, the preset's own.
    steps = answer["steps"]
    assert steps["StackRoot"] == {"step": "StackRoot", "root_order": 2}
    assert steps["FilterIIR"]["max_frequency_hz"] is None
    assert steps["Mute"]["pulse_duration_s"] is None and steps["Shift"]["trigger_time_s"] is None
    assert "threshold" not in steps["SelectionFK"]
    # The high cut FilterIIR keeps when none is given, as sigpipe sets it: the page's High cut.
    assert answer["iir_max_frequency_nyquist_fraction"] == IIR_MAX_FREQUENCY_NYQUIST_FRACTION


def test_a_muting_that_keeps_everything_is_said_as_sigpipe_refuses_it() -> None:
    # The muting row's steps, as the page sends them, on profile shots (its files say no trigger).
    def keeps(*steps: dict[str, Any]) -> object:
        answer = client.post("/profiles/shots/muting", json={"steps": list(steps)})
        assert answer.status_code == 200, answer.text
        return answer.json()

    assert keeps({"step": "Shift"}, {"step": "Mute"}) is True
    assert keeps({"step": "Shift"}, {"step": "Mute", "max_velocity_m_per_s": 1_500}) is False
    assert keeps({"step": "Shift", "trigger_time_s": 0.01}, {"step": "Mute"}) is False
    assert client.post("/profiles/nowhere/muting", json={"steps": []}).status_code == 404


def test_the_windows_are_previewed_and_the_settings_checked() -> None:
    windows = client.post(
        "/profiles/shots/windows", json={"receiver_count": 6, "receiver_step": 3}
    ).json()
    assert [window["xmid_m"] for window in windows] == [2.5, 5.5, 8.5]
    assert all(window["shot_count"] == 2 for window in windows)
    assert all(len(window["source_positions_m"]) == 2 for window in windows)

    request = {"profile": "shots", "processing": processing("active", receiver_count=6)}
    check_processing_request(ProcessingRequest.model_validate(request))  # no problem
    jobs = _job_ids()
    # A mode the profile cannot run, refused with sigpipe's check.
    noise = {"profile": "noise", "processing": processing("active")}
    refused = client.post("/jobs/processing", json=noise)
    assert refused.status_code == 422 and "does not fit passive profile" in refused.json()["detail"]
    # A window too long for the profile, said with its length.
    too_long = {"profile": "shots", "processing": processing("active", receiver_count=40)}
    refused = client.post("/jobs/processing", json=too_long)
    assert refused.status_code == 422 and "40" in refused.json()["detail"]
    assert _job_ids() == jobs  # no job was started


def test_a_run_with_an_unknown_step_is_refused_with_its_name() -> None:
    sent = processing("active")
    sent["records"]["steps"][1]["step"] = "DetrendLiner"
    refused = client.post("/jobs/processing", json={"profile": "shots", "processing": sent})
    assert refused.status_code == 422 and "DetrendLiner" in json.dumps(refused.json())
    # A setting's misspelled name, refused at its place.
    sent = processing("active", receiver_count=6)
    sent["windowing"]["lenght"] = 6
    refused = client.post("/jobs/processing", json={"profile": "shots", "processing": sent})
    (error,) = refused.json()["detail"]
    assert error["loc"][-2:] == ["windowing", "lenght"]


def test_every_setting_a_form_sends_is_checked_by_its_name_in_full() -> None:
    trigger = Shift(trigger_time_s=0.002)
    muting = Mute(
        min_time_s=0.01,
        max_time_s=0.9,
        min_velocity_m_per_s=100,
        max_velocity_m_per_s=800,
        pulse_duration_s=0.01,
        taper_sample_count=3,
    )
    filtering = FilterIIR(min_frequency_hz=5, max_frequency_hz=100, order=4)
    dispersion = DispersionPhaseShift(
        wave_type="rayleigh",
        min_frequency_hz=5,
        max_frequency_hz=80,
        min_velocity_m_per_s=50,
        max_velocity_m_per_s=600,
        velocity_count=1_200,
    )
    forms = {
        ("shots", "active"): processing(
            "active",
            trigger,
            muting,
            filtering,
            windows={
                DispersionPhaseShift: dispersion,
                StackImagesLinear: StackImagesRoot(root_order=3),
            },
        ),
        ("shots", "passive-active"): processing(
            "passive-active",
            trigger,
            muting,
            filtering,
            windows={
                StackPhaseWeighted: StackPhaseWeighted(coherence_power=3),
                DispersionPhaseShift: dispersion,
            },
        ),
        ("noise", "passive"): processing(
            "passive",
            filtering,
            windows={
                SelectionFK: SelectionFK(
                    threshold=0.3, min_velocity_m_per_s=50, max_velocity_m_per_s=900
                ),
                WhitenOnebit: WhitenOnebitApodized(
                    min_frequency_hz=5, max_frequency_hz=200, taper_bandwidth_hz=4
                ),
                StackPhaseWeighted: StackRoot(root_order=3),
                DispersionPhaseShift: dispersion,
            },
        ),
    }

    for (profile, mode), sent in forms.items():
        request = ProcessingRequest.model_validate({"profile": profile, "processing": sent})
        check_processing_request(request)  # no problem
        assert request.processing.mode == mode
    # A short name, as an earlier form sent it, is refused at its place.
    short = forms["shots", "active"]
    short["records"]["steps"][3] |= {"tmin": 0.01}
    invalid = client.post("/jobs/processing", json={"profile": "shots", "processing": short})
    assert invalid.status_code == 422
    (error,) = invalid.json()["detail"]
    assert error["loc"][-2:] == ["Mute", "tmin"]


def test_a_request_with_an_unknown_field_is_refused(run: str) -> None:
    lasso_vertices = [(10.0, 120.0), (60.0, 120.0), (60.0, 300.0), (10.0, 300.0)]
    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 0,
    }
    processed = {"profile": "shots", "processing": processing("active", receiver_count=6)}
    settings = {"provider": "server", "model": "a-model", "base_url": "http://localhost:1"}
    # Every request body of the API, valid (the Modeling app's: test_modeling_api's).
    requests: dict[tuple[str, str], dict[str, Any]] = {
        ("POST", "/jobs/processing"): processed | {"workers": 1},
        ("POST", "/profiles/shots/windows"): {"receiver_count": 6, "receiver_step": 3},
        ("POST", "/profiles/shots/muting"): {"steps": [{"step": "Mute"}]},
        ("POST", f"/dispersion/{run}/windows/2.5/picks/lasso"): {
            "lasso_vertices": lasso_vertices,
            "mode": 0,
        },
        ("POST", f"/dispersion/{run}/windows/2.5/picks/box"): box,
        ("POST", "/jobs/inversion"): {
            "folder": run,
            "positions_m": [2.5],
            "modes": [0],
            "prior": TWO_LAYERS,
            "sampling": {"iteration_count": 1_000, "burn_in_count": 100, "chain_count": 2},
            "workers": 1,
        },
        ("POST", "/jobs/petro_inversion"): {
            "folder": run,
            "positions_m": [2.5],
            "model_name": "a-model",
            "workers": 1,
        },
        ("POST", "/jobs/measuring"): {"folder": run},
        ("POST", "/agent/sessions/any/messages"): {"text": "Hello"},
        ("PUT", "/agent/settings"): settings,
        ("POST", "/agent/settings/test"): settings,
    }
    jobs = _job_ids()

    answers = {
        request: client.request(request[0], request[1], json=body | {"unknown": 1})
        for request, body in requests.items()
    }

    # Refused, for that field alone, at its place in the body; no job started.
    assert {request: answer.status_code for request, answer in answers.items()} == dict.fromkeys(
        requests, 422
    )
    for request, answer in answers.items():
        (error,) = answer.json()["detail"]
        assert (error["type"], error["loc"]) == ("extra_forbidden", ["body", "unknown"]), request
    assert _job_ids() == jobs


@pytest.fixture(scope="module")
def run() -> str:
    """shots processed in three windows; its processing folder."""
    request = {
        "profile": "shots",
        "processing": processing("active", receiver_count=6, receiver_step=3),
        "workers": 2,
    }
    started = client.post("/jobs/processing", json=request)
    assert started.status_code == 202
    job = _wait(started.json())
    assert job["state"] == "succeeded" and job["errors"] == []
    assert (job["completed"], job["total"]) == (3, 3)
    assert job["run"].startswith("shots/")
    return job["run"]


def test_a_run_is_listed_first_and_holds_its_windows(run: str) -> None:
    (shots,) = [one for one in client.get("/runs").json() if one["profile"] == "shots"]
    assert shots["runs"][0]["folder"] == run
    assert client.get(f"/dispersion/{run}/windows").json() == [2.5, 5.5, 8.5]
    # As the pages send it: encodeURIComponent turns the run's slash into %2F.
    assert client.get(f"/dispersion/{quote(run, safe='')}/windows").json() == [2.5, 5.5, 8.5]
    # A path out of the processing folder: no run's spelling, refused as a body's is.
    assert client.get("/dispersion/..%2F..%2Fetc/windows").status_code == 422
    # Nor does a pick write outside the processing folder.
    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 0,
    }
    escape = client.post("/dispersion/..%2F..%2Ftmp/windows/2.5/picks/box", json=box)
    assert escape.status_code == 422


def test_a_box_bound_that_bounds_nothing_is_refused_naming_it(run: str) -> None:
    # A box closed at 0 Hz above: refused before the image is read (sigpipe's Box), its bound
    # named.
    box = {"min_frequency_hz": 10, "max_frequency_hz": 0, "mode": 0}

    refused = client.post(f"/dispersion/{run}/windows/2.5/picks/box", json=box)

    assert refused.status_code == 422
    assert [one["loc"] for one in refused.json()["detail"]] == [["body", "max_frequency_hz"]]


def test_the_curves_route_gives_every_window_s_current_curves(run: str) -> None:
    # Every window's curves as saved, in order: after a lasso pick on one, its new curve, every
    # other window's as before.
    before = client.get(f"/dispersion/{run}/curves").json()
    lasso = {
        "lasso_vertices": [(10.0, 120.0), (60.0, 120.0), (60.0, 300.0), (10.0, 300.0)],
        "mode": 3,
    }

    picked = client.post(f"/dispersion/{run}/windows/8.5/picks/lasso", json=lasso).json()
    after = client.get(f"/dispersion/{run}/curves").json()

    assert [window["xmid_m"] for window in after] == [2.5, 5.5, 8.5]
    assert [window["xmid_m"] for window in before] == [2.5, 5.5, 8.5]
    assert after[:2] == before[:2]
    assert after[2]["curves"] == picked["curves"]
    assert 3 in [curve["mode"] for curve in after[2]["curves"]]
    assert 3 not in [curve["mode"] for curve in before[2]["curves"]]
    assert client.delete(f"/dispersion/{run}/windows/8.5/picks/3").status_code == 200
    assert client.get(f"/dispersion/{run}/curves").json() == before


def test_the_picks_replace_their_modes_curve(run: str) -> None:
    picks = client.get(f"/dispersion/{run}/windows/2.5/picks").json()
    # Where the checks' flags start: two spacings, and three window lengths (6 receivers 1 m
    # apart, 5 m long), sigpipe's reach.
    assert picks["curves"] == []
    assert (picks["min_wavelength_m"], picks["max_wavelength_m"]) == (2.0, 15.0)
    assert picks["max_wavelength_in_window_lengths"] == 3.0

    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 0,
    }
    picked = client.post(f"/dispersion/{run}/windows/2.5/picks/box", json=box).json()
    (curve,) = picked["curves"]
    assert (curve["wave_type"], curve["velocity_type"], curve["mode"]) == ("rayleigh", "phase", 0)
    assert 150 < sorted(curve["velocities_m_per_s"])[len(curve["velocities_m_per_s"]) // 2] < 250
    # Picked again with the lasso, mode 0 is replaced; mode 1 comes beside it.
    lasso_vertices = [(10.0, 120.0), (60.0, 120.0), (60.0, 300.0), (10.0, 300.0)]
    lasso = {"lasso_vertices": lasso_vertices, "mode": 0}
    assert (
        len(client.post(f"/dispersion/{run}/windows/2.5/picks/lasso", json=lasso).json()["curves"])
        == 1
    )
    # The shots hold one wave: mode 1 picked on its ridge too, from 30 Hz (a box on its flank alone,
    # where the image has no peak, picks nothing).
    box["mode"], box["min_frequency_hz"] = 1, 30
    both = client.post(f"/dispersion/{run}/windows/2.5/picks/box", json=box).json()
    assert [one["mode"] for one in both["curves"]] == [0, 1]

    assert client.get(f"/dispersion/{run}/modes").json() == [
        {"mode": 0, "window_count": 1},
        {"mode": 1, "window_count": 1},
    ]
    left = client.delete(f"/dispersion/{run}/windows/2.5/picks/1").json()
    assert [one["mode"] for one in left["curves"]] == [0]
    # Deleted again (by another tab, say): said in the page's words, no folder named.
    again = client.delete(f"/dispersion/{run}/windows/2.5/picks/1")
    assert again.status_code == 404
    assert again.json()["detail"] == "No curve of mode 1 at xmid 2.5 m to delete."
    # Picked in PAC, by hand: the picking page says so.
    assert client.get(f"/dispersion/{run}/picked").json()[0] == {
        "xmid_m": 2.5,
        "modes": [0],
        "picked_by": "hand",
    }
    # Picked in one window: its pseudo-section needs two, as the page says.
    section = client.get(f"/dispersion/{run}/pseudo_sections/0")
    assert (section.status_code, section.json()) == (404, {"detail": "Needs 2 picked windows."})


def test_a_lasso_pick_takes_a_mode_number(run: str) -> None:
    folder = f"{run}-lasso"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    lasso_vertices = [(30.0, 120.0), (60.0, 120.0), (60.0, 300.0), (30.0, 300.0)]
    for refused in (
        {"lasso_vertices": lasso_vertices, "label": "R0"},
        {"lasso_vertices": lasso_vertices, "mode": -1},
    ):
        lasso = client.post(f"/dispersion/{folder}/windows/2.5/picks/lasso", json=refused)
        assert lasso.status_code == 422
    assert client.delete(f"/dispersion/{folder}/windows/2.5/picks/M0").status_code == 422
    # A lasso around too little to pick: refused, as the request's mistake; one on a window the
    # run has not: none such.
    tiny = {"lasso_vertices": [(30.0, 120.0), (30.1, 120.0), (30.1, 120.5)], "mode": 1}
    small = client.post(f"/dispersion/{folder}/windows/2.5/picks/lasso", json=tiny)
    assert small.status_code == 422
    assert (
        small.json()["detail"] == "The lasso is too small to pick a curve. Draw it around a ridge."
    )
    nowhere = client.post(f"/dispersion/{folder}/windows/99/picks/lasso", json=tiny)
    assert nowhere.status_code == 404

    picked = client.post(
        f"/dispersion/{folder}/windows/2.5/picks/lasso",
        json={"lasso_vertices": lasso_vertices, "mode": 1},
    ).json()

    # Beside the run's mode 0, picked before the copy.
    mode_0, mode_1 = picked["curves"]
    assert (mode_0["mode"], mode_1["mode"]) == (0, 1)
    assert (mode_1["wave_type"], mode_1["velocity_type"]) == ("rayleigh", "phase")
    # Its history says the lasso by sigpipe's name for it.
    change = read_changes(PROCESSING_DIR / folder / "xmid_2.50")[-1]
    assert change.inputs == {"lasso_vertices": [list(vertex) for vertex in lasso_vertices]}


def test_the_image_answer_is_sigpipes_image(run: str) -> None:
    answer = client.get(f"/dispersion/{run}/windows/2.5/image").json()

    # sigpipe's DispersionImage as the window saved it, by value, its acquisition with it: no
    # field of PAC's beside its own.
    image = DispersionImage.model_validate(answer)
    assert image == load_image(PROCESSING_DIR / run / "xmid_2.50")
    assert image.velocity_type == "phase"
    assert image.energies.shape == (len(image.frequencies_hz), len(image.velocities_m_per_s))


def test_a_windows_picks_answer_with_sigpipes_curves_and_who_picked_each(run: str) -> None:
    folder = f"{run}-fields"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 0,
    }

    picked = client.post(f"/dispersion/{folder}/windows/2.5/picks/box", json=box).json()

    # The window's picks, as a pick answers and as they are read again: sigpipe's curves as
    # saved, by value; who picked each, by its mode; where the checks' flags start.
    assert client.get(f"/dispersion/{folder}/windows/2.5/picks").json() == picked
    assert set(picked) == {
        "curves",
        "picked_by",
        "min_wavelength_m",
        "max_wavelength_m",
        "max_wavelength_in_window_lengths",
    }
    curves = [DispersionCurve.model_validate(one) for one in picked["curves"]]
    assert curves == list(load_curves(PROCESSING_DIR / folder / "xmid_2.50"))
    (curve,) = curves
    assert (curve.wave_type, curve.velocity_type, curve.mode) == ("rayleigh", "phase", 0)
    assert curve.velocity_stds_m_per_s is not None
    assert len(curve.velocities_m_per_s) == len(curve.velocity_stds_m_per_s)
    assert picked["picked_by"] == {"0": "hand"}


def test_a_window_on_a_half_centimetre_is_found_by_its_middle(run: str) -> None:
    # A middle of 8.125 m, its folder's name rounded to xmid_8.12: the window found from the
    # middle the pages send, 8.125 m.
    folder = f"{run}-half"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    (PROCESSING_DIR / folder / "xmid_8.50").rename(PROCESSING_DIR / folder / "xmid_8.12")
    manifest = RunManifest.load(PROCESSING_DIR / folder / MANIFEST_FILE)
    windows = tuple(
        window.replace(folder="xmid_8.12", xmid_m=8.125) if window.folder == "xmid_8.50" else window
        for window in manifest.windows
    )
    manifest.replace(windows=windows).save(PROCESSING_DIR / folder / MANIFEST_FILE)

    assert client.get(f"/dispersion/{folder}/windows/8.125/picks").status_code == 200


def test_a_box_pick_keeps_the_windows_other_modes(run: str) -> None:
    folder = f"{run}-modes"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 0,
    }
    (mode_0,) = client.post(f"/dispersion/{folder}/windows/5.5/picks/box", json=box).json()[
        "curves"
    ]
    box |= {"min_frequency_hz": 30, "mode": 1}
    client.post(f"/dispersion/{folder}/windows/5.5/picks/box", json=box)

    # Mode 1 picked again, in a narrower box: mode 0 as it was.
    box["max_frequency_hz"] = 50
    both = client.post(f"/dispersion/{folder}/windows/5.5/picks/box", json=box).json()["curves"]

    assert [one["mode"] for one in both] == [0, 1]
    assert both[0] == mode_0
    assert max(both[1]["frequencies_hz"]) <= 50


def test_an_image_from_an_earlier_sigpipe_is_named_not_a_server_error(run: str) -> None:
    folder = f"{run}-before"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    # The image as sigpipe saved it before its objects: its map and axes, its geometry apart.
    before = {
        "fv_map": np.zeros((4, 6), dtype=np.float32),
        "fs": np.linspace(5.0, 50.0, 4, dtype=np.float32),
        "vs": np.linspace(100.0, 600.0, 6, dtype=np.float32),
        "type": "phase",
        "source": (1.0, 0.0, 0.0),
        "receivers": [(2.5 + i, 0.0, 0.0) for i in range(4)],
        "acquisition_kind": "linear",
    }
    with h5py.File(PROCESSING_DIR / folder / "xmid_2.50" / IMAGE_FILE, "w") as file:
        for name, data in before.items():
            file.create_dataset(name, data=data)

    answer = client.get(f"/dispersion/{folder}/windows/2.5/image")

    assert answer.status_code == 409
    assert IMAGE_FILE in answer.json()["detail"]
    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 0,
    }
    assert client.post(f"/dispersion/{folder}/windows/2.5/picks/box", json=box).status_code == 409


def test_a_run_another_program_writes_is_refused_saying_so(
    run: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(locks, "WAIT_S", 0.0)
    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 2,
    }
    job = {"folder": run, "positions_m": [2.5], "workers": 1}
    sampling = {"iteration_count": 1_000, "burn_in_count": 100, "chain_count": 2}
    seismic = job | {"modes": [0], "prior": TWO_LAYERS, "sampling": sampling}
    petro = job | {"model_name": BUNDLED_MODEL}
    held, release = threading.Event(), threading.Event()

    # The upgrade script holds a run whole (the one program that does), PAC's pages and jobs
    # shared, beside each other.
    def writer() -> None:
        with run_lock(PROCESSING_DIR / run, "upgrade_runs.py"):
            held.set()
            release.wait(timeout=60)

    thread = threading.Thread(target=writer)
    thread.start()
    assert held.wait(timeout=10)
    try:
        refused = client.post(f"/dispersion/{run}/windows/8.5/picks/box", json=box)
        jobs = [
            _wait(client.post("/jobs/inversion", json=seismic).json()),
            _wait(client.post("/jobs/petro_inversion", json=petro).json()),
            _wait(client.post("/jobs/measuring", json={"folder": run}).json()),
        ]
    finally:
        release.set()
        thread.join(timeout=10)

    # Nothing saved; the page and each job told who writes the run.
    assert refused.status_code == 409
    assert "being written by upgrade_runs.py" in refused.json()["detail"]
    picks = client.get(f"/dispersion/{run}/windows/8.5/picks").json()
    assert 2 not in [one["mode"] for one in picks["curves"]]
    for one in jobs:
        assert one["state"] == "failed", one
        assert "being written by upgrade_runs.py" in one["error"], one


def test_a_windows_mode_0_is_picked_automatically(run: str) -> None:
    # A copy of the run, not to change the others' windows; its window 5.5 given a mode 0 and a mode
    # 1 by hand.
    folder = f"{run}-auto"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    box = {
        "min_frequency_hz": 30,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 1,
    }
    client.post(f"/dispersion/{folder}/windows/5.5/picks/box", json=box)
    box |= {"min_frequency_hz": 10, "mode": 0}
    hand = client.post(f"/dispersion/{folder}/windows/5.5/picks/box", json=box).json()

    auto = client.post(f"/dispersion/{folder}/windows/5.5/picks/auto").json()

    # Its mode 0 replaced by Auto-pick's (the tracker's, sigpipe's pick_modes with its Picking, as
    # PACo's workflow finds it, picked along its corridor as a lasso picks), its mode 1 a person
    # picked kept; the window said picked automatically.
    window = PROCESSING_DIR / folder / "xmid_5.50"
    expected = _auto_mode_0(window, Picking())
    mode_0, mode_1 = auto["curves"]
    assert mode_0["mode"] == 0
    assert mode_0["frequencies_hz"] == pytest.approx(expected.frequencies_hz.tolist(), abs=1e-3)
    assert mode_0["velocities_m_per_s"] == pytest.approx(
        expected.velocities_m_per_s.tolist(), abs=1e-3
    )
    assert mode_0["frequencies_hz"] != hand["curves"][0]["frequencies_hz"]
    assert mode_1 == hand["curves"][1]
    by_position = client.get(f"/dispersion/{folder}/picked").json()
    assert by_position[1] == {"xmid_m": 5.5, "modes": [0, 1], "picked_by": "auto"}
    # Each mode apart: mode 1 deleted by hand leaves the automatic mode 0 as it was; mode 0 changed
    # by hand afterwards is the user's.
    client.delete(f"/dispersion/{folder}/windows/5.5/picks/1")
    assert client.get(f"/dispersion/{folder}/picked").json()[1]["picked_by"] == "auto"
    client.post(f"/dispersion/{folder}/windows/5.5/picks/box", json=box)
    assert client.get(f"/dispersion/{folder}/picked").json()[1]["picked_by"] == "hand"
    assert client.post(f"/dispersion/{folder}/windows/9.5/picks/auto").status_code == 404


def _auto_mode_0(window: Path, picking: Picking) -> DispersionCurve:
    """Window folder `window`'s mode 0 as Auto-pick picks it with `picking`: found by sigpipe's
    tracker, then picked along its corridor (`picking.corridor` on each side) as a lasso picks."""
    image = load_image(window)
    curves = pick_modes(image, picking)
    assert curves is not None
    tracked = next(curve for curve in curves.curves if curve.mode == 0)
    return pick_corridor(image, tracked, picking.corridor)


def test_auto_pick_keeps_wavelengths_up_to_the_reach_asked(run: str) -> None:
    # A copy of the run, not to change the others' windows.
    folder = f"{run}-reach"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    window = PROCESSING_DIR / folder / "xmid_5.50"
    # The page starts from sigpipe's picking: any wavelength.
    assert client.get("/dispersion/defaults").json() == Picking().model_dump(mode="json")
    assert Picking().max_wavelength_in_window_lengths is None

    # As the page asks it: only the reach changed.
    asked = {"max_wavelength_in_window_lengths": REACH_IN_WINDOW_LENGTHS}
    auto = client.post(f"/dispersion/{folder}/windows/5.5/picks/auto", json=asked).json()

    within = Picking(max_wavelength_in_window_lengths=REACH_IN_WINDOW_LENGTHS)
    expected = _auto_mode_0(window, within)
    unlimited = _auto_mode_0(window, Picking())
    (mode_0,) = [one for one in auto["curves"] if one["mode"] == 0]
    assert mode_0["frequencies_hz"] == pytest.approx(expected.frequencies_hz.tolist(), abs=1e-3)
    assert min(mode_0["frequencies_hz"]) > unlimited.frequencies_hz.min()  # longer waves left out
    # The picking it ran with, in the window's history.
    (change,) = [one for one in read_changes(window) if one.how == "auto" and one.mode == 0]
    assert change.inputs == {"picking": within.model_dump(mode="json")}
    # A reach of nothing is refused, as sigpipe refuses it.
    refused = client.post(
        f"/dispersion/{folder}/windows/5.5/picks/auto", json={"max_wavelength_in_window_lengths": 0}
    )
    assert refused.status_code == 422
    assert "max_wavelength_in_window_lengths" in refused.text


def test_the_inversion_form_starts_from_sigpipes_defaults() -> None:
    defaults = client.get("/inversion/defaults").json()

    # sigpipe's: the data choosing the layers; the table's layers ready for the fixed layering, a
    # layer over the half-space up to 2,000 m/s; the chains' effort; a layer the table adds.
    assert FreeLayers.model_validate(defaults["free_layers"]) == FreeLayers()
    assert FixedLayers.model_validate(defaults["fixed_layers"]) == FixedLayers()
    assert defaults["fixed_layers"]["layers"][-1]["max_shear_velocity_m_per_s"] == 2_000.0
    assert Sampling.model_validate(defaults["sampling"]) == Sampling()
    # How many iterations a chain runs between two models it keeps: the form's burn-in leaves one.
    assert defaults["iterations_per_kept_model"] == SAVE_EVERY
    # The fewest a chain may run with sigpipe's own burn-in (none given): the Iterations field's.
    assert defaults["fewest_iteration_count"] == fewest_iteration_count(None)
    assert defaults["layer"] == LayerPrior().model_dump()
    # Vp/Vs filled with sigpipe's; the page warns above the highest its forward model is checked
    # at.
    assert defaults["free_layers"]["compressional_to_shear_ratio"] == 1.77
    assert defaults["highest_checked_compressional_to_shear_ratio"] == 2.25


def test_an_inversion_gives_a_section(run: str) -> None:
    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 0,
    }
    for xmid_m in (2.5, 5.5):
        assert (
            client.post(f"/dispersion/{run}/windows/{xmid_m}/picks/box", json=box).status_code
            == 200
        )
    # The picks' pseudo-section, sigpipe's, of one wave's mode, as it says: along the profile's
    # windows.
    pseudo = PseudoSection.model_validate(client.get(f"/dispersion/{run}/pseudo_sections/0").json())
    assert (pseudo.wave_type, pseudo.mode) == ("rayleigh", 0)
    assert pseudo.positions_m.tolist() == [2.5, 5.5, 8.5]
    config = {
        "folder": run,
        "positions_m": [2.5, 5.5],
        "modes": [0],
        "prior": TWO_LAYERS,
        "sampling": {"iteration_count": 1_000, "burn_in_count": 100, "chain_count": 2},
        "workers": 2,
    }

    job = _wait(client.post("/jobs/inversion", json=config).json())

    assert job["state"] == "succeeded" and job["errors"] == []
    assert _inverted(run, "inversion") == [True, True, False]
    answer = client.get(f"/inversion/{run}/velocity_section").json()
    # sigpipe's ProfileSection: its grid, its windows' columns, what the data inform.
    ProfileSection.model_validate(answer)
    grid = answer["grid"]
    assert grid["positions_m"] == [2.5, 5.5]
    shear_velocities_m_per_s = grid["shear_velocities_m_per_s"]
    assert all(
        100 <= one <= 400 for row in shear_velocities_m_per_s for one in row if one is not None
    )
    # Each window's column: how deep its data inform its model, of the depth modeled, as
    # sigpipe measured it (its report, beside the model).
    assert [one["position_m"] for one in answer["windows"]] == [2.5, 5.5]
    assert all(0 <= one["informed_depth_m"] <= one["max_depth_m"] for one in answer["windows"])
    assert (PROCESSING_DIR / run / "xmid_2.50" / "SeismicInversion_Report_0000.json").exists()
    assert len(answer["informed_elevations_m"]) == len(grid["positions_m"])
    # The kept models' relative uncertainty of Vs, a fraction (the depth informed read from it),
    # and where they put interfaces (the job counted them).
    uncertain = [
        one for row in answer["shear_velocity_uncertainties"] for one in row if one is not None
    ]
    assert uncertain and all(0 <= one < 5 for one in uncertain)
    fractions = [one for row in answer["interface_fractions"] for one in row if one is not None]
    assert fractions and all(0 <= one <= 1 for one in fractions)
    smoothed = client.get(f"/inversion/{run}/velocity_section", params={"lateral_smoothing": True})
    assert smoothed.status_code == 200
    # Smoothed as the section: a level per column of its finer grid.
    smoothed_section = ProfileSection.model_validate(smoothed.json())
    assert len(smoothed_section.informed_elevations_m) == len(smoothed_section.grid.positions_m) > 2
    # The picked curves against the models' where both are: the two windows inverted.
    comparison = ComparisonGrids.model_validate(
        client.get(f"/inversion/{run}/pseudo_section_comparison/0").json()
    )
    assert (comparison.wave_type, comparison.mode) == ("rayleigh", 0)
    assert comparison.positions_m.tolist() == [2.5, 5.5]
    # Along wavelength too, as many rows.
    wavelengths_m = comparison.wavelengths_m.tolist()
    assert len(wavelengths_m) == len(comparison.frequencies_hz) and wavelengths_m == sorted(
        wavelengths_m
    )
    assert comparison.observed_phase_velocities_by_wavelength_m_per_s.shape[1] == len(wavelengths_m)


def test_a_position_without_the_curves_asked_fails_alone(run: str) -> None:
    # A copy of the run, not to change the others' windows: 2.5 and 5.5 picked (above), 8.5 not.
    folder = f"{run}-chains"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    config = {
        "folder": folder,
        "positions_m": [2.5, 5.5, 8.5],
        "modes": [0],
        "prior": {"kind": "free"},
        "sampling": {"iteration_count": 1_000, "burn_in_count": 100, "chain_count": 3},
        "workers": 4,
    }

    job = _wait(client.post("/jobs/inversion", json=config).json())

    # 8.5 refused before any worker started; the six chains of the two others on four workers.
    assert (job["state"], job["completed"], job["total"]) == ("succeeded", 3, 3)
    (error,) = job["errors"]
    assert error["xmid_m"] == 8.5 and error["message"] == "No curve of mode 0 picked."
    assert error["refused"] is True  # sigpipe's refusal, said so by the code that caught it
    assert _inverted(folder, "inversion") == [True, True, False]
    # Said by the job and the windows' files alone: no file of PAC's of its own beside them.
    assert not list((PROCESSING_DIR / folder).glob("seismic_inversion_*.json"))
    assert not list((PROCESSING_DIR / folder).rglob(".partial"))


def test_a_window_error_says_whether_sigpipe_refused_it(tmp_path: Path) -> None:
    # Told by sigpipe, which caught it, never by the error's name (NoSegmentSelected is a
    # ValueError of its own).
    refused = WindowOutcome(
        xmid_m=2.5,
        folder="xmid_2.50",
        status="failed",
        error="NoSegmentSelected: none.",
        refused=True,
    )
    failed = WindowOutcome(xmid_m=5.5, folder="xmid_5.50", status="failed", error="OSError: disk.")

    errors = [window_error(tmp_path, outcome) for outcome in (refused, failed)]

    assert [(one.error_type, one.refused) for one in errors] == [
        ("NoSegmentSelected", True),
        ("OSError", False),
    ]


def test_a_pick_during_an_inversion_is_refused_the_job_inverting_the_curves_it_read(
    run: str,
) -> None:
    # A copy of the run, its two windows picked afresh.
    folder = f"{run}-picked-meanwhile"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    window = PROCESSING_DIR / folder / "xmid_5.50"
    earlier = len(read_changes(window))  # the run's changes before this test's
    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 0,
    }
    for xmid_m in (2.5, 5.5):
        picked = client.post(f"/dispersion/{folder}/windows/{xmid_m}/picks/box", json=box)
        assert picked.status_code == 200
    config = {
        "folder": folder,
        "positions_m": [2.5, 5.5],
        "modes": [0],
        "prior": TWO_LAYERS,
        # Seconds a window, one after the other: the pick asked while the job runs.
        "sampling": {"iteration_count": 40_000, "burn_in_count": 1_000, "chain_count": 2},
        "workers": 1,
    }
    job = _once(
        lambda one: one["state"] == "running", client.post("/jobs/inversion", json=config).json()
    )

    # 5.5's curve picked again, narrower, while the job inverts it: refused, naming the job.
    narrower = box | {"min_frequency_hz": 25, "max_frequency_hz": 40}
    repicked = client.post(f"/dispersion/{folder}/windows/5.5/picks/box", json=narrower)
    picked_while = client.get(f"/jobs/{job['id']}").json()
    job = _wait(job)

    assert repicked.status_code == 409
    assert repicked.json()["detail"] == (
        f"Run {folder} is in use by an inversion job that is running. Stop it or let it end, "
        "then try again."
    )
    assert picked_while["state"] == "running"
    assert job["state"] == "succeeded" and job["errors"] == []
    # Its pick recorded, then its inversion: both windows inverted with the curves picked first.
    assert [change.stage for change in read_changes(window)][earlier:] == ["picking", "inversion"]
    assert _inverted(folder, "inversion") == [True, True, False]


def test_a_window_done_again_by_hand_keeps_nothing_older(run: str) -> None:
    # After the inversion above: 2.5 and 5.5 inverted with mode 0. 2.5 as an older run's window
    # retried: an attempt archived (sigpipe's attempts/<n>_<stage>/), a file of its own.
    run_folder = PROCESSING_DIR / run
    window = run_folder / "xmid_2.50"
    archive = window / "attempts" / "1_inversion"
    archive.mkdir(parents=True)
    (archive / RESULT_FILE).write_text("its first models", encoding="utf-8")
    (window / "SeismicInversion_Model_0000_old.csv").write_text(
        "an older run's model", encoding="utf-8"
    )
    config = {
        "folder": run,
        "positions_m": [2.5],
        "modes": [0],
        "prior": {"kind": "free"},
        "sampling": {"iteration_count": 1_000, "burn_in_count": 100, "chain_count": 2},
        "workers": 1,
    }

    assert _wait(client.post("/jobs/inversion", json=config).json())["state"] == "succeeded"

    # Inverted again by hand: the window's earlier attempts gone, no older file beside the new
    # ones; its card, the new inversion's.
    assert not (window / "attempts").exists()
    assert not (window / "SeismicInversion_Model_0000_old.csv").exists()
    assert (window / RESULT_FILE).exists()
    # Set aside, not deleted, in one folder: the models it replaced and the earlier attempt's.
    (aside,) = [
        one for one in (window / REPLACED_FOLDER).iterdir() if one.name.endswith("_inversion")
    ]
    assert (aside / "SeismicInversion_Model_0000_old.csv").exists()
    assert (aside / "attempts" / "1_inversion" / RESULT_FILE).exists()
    card = client.get(f"/visualization/{run}/inversion/2.5/card").json()
    assert card["inverted"] is True and card["sampling"]["iteration_count"] == 1_000
    section = run_folder / "SeismicInversion_VelocitySection_0000.png"
    assert section.exists()

    # Another mode picked, then deleted: the inversion, of mode 0, kept.
    box = {
        "min_frequency_hz": 30,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 1,
    }
    assert client.post(f"/dispersion/{run}/windows/2.5/picks/box", json=box).status_code == 200
    assert client.delete(f"/dispersion/{run}/windows/2.5/picks/1").status_code == 200
    assert (window / RESULT_FILE).exists()
    # Mode 0 picked again: the inversion made of the old curve set aside.
    box.update({"min_frequency_hz": 10, "mode": 0})
    assert client.post(f"/dispersion/{run}/windows/2.5/picks/box", json=box).status_code == 200
    assert not any(window.glob("SeismicInversion_*"))
    assert (window / CURVES_FILE).exists()
    assert _inverted(run, "inversion") == [False, True, False]


def test_a_petrophysical_inversion_gives_its_sections(run: str) -> None:
    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 0,
    }
    for xmid_m in (2.5, 5.5):
        assert (
            client.post(f"/dispersion/{run}/windows/{xmid_m}/picks/box", json=box).status_code
            == 200
        )
    config = {
        "folder": run,
        "positions_m": [2.5, 5.5],
        "model_name": BUNDLED_MODEL,
        "workers": 2,
    }

    job = _wait(client.post("/jobs/petro_inversion", json=config).json())

    assert job["state"] == "succeeded" and job["errors"] == []
    assert _inverted(run, "petro") == [True, True, False]
    # Its configuration kept, which measuring reads (the model it names); no outcome of PAC's.
    assert [path.name for path in (PROCESSING_DIR / run).glob("petro_inversion_*.json")] == [
        "petro_inversion_config.json"
    ]
    # The soil grid, sigpipe's PetroGrid: a cell outside a column holds no soil, its name "";
    # with its soils' legend, as sigpipe colours it.
    answer = client.get(f"/petro_inversion/{run}/soil_section").json()
    section = PetroGrid.model_validate(answer["grid"])
    assert section.positions_m.tolist() == [2.5, 5.5]
    soils = {str(soil) for soil in section.soil_names.ravel() if soil}
    assert soils and soils <= {"clay", "loam", "silt", "sand"}
    assert list(answer["soil_colors"].items()) == list(soil_colors(soils).items())
    # The Vs of the soil columns and their shear moduli (in pascals), sigpipe's RockPhysicsGrid.
    velocities = RockPhysicsGrid.model_validate(
        client.get(f"/petro_inversion/{run}/shear_velocity_section").json()
    )
    assert velocities.positions_m.tolist() == [2.5, 5.5]
    assert np.isfinite(velocities.values).any()
    moduli = RockPhysicsGrid.model_validate(
        client.get(f"/petro_inversion/{run}/shear_modulus_section").json()
    )
    assert moduli.positions_m.tolist() == [2.5, 5.5]
    assert np.isfinite(moduli.values).any() and np.nanmax(moduli.values) > 1e6
    # Smoothed along the profile, as the Vs section: more columns, between the two windows.
    smoothed = PetroGrid.model_validate(
        client.get(
            f"/petro_inversion/{run}/soil_section", params={"lateral_smoothing": True}
        ).json()["grid"]
    )
    assert smoothed.positions_m[0] == 2.5 and smoothed.positions_m[-1] == 5.5
    assert len(smoothed.positions_m) == len(smoothed.soil_names) > 2
    assert {str(soil) for soil in smoothed.soil_names.ravel() if soil} <= soils
    # N smoothed as the soils, by its classes: none that no window holds.
    numbers = section.coordination_numbers[np.isfinite(section.coordination_numbers)]
    smoothed_numbers = smoothed.coordination_numbers[np.isfinite(smoothed.coordination_numbers)]
    assert set(smoothed_numbers.tolist()) <= set(np.round(numbers).tolist())
    smoothed_velocities = RockPhysicsGrid.model_validate(
        client.get(
            f"/petro_inversion/{run}/shear_velocity_section", params={"lateral_smoothing": True}
        ).json()
    )
    assert len(smoothed_velocities.positions_m) == len(smoothed_velocities.values) > 2
    smoothed_moduli = RockPhysicsGrid.model_validate(
        client.get(
            f"/petro_inversion/{run}/shear_modulus_section", params={"lateral_smoothing": True}
        ).json()
    )
    assert len(smoothed_moduli.positions_m) == len(smoothed_moduli.values) > 2
    # The picked curves against the soil columns' where both are: the two windows inverted.
    comparison = ComparisonGrids.model_validate(
        client.get(f"/petro_inversion/{run}/pseudo_section_comparison").json()
    )
    assert comparison.positions_m.tolist() == [2.5, 5.5]


# A site's own Silex model, imported on the petro page as a zip of its folder.


def _job_ids() -> list[str]:
    """The jobs listed, by id: what a refused request leaves as it was (an earlier test's job may
    end meanwhile)."""
    return [job["id"] for job in client.get("/jobs").json()]


def _models() -> list[tuple[str, str]]:
    """The models the petro page lists, each as (where it comes from, its name)."""
    return [
        (one["source"], one["card"]["name"]) for one in client.get("/petro_inversion/models").json()
    ]


@pytest.mark.parametrize("in_a_folder", [True, False], ids=["folder_zipped", "files_zipped"])
def test_an_imported_model_is_listed_beside_the_bundled_ones(
    imported_models: Path, in_a_folder: bool
) -> None:
    assert _models() == [("bundled", BUNDLED_MODEL)]

    answer = client.post(
        "/petro_inversion/models", content=silex_model_zip("site_a", in_a_folder), headers=ZIP
    )

    assert answer.status_code == 201, answer.text
    assert (answer.json()["source"], answer.json()["card"]["name"]) == ("imported", "site_a")
    assert _models() == [("bundled", BUNDLED_MODEL), ("imported", "site_a")]
    # Copied into PAC's data under its card's name, its files alone; each listed with its card.
    assert sorted(path.name for path in imported_models.iterdir()) == ["site_a"]
    assert {path.name for path in (imported_models / "site_a").iterdir()} == set(MODEL_FILES)
    bundled, imported = (one["card"] for one in client.get("/petro_inversion/models").json())
    assert imported == bundled | {"name": "site_a"} and bundled["min_frequency_hz"] > 0


def test_a_model_named_as_a_bundled_one_is_refused(imported_models: Path) -> None:
    answer = client.post(
        "/petro_inversion/models", content=silex_model_zip(BUNDLED_MODEL), headers=ZIP
    )

    assert answer.status_code == 409 and BUNDLED_MODEL in answer.json()["detail"]
    assert _models() == [("bundled", BUNDLED_MODEL)] and not any(imported_models.glob("*"))


@pytest.mark.usefixtures("imported_models")
def test_a_model_named_as_an_imported_one_is_refused() -> None:
    assert (
        client.post(
            "/petro_inversion/models", content=silex_model_zip("site_a"), headers=ZIP
        ).status_code
        == 201
    )

    answer = client.post("/petro_inversion/models", content=silex_model_zip("site_a"), headers=ZIP)

    assert answer.status_code == 409 and "site_a" in answer.json()["detail"]
    # Replaced by removing it first: the page's bin.
    assert "Remove it first" in answer.json()["detail"]
    assert _models() == [("bundled", BUNDLED_MODEL), ("imported", "site_a")]


@pytest.mark.parametrize(
    ("name", "said"),
    [
        (".hidden", "has no slash and does not begin with a dot"),
        ("a" * 180, "has 100 characters at most; this one has 180"),
    ],
    ids=["a_dot_first", "too_long"],
)
def test_a_model_whose_name_no_folder_can_take_is_refused_in_plain_words(
    imported_models: Path, name: str, said: str
) -> None:
    content = silex_model_zip(name, in_a_folder=False)

    answer = client.post("/petro_inversion/models", content=content, headers=ZIP)

    assert answer.status_code == 422 and said in answer.json()["detail"]
    assert _models() == [("bundled", BUNDLED_MODEL)] and not any(imported_models.glob("*"))


@pytest.mark.usefixtures("imported_models")
def test_an_imported_model_is_removed_and_imported_again_a_bundled_one_stays() -> None:
    zipped = silex_model_zip("site_a")
    assert client.post("/petro_inversion/models", content=zipped, headers=ZIP).status_code == 201

    assert client.delete("/petro_inversion/models/site_a").status_code == 204

    assert _models() == [("bundled", BUNDLED_MODEL)]
    assert client.post("/petro_inversion/models", content=zipped, headers=ZIP).status_code == 201
    bundled = client.delete(f"/petro_inversion/models/{BUNDLED_MODEL}")
    assert bundled.status_code == 409
    assert bundled.json()["detail"] == f"Silex model {BUNDLED_MODEL} comes with PAC. It stays."
    missing = client.delete("/petro_inversion/models/nope")
    assert missing.status_code == 404 and missing.json()["detail"] == "No Silex model named nope."
    assert _models() == [("bundled", BUNDLED_MODEL), ("imported", "site_a")]


@pytest.mark.usefixtures("imported_models")
def test_a_model_stays_while_a_soils_inversion_may_read_it(
    run: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    zipped = silex_model_zip("site_a")
    assert client.post("/petro_inversion/models", content=zipped, headers=ZIP).status_code == 201
    # A soils' inversion with it, queued behind a job that runs.
    release = threading.Event()

    def held(request: ProcessingRequest, *_: object) -> tuple[str, list[WindowError]]:
        assert release.wait(10)
        return f"{request.profile}/held", []

    monkeypatch.setattr(jobs, "run_compute", held)
    request = {"profile": "shots", "processing": processing("active", receiver_count=6)}
    running = client.post("/jobs/processing", json=request).json()
    petro = {"folder": run, "positions_m": [2.5], "workers": 1, "model_name": "site_a"}
    queued = client.post("/jobs/petro_inversion", json=petro).json()
    try:
        used = client.delete("/petro_inversion/models/site_a")
        client.post(f"/jobs/{queued['id']}/stop")
    finally:
        release.set()
    _wait(running)
    # PACo's soils' inversion going: refused too.
    pacos = Job("the soils' inversion of run R", "chat", "shots", "petro_inversion")
    JOBS.start(pacos, pacos.stop.wait)
    try:
        used_by_paco = client.delete("/petro_inversion/models/site_a")
    finally:
        pacos.stop.set()
    assert pacos.done.wait(5)
    unused = client.delete("/petro_inversion/models/site_a")

    assert used.status_code == used_by_paco.status_code == 409
    assert used.json()["detail"] == (
        "Silex model site_a may be in use by a petro inversion job that is queued. Stop it or let "
        "it end, then remove it."
    )
    assert used_by_paco.json()["detail"] == (
        "Silex model site_a may be in use by PACo's job, the soils' inversion of run R. Stop it or "
        "let it end, then remove it."
    )
    assert unused.status_code == 204


@pytest.mark.parametrize("without", MODEL_FILES)
def test_a_model_sigpipe_refuses_is_refused_with_its_sentences(
    imported_models: Path, without: str
) -> None:
    content = silex_model_zip("site_a", without=without)

    answer = client.post("/petro_inversion/models", content=content, headers=ZIP)

    assert answer.status_code == 422
    assert f"{without} is missing" in answer.json()["detail"]
    assert _models() == [("bundled", BUNDLED_MODEL)] and not any(imported_models.glob("*"))


def test_something_that_is_no_zip_is_refused_as_such(imported_models: Path) -> None:
    answer = client.post("/petro_inversion/models", content=b"not a zip", headers=ZIP)

    assert answer.status_code == 422 and "zip" in answer.json()["detail"]
    assert not any(imported_models.glob("*"))


@pytest.mark.usefixtures("imported_models")
@pytest.mark.parametrize("covering", ["site_a", None], ids=["one_covering", "none_covering"])
def test_the_model_covering_the_most_of_a_runs_curves_is_named(
    run: str, monkeypatch: pytest.MonkeyPatch, covering: str | None
) -> None:
    # A site's model beside the bundled one; which covers the run's curves stood in, where PAC
    # asks PACo.
    imported = client.post(
        "/petro_inversion/models", content=silex_model_zip("site_a"), headers=ZIP
    )
    assert imported.status_code == 201
    asked: list[tuple[Path, list[str]]] = []

    def covering_silex_model(run_folder: Path, cards: Iterable[SilexCard]) -> SilexCard | None:
        listed = list(cards)
        asked.append((run_folder, [card.name for card in listed]))
        return next((card for card in listed if card.name == covering), None)

    monkeypatch.setattr(silex_models, "covering_silex_model", covering_silex_model)

    answer = client.get(f"/petro_inversion/{run}/covering_model")

    assert (answer.status_code, answer.json()) == (200, covering)
    # Asked of the run's folder, over every model listed.
    assert asked == [(PROCESSING_DIR / run, [BUNDLED_MODEL, "site_a"])]
    assert client.get("/petro_inversion/shots/nope/covering_model").status_code == 404


def test_the_jobs_on_a_run_are_refused_at_once_where_there_is_no_run(run: str) -> None:
    sampling = {"iteration_count": 1_000, "burn_in_count": 100, "chain_count": 2}

    def inverted(
        folder: str, positions_m: list[float], model_name: str = BUNDLED_MODEL
    ) -> tuple[Response, Response]:
        """The answers of the two inversions of run `folder`'s windows at `positions_m`."""
        seismic = {"modes": [0], "prior": TWO_LAYERS, "sampling": sampling}
        job = {"folder": folder, "positions_m": positions_m, "workers": 1}
        return (
            client.post("/jobs/inversion", json=job | seismic),
            client.post("/jobs/petro_inversion", json=job | {"model_name": model_name}),
        )

    # No name (the processing folder itself): refused as the body's mistake; a name that is no
    # run's (one name, as an older layout's run has, a profile's folder, a run's name that is
    # none): none, said at once in plain words.
    answers = (*inverted("", [2.5]), client.post("/jobs/measuring", json={"folder": ""}))
    assert [one.status_code for one in answers] == [422, 422, 422]
    for folder in ("nope", "shots", "shots/nope"):
        answers = (
            *inverted(folder, [2.5]),
            client.post("/jobs/measuring", json={"folder": folder}),
        )
        assert [one.status_code for one in answers] == [404, 404, 404], folder
        assert {one.json()["detail"] for one in answers} == {f"No such run: {folder}."}
    assert not (PROCESSING_DIR / ".run.lock").exists()
    assert not (PROCESSING_DIR / "shots" / ".run.lock").exists()
    # A position that is none of the run's windows; a Silex model that is not listed.
    seismic, petro = inverted(run, [2.5, 4.0])
    assert seismic.status_code == petro.status_code == 422
    assert "no window at 4 m" in seismic.json()["detail"]
    petro = inverted(run, [2.5], "nope")[1]
    assert petro.status_code == 422
    assert "Unknown Silex model 'nope'" in petro.json()["detail"]
    assert BUNDLED_MODEL in petro.json()["detail"]


def _listed() -> list[str]:
    """The runs' folders, as the pages list them."""
    return [one["folder"] for profile in client.get("/runs").json() for one in profile["runs"]]


def _holding(hold: AbstractContextManager[object]) -> Callable[[], None]:
    """`hold` taken in a thread of its own (as another program holds a run) until the function
    returned lets it go."""
    held, release = threading.Event(), threading.Event()

    def keep() -> None:
        with hold:
            held.set()
            release.wait(timeout=60)

    thread = threading.Thread(target=keep)
    thread.start()
    assert held.wait(timeout=10)

    def let_go() -> None:
        release.set()
        thread.join(timeout=10)

    return let_go


@pytest.mark.parametrize("spelling", ["{run}/", "{profile}/./{run_id}", "{profile}//{run_id}"])
def test_a_job_names_its_run_one_way_only(run: str, spelling: str) -> None:
    # Another spelling of the same folder: the pages, asking by the run's name, would never see
    # the job hold it.
    profile, _, run_id = run.partition("/")
    folder = spelling.format(run=run, profile=profile, run_id=run_id)
    jobs = _job_ids()

    refused = client.post("/jobs/measuring", json={"folder": folder})

    assert refused.status_code == 422 and _job_ids() == jobs
    # The inversions' bodies alike.
    for config in (InversionRunConfig, PetroInversionRunConfig):
        assert "folder" in config.model_fields
        with pytest.raises(ValidationError, match="folder"):
            config.model_validate({"folder": folder})


@pytest.mark.parametrize("spelling", ["{run}/", "{profile}//{run_id}"])
def test_a_route_names_its_run_one_way_only(run: str, spelling: str) -> None:
    # As a body: another spelling of the same folder in a URL is refused, never a run that no job
    # holds (the hold, a pick or an erase while a job works on it).
    folder = f"{run}-spelled"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    profile, _, run_id = folder.partition("/")
    spelled = spelling.format(run=folder, profile=profile, run_id=run_id)

    answers = [
        client.get(f"/runs/{spelled}/hold"),
        client.get(f"/runs/{spelled}"),
        client.get(f"/dispersion/{spelled}/windows"),
        client.delete(f"/dispersion/{spelled}/windows/2.5/picks/0"),
        client.delete(f"/runs/{spelled}"),
    ]

    assert [answer.status_code for answer in answers] == [422] * len(answers)
    assert (PROCESSING_DIR / folder).is_dir()
    shutil.rmtree(PROCESSING_DIR / folder)


def test_a_job_takes_at_most_the_cores_the_server_may_use(monkeypatch: pytest.MonkeyPatch) -> None:
    # A server whose cgroup allows 8 of the machine's cores (sigpipe's core_count stood in).
    monkeypatch.setattr(request_models, "core_count", lambda: 8)
    jobs = _job_ids()
    request = {"profile": "shots", "processing": processing("active", receiver_count=6)}

    refused = [
        client.put("/agent/workers", json={"worker_count": 9}),
        client.post("/jobs/processing", json=request | {"workers": 9}),
    ]

    assert client.get("/machine").json()["core_count"] == 8
    assert [answer.status_code for answer in refused] == [422, 422]
    assert "at most the 8 cores this server may use" in refused[1].text
    assert _job_ids() == jobs
    # Every body that names its workers alike.
    for body in (InversionRunConfig, PetroInversionRunConfig, ModelingRequest):
        with pytest.raises(ValidationError, match="the 8 cores this server may use"):
            body.model_validate({"workers": 9})


def test_a_run_erased_leaves_the_list_and_the_processing_folder(run: str) -> None:
    # A copy of the run, alone in a profile's folder.
    folder = f"erased/{run.partition('/')[2]}"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    assert folder in _listed()

    erased = client.delete(f"/runs/{quote(folder, safe='')}")

    # Its folder gone, and its profile's (it held no other run); the run it copies kept. Erased
    # again it is none, as is a profile's folder: 404, nothing erased; a path out of the
    # processing folder no run's spelling, refused as a body's is.
    assert erased.status_code == 204
    assert folder not in _listed() and run in _listed()
    assert not (PROCESSING_DIR / "erased").exists()
    for none in (folder, "shots"):
        refused = client.delete(f"/runs/{none}")
        assert refused.status_code == 404, none
    # Said in the page's words: a run, not a folder.
    assert refused.json()["detail"] == "No such run: shots."
    assert client.delete("/runs/..%2F..%2Fetc").status_code == 422
    assert (
        client.delete(f"/runs/{quote(folder, safe='')}").json()["detail"]
        == f"No such run: {folder}."
    )
    assert run in _listed()


def test_a_run_from_an_earlier_pac_is_erased_once_converted(run: str) -> None:
    folder = f"{run}-earlier"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    (PROCESSING_DIR / folder / MANIFEST_FILE).write_text("{}", encoding="utf-8")

    refused = client.delete(f"/runs/{quote(folder, safe='')}")

    # Refused as wherever it is read, nothing erased.
    assert refused.status_code == 409 and "must be converted" in refused.json()["detail"]
    assert (PROCESSING_DIR / folder / MANIFEST_FILE).is_file()


def test_a_run_computed_written_or_worked_on_by_a_job_is_not_erased(
    run: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(locks, "WAIT_S", 0.0)
    folder = f"busy/{run.partition('/')[2]}"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)

    # sigpipe's profile runner computing it, the upgrade script converting it: refused at once,
    # saying who holds it.
    let_go = _holding(computing(PROCESSING_DIR / folder))
    try:
        computed = client.delete(f"/runs/{folder}")
    finally:
        let_go()
    let_go = _holding(run_lock(PROCESSING_DIR / folder, "upgrade_runs.py"))
    try:
        converted = client.delete(f"/runs/{folder}")
    finally:
        let_go()
    # An inversion of it queued behind a job that runs: refused, naming it, until it is stopped.
    release = threading.Event()

    def held(request: ProcessingRequest, *_: object) -> tuple[str, list[WindowError]]:
        assert release.wait(10)
        return f"{request.profile}/held", []

    monkeypatch.setattr(jobs, "run_compute", held)
    request = {"profile": "shots", "processing": processing("active", receiver_count=6)}
    running = client.post("/jobs/processing", json=request).json()
    sampling = {"iteration_count": 1_000, "burn_in_count": 100, "chain_count": 2}
    inversion = {"folder": folder, "positions_m": [2.5], "workers": 1, "modes": [0]}
    queued = client.post(
        "/jobs/inversion", json=inversion | {"prior": TWO_LAYERS, "sampling": sampling}
    ).json()
    try:
        used = client.delete(f"/runs/{folder}")
        client.post(f"/jobs/{queued['id']}/stop")
        unused = client.delete(f"/runs/{folder}")
    finally:
        release.set()
    _wait(running)

    assert computed.status_code == converted.status_code == used.status_code == 409
    assert "is being computed" in computed.json()["detail"]
    assert "being written by upgrade_runs.py" in converted.json()["detail"]
    assert used.json()["detail"] == (
        f"Run {folder} is in use by an inversion job that is queued. Stop it or let it end, then "
        "erase."
    )
    # The job that runs computes another profile's run: the run erased beside it.
    assert unused.status_code == 204 and not (PROCESSING_DIR / "busy").exists()


def test_a_run_pacos_job_inverts_is_said_inverted_not_computed(
    run: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = f"held/{run.partition('/')[2]}"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    # PACo's assistant inverting it: the run held as sigpipe's runner holds one.
    job = Job("the inversion of profile held", "chat", "held", "inversion")
    job.begin(folder.partition("/")[2], PROCESSING_DIR / folder)
    monkeypatch.setattr(JOBS, "last", job)
    let_go = _holding(computing(PROCESSING_DIR / folder))
    try:
        hold = client.get(f"/runs/{folder}/hold").json()
        listed = [
            entry
            for profile in client.get("/runs").json()
            for entry in profile["runs"]
            if entry["folder"] == folder
        ]
        picked = client.delete(f"/dispersion/{folder}/windows/2.5/picks/0")
        measured = client.post("/jobs/measuring", json={"folder": folder})
    finally:
        let_go()
        job.done.set()
        shutil.rmtree(PROCESSING_DIR / "held")

    assert hold == {"holder": "inversion"}
    assert [entry["being_computed"] for entry in listed] == [False]
    # A change refused in the same words.
    assert picked.status_code == measured.status_code == 409
    said = f"Run {folder} is being inverted by PACo. Pick, measure or invert when it ends."
    assert picked.json()["detail"] == measured.json()["detail"] == said


def test_a_run_says_what_holds_it_and_a_job_on_it_keeps_every_other_change_out(
    run: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = f"held/{run.partition('/')[2]}"
    shutil.copytree(PROCESSING_DIR / run, PROCESSING_DIR / folder)
    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 0,
    }
    sampling = {"iteration_count": 1_000, "burn_in_count": 100, "chain_count": 2}
    inversion = {"folder": folder, "positions_m": [2.5], "workers": 1, "modes": [0]}
    inversion |= {"prior": TWO_LAYERS, "sampling": sampling}
    free = client.get(f"/runs/{folder}/hold").json()
    unknown = client.get("/runs/shots/none/hold")
    # sigpipe's profile runner computing it, and another as it starts (its run.json not yet
    # written).
    let_go = _holding(computing(PROCESSING_DIR / folder))
    try:
        computed = client.get(f"/runs/{folder}/hold").json()
    finally:
        let_go()
    starting = f"{folder}-starting"
    (PROCESSING_DIR / starting).mkdir()
    let_go = _holding(computing(PROCESSING_DIR / starting))
    try:
        started = client.get(f"/runs/{starting}/hold").json()
    finally:
        let_go()
    # An inversion of it running: nothing else changes it, neither a pick, a deletion nor
    # another job.
    began, release = threading.Event(), threading.Event()

    def held(*_: object) -> list[WindowError]:
        began.set()
        assert release.wait(10)
        return []

    monkeypatch.setattr(jobs, "run_inversion", held)
    inverting = client.post("/jobs/inversion", json=inversion).json()
    assert began.wait(10)
    try:
        inverted = client.get(f"/runs/{folder}/hold").json()
        refused = [
            client.post(f"/dispersion/{folder}/windows/2.5/picks/box", json=box),
            client.delete(f"/dispersion/{folder}/windows/2.5/picks/0"),
            client.post("/jobs/measuring", json={"folder": folder}),
        ]
    finally:
        release.set()
    _wait(inverting)
    picked = client.post(f"/dispersion/{folder}/windows/2.5/picks/box", json=box)
    ended = client.get(f"/runs/{folder}/hold").json()
    shutil.rmtree(PROCESSING_DIR / "held")

    assert free == ended == {"holder": None}
    assert unknown.status_code == 404
    assert computed == started == {"holder": "computing"}
    assert inverted == {"holder": "inversion"}
    for answer in refused:
        assert answer.status_code == 409, answer.json()
        assert answer.json()["detail"] == (
            f"Run {folder} is in use by an inversion job that is running. Stop it or let it end, "
            "then try again."
        )
    assert picked.status_code == 200, picked.json()


# Stopping: at once, what finished kept, nothing half-written (sigpipe.running.stopping).


def _once(check: Callable[[dict[str, Any]], bool], job: dict[str, Any]) -> dict[str, Any]:
    """Job `job` once `check` holds of it."""
    for _ in range(1_200):
        job = client.get(f"/jobs/{job['id']}").json()
        if check(job):
            return job
        time.sleep(0.05)
    raise AssertionError("the job never got there")


def test_a_stopped_run_keeps_the_windows_that_finished() -> None:
    request = {
        "profile": "shots",
        "processing": processing("active", receiver_count=6, receiver_step=1),
        "workers": 1,
    }
    job = _once(
        lambda one: one["completed"] >= 1, client.post("/jobs/processing", json=request).json()
    )

    asked = client.post(f"/jobs/{job['id']}/stop").json()
    job = _wait(job)

    assert asked["state"] == "stopped" or asked["stopping"]
    assert job["state"] == "stopped" and not job["stopping"]
    folder = PROCESSING_DIR / job["run"]
    manifest = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    kept = {window["folder"] for window in manifest["windows"]}
    assert manifest["ended"] == "stopped" and 1 <= len(kept) < job["total"]
    assert {path.name for path in folder.glob("xmid_*")} == kept
    assert not list(folder.rglob(".partial"))
    assert any(one["id"] == job["id"] for one in client.get("/jobs").json())


def test_a_job_stopped_before_it_starts_never_runs() -> None:
    request = {
        "profile": "shots",
        "processing": processing("active", receiver_count=6, receiver_step=1),
        "workers": 1,
    }
    first = client.post("/jobs/processing", json=request).json()
    queued = client.post("/jobs/processing", json=request).json()

    stopped = client.post(f"/jobs/{queued['id']}/stop").json()
    client.post(f"/jobs/{first['id']}/stop")

    assert (stopped["state"], stopped["elapsed_s"], stopped["run"]) == ("stopped", 0.0, None)
    assert _wait(first)["state"] == "stopped"
    assert client.post("/jobs/nope/stop").status_code == 404


def test_a_job_behind_another_is_queued_and_timed_from_its_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    computed: list[str] = []

    def held_first(request: ProcessingRequest, *_: object) -> tuple[str, list[WindowError]]:
        computed.append(request.profile)
        if len(computed) == 1:
            assert release.wait(10)
        return f"{request.profile}/{len(computed)}", []

    monkeypatch.setattr(jobs, "run_compute", held_first)
    request = {"profile": "shots", "processing": processing("active", receiver_count=6)}
    first = client.post("/jobs/processing", json=request).json()
    queued = client.post("/jobs/processing", json=request).json()

    started = _once(lambda one: one["state"] != "queued", first)
    waiting = client.get(f"/jobs/{queued['id']}").json()
    time.sleep(0.5)  # its wait, which is not its time
    release.set()
    ended = _wait(queued)

    # Answered as it stands: the first, none ahead, running; the second queued behind it.
    assert (first["state"], queued["state"]) == ("running", "queued")
    assert started["state"] == "running"
    assert (waiting["state"], waiting["elapsed_s"]) == ("queued", None)
    assert ended["state"] == "succeeded" and ended["elapsed_s"] < 0.5
    assert _wait(first)["elapsed_s"] >= 0.5


def test_ended_jobs_are_kept_to_a_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "ENDED_JOB_COUNT", 2)
    manager = jobs.JobManager()

    # Measurings of no run: each fails at once, one after the other.
    submitted = [manager.submit_measuring("nope").id for _ in range(3)]
    deadline = time.monotonic() + 10
    while (last := manager.get(submitted[-1])) is None or last.state != "failed":
        assert time.monotonic() < deadline, manager.jobs()
        time.sleep(0.05)

    assert [job.id for job in manager.jobs()] == submitted[1:]
    assert manager.get(submitted[0]) is None


def test_a_stopped_inversion_leaves_its_windows_as_they_were(run: str) -> None:
    box = {
        "min_frequency_hz": 10,
        "max_frequency_hz": 60,
        "min_velocity_m_per_s": 100,
        "max_velocity_m_per_s": 400,
        "mode": 0,
    }
    assert client.post(f"/dispersion/{run}/windows/8.5/picks/box", json=box).status_code == 200
    window = PROCESSING_DIR / run / "xmid_8.50"
    before = window / "inversion_error.log"
    before.write_text("an earlier inversion's error\n", encoding="utf-8")
    files = sorted(path.name for path in window.iterdir())
    config = {
        "folder": run,
        "positions_m": [8.5],
        "modes": [0],
        "prior": TWO_LAYERS,
        # Minutes: stopped long before its end.
        "sampling": {"iteration_count": 2_000_000, "burn_in_count": 1_000, "chain_count": 2},
        "workers": 1,
    }
    job = client.post("/jobs/inversion", json=config).json()
    time.sleep(3)  # the position's worker inverting

    client.post(f"/jobs/{job['id']}/stop")
    job = _wait(job)

    assert job["state"] == "stopped" and job["elapsed_s"] < 60
    assert sorted(path.name for path in window.iterdir()) == files  # no staging, nothing new
    assert before.read_text(encoding="utf-8") == "an earlier inversion's error\n"
    assert job["completed"] == 0 and job["errors"] == []
