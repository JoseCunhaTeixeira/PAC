"""The Modeling app's routes on the modeling folder. The Computing page's
(pac.api.routers.modeling): drawings begun blank or from one of its files (none outside it), opened
again and erased (never while a job works on one); the page's drawing previewed (its curves sampled,
its grid painted by sigpipe and pictured), checked (its grid's checks and its shot's mesh's) and
saved; its source's wavelet plotted, its file kept beside the drawing; its chosen shot's domain;
every file a request names read inside the modeling folder alone; its records made by a PAC job
(queued behind the others, its progress told, stopped, failing with its reason) into its folder, a
synthetic profile that PAC's pages read and compute as any, nothing written into the records folder,
no drawing begun under a field profile's name; the machine, SPECFEM2D missing too; and the soils.
The Visualization page's (pac.api.routers.lines): a made line's model from its own files (an elastic
and a soil drawing's), its runs' meshes listed and served (none outside its folder), a shot's waves
watched by a PAC job, kept with the line and played frame by frame (a stopped watch leaving nothing,
the waves gone with the records made again), and what is not there 404. SPECFEM2D's seismograms and
dumps are the stub's (specfem_runs, specfem_frames)."""

import copy
import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from httpx2 import Response
from sigpipe.algorithms.forward.waveform.fullwave import programs, runs, shots, wavefields
from sigpipe.algorithms.forward.waveform.fullwave.checks import (
    line_cost_check,
    mesh_checks,
    shot_mesh,
)
from sigpipe.algorithms.grounds.drawing import axes, background_cells, cells_grid, painted
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.applications.line.modeling import (
    DESCRIPTION_FILE,
    DRAWN_FILE,
    MESH_FOLDER,
    MODEL_FOLDER,
    ColumnGround,
    LineDescription,
    Receivers,
    Recording,
    Shots,
    ShotSource,
    described_ground,
    read_description,
    read_line_files,
    receiver_depths_m,
    receiver_positions_m,
    shot_depths_m,
    shot_positions_m,
)
from sigpipe.figures.style import soil_colors
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import (
    BandWavelet,
    FileWavelet,
    Klauder,
    Ormsby,
    Ricker,
    Sinusoid,
)
from sigpipe.objects.grounds.drawing import Drawing, DrawnGround, Layer
from sigpipe.objects.grounds.ground import GridFile
from sigpipe.objects.grounds.petro_model import SOILS, SoilType, soil_name
from sigpipe.objects.grounds.velocity_model import Elastic
from sigpipe.objects.model import save_yaml
from sigpipe.running.tasks import check

from pac.api import jobs
from pac.api.main import app
from pac.io.drawings import (
    DRAWING_FILE,
    RECORDS_FOLDER,
    SHOT_MESH_FOLDER,
    VIEW_FILE,
    WAVEFIELDS_FOLDER,
    view_file,
)
from pac.io.paths import MODELING_DIR, PROCESSING_DIR, RECORDS_DIR
from pac.presets import new_line
from pac.runners import modeling
from pac.views import GATHER_SAMPLES, VIEW_FRAME_COUNT, drawn_grid_picture, ground_pictures

from .modeling import TESTED, WAVELET_TEXT, fake_programs, layered
from .synthetic import processing

pytestmark = pytest.mark.usefixtures("specfem_runs")

client = TestClient(app)
LAYERS = layered(
    thicknesses_m=(2.0, 3.5, 1_000.0),
    shear_velocities_m_per_s=(150.0, 250.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 500.0, 900.0),
    densities_kg_per_m3=(1_800.0, 1_900.0, 2_000.0),
)
# A small line: twelve receivers a metre apart, three shots (the ends and one at x = 6).
LINE = new_line().replace(
    ground=ColumnGround(column=LAYERS),
    receivers=Receivers(count=12, spacing_m=1.0),
    shots=Shots(every=6),
    record=Recording(duration_s=0.5, sampling_frequency_hz=500.0, quantity="displacement"),
    seed=2,
)
CAVITY = {
    "kind": "circle",
    "name": "cavity",
    "center_m": [5.0, 1.5],
    "radius_m": 1.0,
    "material": {
        "kind": "elastic",
        "shear_velocity_m_per_s": 100.0,
        "compressional_velocity_m_per_s": 200.0,
        "density_kg_per_m3": 1_700.0,
    },
}

SAND = {"kind": "soil", "soil": "sand", "coordination_number": 9.0, "non_slipping_fraction": 1.0}
# What sigpipe says where SPECFEM2D is found nowhere: how to install it.
INSTALL = "python -m sigpipe.specfem2d install"
# What the route says of a profile of the user's named as the drawing.
TAKEN = "a drawing's records are a profile named as the drawing"
# What the routes say of a file named outside the modeling folder.
OUTSIDE = "a drawing names files of the modeling folder alone"


@pytest.fixture(autouse=True)
def start(modeling_folder: Path) -> Path:
    """A line's file in the modeling folder to begin a drawing from: layers.yaml (LINE)."""
    modeling_folder.mkdir()
    save_yaml(LINE, modeling_folder / "layers.yaml")
    return modeling_folder / "layers.yaml"


def _new(name: str, start: str | None = "layers.yaml") -> dict[str, Any]:
    reply = client.post("/modeling/drawings", json={"name": name, "start": start})
    assert reply.status_code == 201, reply.text
    return reply.json()


def _once(holds: Callable[[dict[str, Any]], bool], job: dict[str, Any]) -> dict[str, Any]:
    """Job `job` once `holds` holds of it."""
    deadline = time.monotonic() + 120
    while not holds(job := client.get(f"/jobs/{job['id']}").json()):
        assert time.monotonic() < deadline, job
        time.sleep(0.05)
    return job


def _ended(job: dict[str, Any]) -> dict[str, Any]:
    return _once(lambda one: one["state"] not in ("queued", "running"), job)


def _scratch() -> list[str]:
    """What a making left hidden in drawing a's folder (its scratch folder)."""
    return [path.name for path in (MODELING_DIR / "a").iterdir() if path.name.startswith(".")]


def _records() -> dict[str, bytes]:
    """The records folder's files, by their path in it."""
    return {
        str(path.relative_to(RECORDS_DIR)): path.read_bytes()
        for path in sorted(RECORDS_DIR.rglob("*"))
        if path.is_file()
    }


def _held(began: threading.Event) -> Callable[..., None]:
    """A job's work that holds until the job is asked to stop (its stop event, wherever it is
    given), `began` set once it runs."""

    def held(*arguments: object, **keywords: object) -> None:
        (stop,) = (
            one for one in (*arguments, *keywords.values()) if isinstance(one, threading.Event)
        )
        began.set()
        assert stop.wait(10)
        check(stop)

    return held


def test_no_modeling_folder_lists_nothing_and_is_made_by_the_first_drawing(
    modeling_folder: Path,
) -> None:
    shutil.rmtree(modeling_folder)
    assert client.get("/modeling/drawings").json() == {"drawings": [], "starts": []}
    _new("a", None)
    assert client.get("/modeling/drawings").json() == {"drawings": ["a"], "starts": []}


def test_the_modeling_folder_lists_its_drawings_and_what_they_begin_from(
    modeling_folder: Path,
) -> None:
    assert client.get("/modeling/drawings").json() == {"drawings": [], "starts": ["layers.yaml"]}
    blank, layers = _new("blank", None), _new("layered")
    assert [region["name"] for region in blank["drawing"]["regions"]] == ["ground"]
    names = [region["name"] for region in layers["drawing"]["regions"]]
    assert names == ["layer 1", "layer 2", "half-space"]
    assert layers["line"]["receivers"]["count"] == 12 and layers["shot"] == 0
    assert layers["line"]["ground"] == {"kind": "drawing", "path": DRAWING_FILE}
    written = {p.name for p in (modeling_folder / "layered").iterdir()}
    assert written == {DRAWING_FILE, DESCRIPTION_FILE, SHOT_MESH_FOLDER}  # the drawing, no grid
    listed = {"drawings": ["blank", "layered"], "starts": ["layers.yaml"]}
    assert client.get("/modeling/drawings").json() == listed
    assert client.get("/modeling/drawings/layered").json() == layers


def test_a_drawing_is_made_once_in_a_folder_of_its_own() -> None:
    _new("a", None)
    assert client.post("/modeling/drawings", json={"name": "a"}).status_code == 409
    for name in ("..", ".hidden", "a/b", "a\\b", ""):  # a separator, hidden, up, nothing
        assert client.post("/modeling/drawings", json={"name": name}).status_code == 422, name
    assert client.get("/modeling/drawings/missing").status_code == 404
    assert client.get("/modeling/drawings/.hidden").status_code == 422


def test_a_drawing_begins_from_a_file_of_the_modeling_folder_alone(
    modeling_folder: Path, tmp_path: Path
) -> None:
    # A line's file outside the folder, named up out of it, by its own path or by a link in the
    # folder; and a file that is not there.
    elsewhere = tmp_path / "elsewhere.yaml"
    save_yaml(LINE, elsewhere)
    (modeling_folder / "link.yaml").symlink_to(elsewhere)
    for start in (
        str(elsewhere.relative_to(modeling_folder, walk_up=True)),
        str(elsewhere),
        "link.yaml",
        "missing.yaml",
    ):
        reply = client.post("/modeling/drawings", json={"name": "b", "start": start})
        assert reply.status_code == 422, start
        assert "a file of the modeling folder" in reply.json()["detail"], start
    assert not (modeling_folder / "b").exists()


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


@pytest.mark.parametrize("named", ["absolute", "up"])
def test_a_drawing_names_files_of_the_modeling_folder_alone(
    modeling_folder: Path, tmp_path: Path, named: str
) -> None:
    # A wavelet's file and a grid outside the modeling folder, named by their own path or up out
    # of it, by the page's drawing (its background, its line's ground or wavelet) or as a wavelet
    # to plot: every route that reads or saves them refuses them (the page reaches PAC over the
    # network), the drawing left as it was saved and no line made; in the modeling folder, up
    # out of the drawing's, they are read.
    (tmp_path / "pulse.txt").write_text(WAVELET_TEXT, encoding="utf-8")
    ground_grid(LAYERS, np.arange(-30.0, 31.0), 0.5, 20.0).save(tmp_path / "ground.hdf5")
    drawing, started = _new("a"), [job["id"] for job in client.get("/jobs").json()]
    saved = _files(modeling_folder / "a")

    def outside(name: str) -> str:
        file = tmp_path / name
        return str(
            file if named == "absolute" else file.relative_to(modeling_folder / "a", walk_up=True)
        )

    grid = {"kind": "grid", "path": outside("ground.hdf5")}
    wavelet = {"kind": "file", "path": outside("pulse.txt")}
    for edited, path in (
        (drawing | {"drawing": drawing["drawing"] | {"background": grid}}, grid["path"]),
        (drawing | {"line": drawing["line"] | {"ground": grid}}, grid["path"]),
        (drawing | {"line": drawing["line"] | {"source": {"wavelet": wavelet}}}, wavelet["path"]),
    ):
        for route in ("preview", "checks", "domain", "save"):
            reply = client.post(f"/modeling/drawings/a/{route}", json=edited)
            assert reply.status_code == 422, (route, edited)
            assert reply.json()["detail"] == f"{path}: {OUTSIDE}"
        reply = client.post("/jobs/modeling", json={"name": "a"} | edited)
        assert reply.status_code == 422 and reply.json()["detail"] == f"{path}: {OUTSIDE}"
    reply = client.post("/modeling/drawings/a/wavelet", json={"wavelet": wavelet})
    assert reply.status_code == 422 and reply.json()["detail"] == f"{wavelet['path']}: {OUTSIDE}"
    assert _files(modeling_folder / "a") == saved
    assert [job["id"] for job in client.get("/jobs").json()] == started

    shutil.copy(tmp_path / "pulse.txt", modeling_folder)
    shutil.copy(tmp_path / "ground.hdf5", modeling_folder)
    over = _new("b", "ground.hdf5")
    assert over["drawing"]["background"] == {"kind": "grid", "path": "../ground.hdf5"}
    assert client.post("/modeling/drawings/b/preview", json=over).status_code == 200
    up = {"kind": "file", "path": "../pulse.txt"}
    assert client.post("/modeling/drawings/b/wavelet", json={"wavelet": up}).status_code == 200


@pytest.mark.parametrize("named", ["absolute", "up"])
def test_a_drawing_is_never_begun_from_a_line_naming_files_outside_the_folder(
    modeling_folder: Path, tmp_path: Path, named: str
) -> None:
    # A line's file of the modeling folder, its ground a grid outside it or its wavelet a file
    # outside it, each named by its own path or up out of the folder.
    (tmp_path / "pulse.txt").write_text(WAVELET_TEXT, encoding="utf-8")
    ground_grid(LAYERS, np.arange(-30.0, 31.0), 0.5, 20.0).save(tmp_path / "ground.hdf5")

    def outside(name: str) -> Path:
        file = tmp_path / name
        return file if named == "absolute" else file.relative_to(modeling_folder, walk_up=True)

    for line in (
        LINE.replace(ground=GridFile(path=outside("ground.hdf5"))),
        LINE.replace(source=ShotSource(wavelet=FileWavelet(path=outside("pulse.txt")))),
    ):
        save_yaml(line, modeling_folder / "outside.yaml")
        reply = client.post("/modeling/drawings", json={"name": "b", "start": "outside.yaml"})
        assert reply.status_code == 422 and OUTSIDE in reply.json()["detail"], line
        assert not (modeling_folder / "b").exists()


def test_preview_samples_the_curves_and_gives_the_picture_of_the_grid(
    modeling_folder: Path,
) -> None:
    drawing = _new("a")
    drawing["drawing"]["regions"].insert(0, CAVITY)
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    assert reply.status_code == 200, reply.text
    preview = reply.json()
    drawn = Drawing.model_validate(drawing["drawing"])
    ring = np.array(preview["curves_m"][0])
    np.testing.assert_allclose(np.hypot(*(ring - (5.0, 1.5)).T), 1.0)
    assert len(preview["curves_m"]) == 4
    assert preview["curves_m"][1][0] == [drawn.span_m[0], 2.0]
    assert preview["receiver_positions_m"] == [float(i) for i in range(12)]
    assert preview["shot_positions_m"] == list(shot_positions_m(LINE)) and preview["empty"] is None
    cells = painted(drawn, background_cells(drawn, modeling_folder / "a"))
    grid = preview["shear_velocity_picture"]
    assert grid == drawn_grid_picture(drawn, cells).model_dump(mode="json")
    positions_m, elevations_m = axes(drawn)
    across_m, down_m = drawn.cell_m
    assert (grid["start_m"], grid["end_m"]) == (
        positions_m[0] - across_m / 2,
        positions_m[-1] + across_m / 2,
    )
    assert grid["depth_m"] == elevations_m.size * down_m
    assert (grid["min_shear_velocity_m_per_s"], grid["max_shear_velocity_m_per_s"]) == (100, 450)

    assert preview["surface_curve_m"] is None and preview["water_table_curve_m"] is None
    drawing["drawing"]["surface"] = {"points_m": [[0.0, 1.0], [11.0, 0.5]]}
    preview = client.post("/modeling/drawings/a/preview", json=drawing).json()
    assert preview["surface_curve_m"][0] == [drawn.span_m[0], 1.0]
    assert preview["surface_curve_m"][-1][1] == 0.5

    del drawing["drawing"]["surface"]
    drawing["drawing"]["regions"] = [CAVITY]
    preview = client.post("/modeling/drawings/a/preview", json=drawing).json()
    assert preview["empty"].endswith("a layer down to the section's bottom fills them")
    grid = preview["shear_velocity_picture"]
    assert (grid["min_shear_velocity_m_per_s"], grid["max_shear_velocity_m_per_s"]) == (100, 100)


def test_a_water_table_is_drawn_over_soils_only() -> None:
    drawing = _new("a")
    drawing["drawing"]["water_table"] = {"points_m": [[0.0, 2.5]], "smooth": True}
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    assert reply.status_code == 422 and "the soils' only" in reply.text

    drawing["drawing"]["regions"][0]["material"] = SAND
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    assert reply.status_code == 200, reply.text
    curve = np.array(reply.json()["water_table_curve_m"])
    assert (
        curve[0].tolist() == [drawing["drawing"]["span_m"][0], 2.5] and (curve[:, 1] == 2.5).all()
    )


def test_a_refused_surface_or_water_table_says_why(modeling_folder: Path) -> None:
    drawing = _new("a")
    drawn = drawing["drawing"]
    drawn["surface"] = {"points_m": [[0.0, drawn["depth_m"]]], "smooth": False}
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    (error,) = reply.json()["detail"]
    assert reply.status_code == 422 and error["loc"] == ["body", "drawing"]
    assert "The surface must lie a cell above the section's bottom" in error["msg"]

    drawn["surface"] = {"points_m": [[0.0, 1.0], [11.0, 0.5]], "smooth": False}
    drawn["regions"][0]["material"] = SAND
    before = (modeling_folder / "a" / DRAWING_FILE).read_bytes()
    for table, said in (
        ([[0.0, 3.0], [4.0, 6.0]], "A water table slopes 1 in 4 at most"),
        ([[0.0, 0.8], [11.0, 0.9]], "The water table must lie under the surface"),
    ):
        drawn["water_table"] = {"points_m": table, "smooth": False}
        for route in ("preview", "save"):
            reply = client.post(f"/modeling/drawings/a/{route}", json=drawing)
            assert reply.status_code == 422 and said in reply.json()["detail"], (route, table)
    assert (
        modeling_folder / "a" / DRAWING_FILE
    ).read_bytes() == before  # a refused save writes nothing


def test_a_surface_and_a_water_table_are_saved_and_opened_again(modeling_folder: Path) -> None:
    drawing = _new("a")
    drawn = drawing["drawing"]
    drawn["regions"][0]["material"] = SAND
    drawn["surface"] = {"points_m": [[0.0, 1.0], [11.0, 0.5]], "smooth": False}
    drawn["water_table"] = {"points_m": [[0.0, 2.5], [11.0, 3.0]], "smooth": True}
    assert client.post("/modeling/drawings/a/save", json=drawing).status_code == 204
    opened = client.get("/modeling/drawings/a").json()
    assert opened["drawing"]["surface"] == drawn["surface"]
    assert opened["drawing"]["water_table"] == drawn["water_table"]
    # The saved line's ground is the drawing, its cells standing on the surface: each column's
    # ground is its elevation.
    ground = described_ground(read_description(modeling_folder / "a" / DESCRIPTION_FILE))
    assert isinstance(ground, DrawnGround) and ground.drawing == Drawing.model_validate(drawn)
    depths_m = np.interp(ground.grid.positions_m, [0.0, 11.0], [1.0, 0.5])
    np.testing.assert_allclose(ground.grid.ground_elevations_m, -depths_m)


def test_a_refused_drawing_says_where() -> None:
    drawing = _new("a")
    drawing["drawing"]["regions"][1]["material"]["compressional_velocity_m_per_s"] = 300.0
    drawing["line"]["receivers"]["count"] = 1
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    assert reply.status_code == 422
    errors = {tuple(error["loc"]): error["msg"] for error in reply.json()["detail"]}
    at = ("body", "drawing", "regions", 1, "layer", "material", "elastic")
    assert "compressional_velocity_m_per_s must be above shear_velocity_m_per_s" in errors[at]
    assert "greater than or equal to 2" in errors["body", "line", "receivers", "count"]
    drawing = _new("b") | {"shot": 3}
    reply = client.post("/modeling/drawings/b/preview", json=drawing)
    assert reply.status_code == 422 and "one of the line's 3 shots" in reply.text


def test_a_refused_par_file_entry_is_said_by_its_name_with_the_specfem2d_settings() -> None:
    drawing = _new("a")
    drawing["line"]["specfem2d"]["par_file_entries"] = [["time_stepping_scheme", 2], ["DT", 1]]
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    assert reply.status_code == 422
    errors = {tuple(error["loc"]): error["msg"] for error in reply.json()["detail"]}
    assert "par_file_entries: DT is written from" in errors["body", "line", "specfem2d"]


def test_a_request_with_an_unknown_field_is_refused_at_its_place(modeling_folder: Path) -> None:
    drawing = _new("a")
    wavelet = {"wavelet": drawing["line"]["source"]["wavelet"]}
    # Every request body of the page, valid.
    requests: dict[tuple[str, str], dict[str, Any]] = {
        ("POST", "/modeling/drawings"): {"name": "b"},
        ("POST", "/modeling/drawings/a/preview"): drawing,
        ("POST", "/modeling/drawings/a/checks"): drawing,
        ("POST", "/modeling/drawings/a/domain"): drawing,
        ("POST", "/modeling/drawings/a/save"): drawing,
        ("POST", "/jobs/modeling"): {"name": "a"} | drawing | {"workers": 1},
        ("POST", "/modeling/drawings/a/wavelet"): wavelet,
    }
    started = [job["id"] for job in client.get("/jobs").json()]

    answers = {
        request: client.request(*request, json=body | {"unknown": 1})
        for request, body in requests.items()
    }

    # Refused, for that field alone, at its place in the body; nothing made, no job started.
    assert {request: answer.status_code for request, answer in answers.items()} == dict.fromkeys(
        requests, 422
    )
    for request, answer in answers.items():
        (error,) = answer.json()["detail"]
        assert (error["type"], error["loc"]) == ("extra_forbidden", ["body", "unknown"]), request
    assert not (modeling_folder / "b").exists()
    assert [job["id"] for job in client.get("/jobs").json()] == started


@pytest.mark.parametrize(
    "wavelet",
    [
        {"kind": "band", "min_frequency_hz": 4.0, "max_frequency_hz": 60.0},
        {"kind": "ricker", "peak_frequency_hz": 25.0},
        {"kind": "sinusoid", "frequency_hz": 30.0, "cycle_count": 3.0},
    ],
    ids=["band", "ricker", "sinusoid"],
)
def test_a_wavelet_is_sampled_for_its_plot(wavelet: dict[str, Any]) -> None:
    _new("a")
    reply = client.post("/modeling/drawings/a/wavelet", json={"wavelet": wavelet})
    assert reply.status_code == 200
    assert set(reply.json()) == {
        "times_s",
        "samples",
        "frequencies_hz",
        "amplitudes",
        "min_frequency_hz",
        "max_frequency_hz",
        "lowest_frequency_hz",
        "highest_frequency_hz",
        "lead_time_s",
    }


def test_the_soil_types_are_sent_with_sigpipes_names_and_their_properties() -> None:
    # The Ground panel offers each type by the name sigpipe gives it (the one every legend and
    # section writes), and shows its properties, which a soil of its own starts from.
    reply = client.get("/modeling/soils")
    assert reply.status_code == 200
    assert reply.json() == [
        {"type": str(soil), "name": soil_name(soil), "properties": properties.model_dump()}
        for soil, properties in SOILS.items()
    ]
    assert [one["type"] for one in reply.json()][:2] == ["clay", "silt"] and len(reply.json()) == 10


def test_each_kind_of_wavelet_is_sent_as_pac_begins_it_its_band_given() -> None:
    # The Source panel's kinds, each as it begins when chosen (a file's is the file given, so none
    # is sent): sigpipe requires a wavelet's band, and PAC gives the one sigpipe's defaults were;
    # its durations and cycles are sigpipe's.
    reply = client.get("/modeling/wavelets")
    assert reply.status_code == 200
    assert reply.json() == [
        one.model_dump()
        for one in (
            BandWavelet(min_frequency_hz=4.0, max_frequency_hz=80.0),
            Ricker(peak_frequency_hz=30.0),
            Sinusoid(frequency_hz=30.0),
            Ormsby(
                rise_start_frequency_hz=4.0,
                rise_end_frequency_hz=8.0,
                fall_start_frequency_hz=60.0,
                fall_end_frequency_hz=80.0,
            ),
            Klauder(start_frequency_hz=4.0, end_frequency_hz=80.0),
        )
    ]


def test_a_wavelet_refused_says_why() -> None:
    _new("a")
    reply = client.post(
        "/modeling/drawings/a/wavelet",
        json={"wavelet": {"kind": "band", "min_frequency_hz": 60.0, "max_frequency_hz": 4.0}},
    )
    assert reply.status_code == 422 and "min_frequency_hz < max_frequency_hz" in reply.text


def _upload(name: str, text: str) -> Response:
    """The wavelet's file `name` holding `text`, uploaded into the drawing a as the page sends
    it."""
    return client.put(
        "/modeling/drawings/a/wavelet_file",
        params={"name": name},
        content=text,
        headers={"Content-Type": "application/octet-stream"},
    )


def test_a_wavelet_file_uploaded_is_kept_beside_the_drawing(modeling_folder: Path) -> None:
    _new("a")
    folder = modeling_folder / "a"

    reply = _upload("pulse.csv", WAVELET_TEXT.replace(" ", ","))
    assert reply.status_code == 200, reply.text
    assert reply.json() == {"kind": "file", "path": "wavelet.csv"}
    assert (folder / "wavelet.csv").read_text() == WAVELET_TEXT.replace(" ", ",")
    # Another in its place.
    reply = _upload("pulse.txt", WAVELET_TEXT)
    assert reply.json() == {"kind": "file", "path": "wavelet.txt"}
    assert (folder / "wavelet.txt").read_text() == WAVELET_TEXT
    assert not (folder / "wavelet.csv").exists()

    # The line on it checked, saved and opened again: its file named beside the drawing.
    drawing = client.get("/modeling/drawings/a").json()
    drawing["line"]["source"]["wavelet"] = reply.json()
    checks = client.post("/modeling/drawings/a/checks", json=drawing)
    assert checks.status_code == 200, checks.text
    assert [check["name"] for check in checks.json()][:2] == ["grid", "points per wavelength"]
    assert client.post("/modeling/drawings/a/save", json=drawing).status_code == 204
    assert client.get("/modeling/drawings/a").json()["line"] == drawing["line"]
    written = yaml.safe_load((folder / DESCRIPTION_FILE).read_text(encoding="utf-8"))
    assert written["source"]["wavelet"] == {"kind": "file", "path": "wavelet.txt"}
    wavelet = read_description(folder / DESCRIPTION_FILE).source.wavelet
    assert isinstance(wavelet, FileWavelet) and wavelet.path == folder / "wavelet.txt"


def test_a_wavelet_file_sigpipe_refuses_is_said_and_not_kept(modeling_folder: Path) -> None:
    _new("a")
    assert _upload("pulse.txt", WAVELET_TEXT).status_code == 200
    # sigpipe's sentence, the file named as it was given.
    for text, said in (
        (
            "0 1 2\n0.001 2 3\n",
            "The wavelet's file mine.csv must hold two columns, time (s) and amplitude, got 3 on "
            "its line 1",
        ),
        (
            "0 1\n0.002 2\n0.001 3\n",
            "The wavelet's file mine.csv must have its times increase, got 0.002 s then 0.001 s",
        ),
    ):
        reply = _upload("mine.csv", text)
        assert reply.status_code == 422, reply.text
        assert reply.json()["detail"] == said
    for name in ("../pulse.txt", ".hidden"):  # a file's own name only
        assert _upload(name, WAVELET_TEXT).status_code == 422, name
    # The file kept before, alone.
    kept = sorted(path.name for path in (modeling_folder / "a").iterdir() if path.stem == "wavelet")
    assert kept == ["wavelet.txt"]
    assert (modeling_folder / "a" / "wavelet.txt").read_text() == WAVELET_TEXT


def test_a_wavelet_file_is_plotted_from_the_drawings_folder() -> None:
    _new("a")
    wavelet = _upload("pulse.txt", WAVELET_TEXT).json()

    reply = client.post("/modeling/drawings/a/wavelet", json={"wavelet": wavelet})

    assert reply.status_code == 200, reply.text
    plot = reply.json()
    # Its samples before t = 0 lead it; its band a 25 Hz Ricker's (0.48 to 1.64 times 25 Hz).
    assert plot["lead_time_s"] == pytest.approx(0.08)
    assert plot["times_s"][0] == pytest.approx(-0.08)
    assert plot["min_frequency_hz"] == pytest.approx(12.0, abs=0.5)
    assert plot["max_frequency_hz"] == pytest.approx(41.0, abs=0.5)
    missing = {"kind": "file", "path": "missing.txt"}
    reply = client.post("/modeling/drawings/a/wavelet", json={"wavelet": missing})
    assert reply.status_code == 422 and "does not exist" in reply.json()["detail"]


def test_the_chosen_shots_domain_lies_around_the_line() -> None:
    # A blank drawing, one level layer down to the section's bottom, under the new line (24
    # receivers 2 m apart, the two end shots): its second shot chosen.
    drawing: dict[str, Any] = _new("a", None) | {"shot": 1}
    line = LineDescription.model_validate(drawing["line"])
    first_m, *_, last_m = receiver_positions_m(line.receivers)

    reply = client.post("/modeling/drawings/a/domain", json=drawing)

    assert reply.status_code == 200, reply.text
    domain = reply.json()
    # Its outline beyond the receivers, its absorbing layers' inner edges between them and it.
    assert domain["left_m"] < domain["absorbing_left_m"] < first_m
    assert last_m < domain["absorbing_right_m"] < domain["right_m"]
    assert domain["bottom_m"] < domain["absorbing_bottom_m"] < 0.0
    # One ground all along: a run of one side of the shot, and its mirror.
    middle_m = (domain["left_m"] + domain["right_m"]) / 2
    assert middle_m == pytest.approx(shot_positions_m(line)[1])
    # Its half-space's top level at the layer's base, across the outline.
    top_m = np.array(domain["half_space_top_m"])
    np.testing.assert_allclose(top_m[:, 1], -drawing["drawing"]["depth_m"])
    assert (top_m[0, 0], top_m[-1, 0]) == pytest.approx((domain["left_m"], domain["right_m"]))

    # Under Stacey's condition the outline's edges absorb: its inner edges are the outline.
    drawing["line"]["specfem2d"]["absorbing_boundary"] = "stacey"
    stacey = client.post("/modeling/drawings/a/domain", json=drawing).json()
    assert [stacey[f"absorbing_{side}_m"] for side in ("left", "right", "bottom")] == [
        stacey[f"{side}_m"] for side in ("left", "right", "bottom")
    ]
    # A ground that changes along the line is not spun round its shot: refused, said why.
    drawing["drawing"]["regions"].insert(0, CAVITY)
    drawing["line"]["specfem2d"] |= {"geometry": "axisymmetric", "absorbing_boundary": "c-pml"}
    reply = client.post("/modeling/drawings/a/domain", json=drawing)
    assert reply.status_code == 422 and "the same all along" in reply.json()["detail"]


def test_save_then_open_again(modeling_folder: Path) -> None:
    drawing = _new("a")
    drawing["drawing"]["regions"].insert(0, CAVITY | {"kind": "ellipse", "radii_m": [1.0, 0.5]})
    del drawing["drawing"]["regions"][0]["radius_m"]
    drawing["line"]["record"]["duration_s"] = 0.75
    assert client.post("/modeling/drawings/a/save", json=drawing).status_code == 204
    opened = client.get("/modeling/drawings/a").json()
    first = drawing["drawing"]["regions"][0]
    assert opened["drawing"]["regions"][0] == first | {"angle_degrees": 0.0}
    assert opened["line"] == drawing["line"]
    meshes = [path.name for path in (modeling_folder / "a" / SHOT_MESH_FOLDER).iterdir()]
    assert meshes == ["shot1"]  # the first of three shots' mesh

    shallow = drawing | {"drawing": drawing["drawing"] | {"regions": [CAVITY]}}
    reply = client.post("/modeling/drawings/a/save", json=shallow)
    assert reply.status_code == 422 and "cells hold no region" in reply.json()["detail"]
    assert client.get("/modeling/drawings/a").json()["line"]["record"]["duration_s"] == 0.75


# A drawing's checks, its line LINE's receivers and shots (as the seed 3 draws them) under a 10 to
# 40 Hz band, its records 0.5 s long at 1 kHz.
WAVELET = BandWavelet(min_frequency_hz=10.0, max_frequency_hz=40.0)
CHECKED = LINE.replace(
    seed=3,
    record=Recording(duration_s=0.5, sampling_frequency_hz=1_000.0, quantity="displacement"),
    source=ShotSource(wavelet=WAVELET),
)
MESH_CHECKS = [
    "points per wavelength",
    "element shapes",
    "run cost",
    "absorbing layers",
    "line cost",
]
TOP = Layer(
    name="top",
    points_m=((0.0, 2.0),),
    material=Elastic(
        shear_velocity_m_per_s=150.0,
        compressional_velocity_m_per_s=300.0,
        density_kg_per_m3=1_800.0,
    ),
)
BOTTOM = TOP.replace(name="bottom", points_m=((0.0, 30.0),))


def _checks_of(drawn: Drawing, shot: int = 0) -> list[dict[str, Any]]:
    """The checks the route gives of `drawn` under CHECKED, its shot `shot` chosen."""
    _new("a", None)
    drawing = {
        "drawing": drawn.model_dump(mode="json"),
        "line": CHECKED.model_dump(mode="json"),
        "shot": shot,
    }
    reply = client.post("/modeling/drawings/a/checks", json=drawing)
    assert reply.status_code == 200, reply.text
    return reply.json()


def test_a_drawings_checks_are_its_grids_and_its_shots_meshs() -> None:
    drawn = Drawing(span_m=(-10.0, 30.0), depth_m=30.0, cell_m=(0.5, 0.5), regions=(TOP, BOTTOM))
    checks = _checks_of(drawn, shot=1)
    assert [check["name"] for check in checks] == ["grid", *MESH_CHECKS]
    assert all(check["holds"] for check in checks), checks
    ground = DrawnGround(drawing=drawn, grid=cells_grid(drawn, painted(drawn, None)))
    places = (
        shot_positions_m(CHECKED),
        shot_depths_m(CHECKED),
        receiver_positions_m(CHECKED.receivers),
        receiver_depths_m(CHECKED.receivers),
    )
    mesh = shot_mesh(ground, *places, WAVELET, CHECKED.specfem2d, 1)
    meshes = mesh_checks(mesh, WAVELET, CHECKED.specfem2d, 1_000.0, 0.5)
    line = line_cost_check(mesh, ground, *places, WAVELET, CHECKED.specfem2d, 1_000.0, 0.5, 1)
    assert checks[1:] == [check.model_dump(mode="json") for check in (*meshes, line)]


def test_a_line_meshed_in_rows_is_checked_so_beside_its_free_form_cost() -> None:
    # The line's cost as its settings mesh it, in rows, then as the free-form mesh would.
    drawing = _new("a")
    drawing["line"]["specfem2d"]["meshing"] = "rows"
    checks = client.post("/modeling/drawings/a/checks", json=drawing).json()
    assert [found["name"] for found in checks] == ["grid", *MESH_CHECKS]
    assert re.search(r", in rows; free-form about [\d.]+ (s|min|h)$", checks[-1]["found"]), checks


def test_an_axisymmetric_line_is_checked_free_form_alone_and_refused_in_rows() -> None:
    # Spun round the shot, a line is meshed free-form: its cost told so alone, rows refused.
    drawing = _new("a")
    drawing["line"]["specfem2d"]["geometry"] = "axisymmetric"
    checks = client.post("/modeling/drawings/a/checks", json=drawing).json()
    assert re.search(r"as long as this shot's, free-form$", checks[-1]["found"]), checks
    drawing["line"]["specfem2d"]["meshing"] = "rows"
    reply = client.post("/modeling/drawings/a/checks", json=drawing)
    assert reply.status_code == 422
    assert "an axisymmetric run is meshed free-form" in reply.text, reply.text


def test_a_closed_body_meshed_in_rows_is_refused_and_named_the_free_form_mesh(
    modeling_folder: Path,
) -> None:
    # Rows follow boundaries that run across the ground: a cavity's circle is refused by the
    # checks and the save, which write nothing; free-form, it is meshed.
    drawing = _new("a")
    drawing["drawing"]["regions"].insert(0, CAVITY)
    drawing["line"]["specfem2d"]["meshing"] = "rows"
    before = sorted(path.name for path in (modeling_folder / "a").rglob("*"))
    for route in ("checks", "save"):
        reply = client.post(f"/modeling/drawings/a/{route}", json=drawing)
        assert reply.status_code == 422, route
        assert "closed boundary" in reply.json()["detail"], reply.json()
        assert 'free-form mesh (meshing "free")' in reply.json()["detail"], reply.json()
    assert sorted(path.name for path in (modeling_folder / "a").rglob("*")) == before

    drawing["line"]["specfem2d"]["meshing"] = "free"
    assert client.post("/modeling/drawings/a/save", json=drawing).status_code == 204


def test_a_drawing_with_empty_cells_is_checked_by_its_grid_alone() -> None:
    drawn = Drawing(span_m=(-10.0, 30.0), depth_m=30.0, cell_m=(0.5, 0.5), regions=(TOP,))
    (grid,) = _checks_of(drawn)
    assert grid["name"] == "grid" and not grid["holds"] and "cells hold no region" in grid["found"]


def test_checks_find_the_grid_and_the_shots_mesh() -> None:
    drawing = _new("a")
    checks = client.post("/modeling/drawings/a/checks", json=drawing).json()
    assert [found["name"] for found in checks] == ["grid", *MESH_CHECKS]
    assert checks[0] == {
        "name": "grid",
        "found": "every cell holds a region or the background",
        "holds": True,
    }
    drawing["drawing"]["regions"] = [CAVITY]  # cells left empty: the grid's check alone
    (grid,) = client.post("/modeling/drawings/a/checks", json=drawing).json()
    assert grid["name"] == "grid" and grid["holds"] is False


def test_a_drawing_that_changes_along_the_line_is_refused_on_the_axis(
    modeling_folder: Path,
) -> None:
    # An axisymmetric run takes a ground the same all along (sigpipe's shot_runs): a cavity makes
    # the drawn ground change, which the checks and the save say, writing nothing.
    drawing = _new("a")
    drawing["drawing"]["regions"].insert(0, CAVITY)
    drawing["line"]["specfem2d"]["geometry"] = "axisymmetric"
    before = sorted(path.name for path in (modeling_folder / "a").rglob("*"))

    for route in ("checks", "save"):
        reply = client.post(f"/modeling/drawings/a/{route}", json=drawing)
        assert reply.status_code == 422 and "the same all along" in reply.json()["detail"], route
    assert sorted(path.name for path in (modeling_folder / "a").rglob("*")) == before

    del drawing["drawing"]["regions"][0]  # the same all along again: the axis takes it
    assert client.post("/modeling/drawings/a/save", json=drawing).status_code == 204


def test_a_drawings_records_are_a_synthetic_profile_the_compute_pages_read_and_compute() -> None:
    drawing = _new("a")
    drawing["line"]["record"] = {
        "duration_s": 1.6,
        "sampling_frequency_hz": 1_000.0,
        "quantity": "displacement",
    }
    reply = client.post("/jobs/modeling", json={"name": "a"} | drawing | {"workers": 2})
    assert reply.status_code == 202, reply.text
    assert (reply.json()["kind"], reply.json()["target"]) == ("modeling", "a")
    job = _ended(reply.json())
    # One ground all along the line: one run makes its three shots.
    assert job["state"] == "succeeded" and job["completed"] == job["total"] == 1, job
    # A synthetic profile named as the drawing, in its folder, sigpipe's write_line's files.
    assert {"name": "a", "record_kind": "synthetic"} in client.get("/profiles").json()
    made = Profile.model_validate(client.get("/profiles/a").json())
    records = [record.name for record in made.records]
    assert len(records) == 3 and made.kind == "active"
    profile = MODELING_DIR / "a" / RECORDS_FOLDER
    assert {*records, DESCRIPTION_FILE, DRAWN_FILE} <= {path.name for path in profile.iterdir()}
    assert (profile / MODEL_FOLDER / DRAWING_FILE).is_file()
    line = LineDescription.model_validate(drawing["line"])
    sources_m = [record.source.x_m for record in made.records if record.source is not None]
    assert sources_m == pytest.approx(shot_positions_m(line))
    assert [receiver.x_m for receiver in made.receivers] == [float(i) for i in range(12)]
    # Its records shown as any profile's, by PAC's gather route.
    gather = client.get(f"/profiles/a/records/{records[1]}/gather").json()
    assert gather["source_position_m"] == 6.0
    assert gather["positions_m"] == [float(i) for i in range(12)]
    assert np.array(gather["traces"]).shape == (12, 800) and GATHER_SAMPLES >= 800
    assert gather["time_step_s"] == pytest.approx(0.002) and np.abs(gather["traces"]).max() > 0
    # Opened on the Active page: its windows computed, its run in the processing folder.
    request = {
        "profile": "a",
        "processing": processing("active", receiver_count=6, receiver_step=3),
    }
    run = _ended(client.post("/jobs/processing", json=request).json())
    assert run["state"] == "succeeded" and run["errors"] == [], run
    assert run["run"].startswith("a/") and (PROCESSING_DIR / run["run"]).is_dir()
    listed = {one["profile"]: one["record_kind"] for one in client.get("/runs").json()}
    card = client.get(f"/runs/{run['run']}").json()
    assert (card["profile"], card["record_kind"]) == ("a", listed["a"]) == ("a", "synthetic")

    (MODELING_DIR / "a" / WAVEFIELDS_FOLDER).mkdir()  # a shot's waves saved from the records
    drawing["drawing"]["regions"].insert(0, CAVITY)  # a ground that changes: a run a shot
    again = _ended(client.post("/jobs/modeling", json={"name": "a"} | drawing).json())
    assert again["state"] == "succeeded" and again["completed"] == again["total"] == 3, again
    # The records made before replaced by the new ones, their waves gone, nothing else left.
    made = described_ground(read_description(profile / DESCRIPTION_FILE))
    assert isinstance(made, DrawnGround) and made.drawing.regions[0].name == "cavity"
    assert client.get(f"/profiles/a/records/{records[2]}/gather").status_code == 200
    assert not (MODELING_DIR / "a" / WAVEFIELDS_FOLDER).exists() and _scratch() == []
    shutil.rmtree(profile)  # its records gone: its run's none
    assert client.get(f"/runs/{run['run']}").json()["record_kind"] is None


def test_no_modeling_route_or_job_writes_into_the_records_folder() -> None:
    before = _records()
    drawing = _new("a")
    assert client.post("/modeling/drawings/a/save", json=drawing).status_code == 204
    assert _upload("pulse.txt", WAVELET_TEXT).status_code == 200
    job = _ended(client.post("/jobs/modeling", json={"name": "a"} | drawing).json())
    assert job["state"] == "succeeded", job
    assert _records() == before


def test_a_stopped_making_leaves_the_records_made_before(monkeypatch: pytest.MonkeyPatch) -> None:
    began = threading.Event()
    monkeypatch.setattr(modeling, "model_line", _held(began))
    drawing = _new("a")
    # The drawing's records made before, as write_line wrote them, and a shot's waves of them.
    made = MODELING_DIR / "a" / RECORDS_FOLDER
    made.mkdir()
    (made / DESCRIPTION_FILE).write_text("the line made before", encoding="utf-8")
    (MODELING_DIR / "a" / WAVEFIELDS_FOLDER).mkdir()
    job = client.post("/jobs/modeling", json={"name": "a"} | drawing).json()
    assert began.wait(10)
    assert client.get(f"/jobs/{job['id']}").json()["state"] == "running"

    asked = client.post(f"/jobs/{job['id']}/stop").json()
    job = _ended(job)

    assert asked["state"] == "stopped" or asked["stopping"]
    assert job["state"] == "stopped" and not job["stopping"]
    assert [path.name for path in made.iterdir()] == [DESCRIPTION_FILE]
    assert (made / DESCRIPTION_FILE).read_text(encoding="utf-8") == "the line made before"
    assert (MODELING_DIR / "a" / WAVEFIELDS_FOLDER).is_dir() and _scratch() == []


def test_a_failed_making_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    workers: list[int] = []

    def failing(_: object, asked: int, **__: object) -> None:
        workers.append(asked)
        raise RuntimeError("SPECFEM2D's run grows at its end")

    monkeypatch.setattr(modeling, "model_line", failing)
    drawing = _new("a")
    for body in (drawing, drawing | {"workers": 3}):
        job = _ended(client.post("/jobs/modeling", json={"name": "a"} | body).json())
        assert job["state"] == "failed" and job["error"] == "SPECFEM2D's run grows at its end"
    # Its runs one at a time unless asked; none at all refused.
    assert workers == [1, 3]
    reply = client.post("/jobs/modeling", json={"name": "a"} | drawing | {"workers": 0})
    assert reply.status_code == 422
    assert not (MODELING_DIR / "a" / RECORDS_FOLDER).exists() and _scratch() == []


def test_a_drawing_is_never_begun_under_a_field_profiles_name(modeling_folder: Path) -> None:
    # shots, a field profile of the records folder (tests/synthetic.py's): the drawing's records
    # would be a profile of that name too.
    before = _records()

    reply = client.post("/modeling/drawings", json={"name": "shots", "start": "layers.yaml"})

    assert reply.status_code == 409 and TAKEN in reply.json()["detail"]
    assert not (modeling_folder / "shots").exists() and _records() == before


def test_a_field_profile_named_as_a_drawing_since_is_left_as_it_is_and_the_name_refused() -> None:
    drawing = _new("a")
    # A field profile named as the drawing, put in the records folder since it was begun.
    (RECORDS_DIR / "a").mkdir()
    try:
        (RECORDS_DIR / "a" / "1.dat").write_text("the user's", encoding="utf-8")

        job = _ended(client.post("/jobs/modeling", json={"name": "a"} | drawing).json())

        # The records made into the drawing's own folder, the field profile as it was; the name
        # both hold refused where the processing pages meet it, until one is renamed.
        assert job["state"] == "succeeded", job
        assert [path.name for path in (RECORDS_DIR / "a").iterdir()] == ["1.dat"]
        assert (MODELING_DIR / "a" / RECORDS_FOLDER / DESCRIPTION_FILE).is_file()
        reply = client.get("/profiles/a")
        assert reply.status_code == 404 and "rename one" in reply.json()["detail"]
    finally:
        shutil.rmtree(RECORDS_DIR / "a")


def test_a_line_asked_while_a_job_runs_waits_and_stops_before_it_starts(
    monkeypatch: pytest.MonkeyPatch, specfem_runs: list[runs.Run]
) -> None:
    began = threading.Event()
    monkeypatch.setattr(jobs, "run_compute", _held(began))
    request = {"profile": "shots", "processing": processing("active", receiver_count=6)}
    running = client.post("/jobs/processing", json=request).json()
    assert began.wait(10)

    queued = client.post("/jobs/modeling", json={"name": "a"} | _new("a")).json()

    # Queued behind the job that runs, as PAC queues its jobs: stopped before it starts.
    assert client.get(f"/jobs/{queued['id']}").json()["state"] == "queued"
    stopped = client.post(f"/jobs/{queued['id']}/stop").json()
    assert (stopped["state"], stopped["elapsed_s"]) == ("stopped", 0.0)
    client.post(f"/jobs/{running['id']}/stop")
    assert _ended(running)["state"] == "stopped"
    assert specfem_runs == [] and not (MODELING_DIR / "a" / RECORDS_FOLDER).exists()


def test_a_drawing_erased_leaves_the_list_with_its_line_its_runs_kept() -> None:
    _made(_new("a"))
    request = {"profile": "a", "processing": processing("active", receiver_count=6)}
    run = _ended(client.post("/jobs/processing", json=request).json())["run"]
    _new("b")

    erased = client.delete("/modeling/drawings/a")

    # Its folder gone (the drawing, its line's records) and its profile with it; the other drawing
    # and the file it began from kept, and its run, listed, to be erased in Processing. Erased
    # again it is none, as is a file that is no drawing: nothing erased.
    assert erased.status_code == 204
    assert not (MODELING_DIR / "a").exists()
    assert client.get("/modeling/drawings").json() == {"drawings": ["b"], "starts": ["layers.yaml"]}
    assert "a" not in [profile["name"] for profile in client.get("/profiles").json()]
    runs = [one["folder"] for profile in client.get("/runs").json() for one in profile["runs"]]
    assert run in runs and (PROCESSING_DIR / run).is_dir()
    assert client.delete("/modeling/drawings/a").status_code == 404
    assert client.delete("/modeling/drawings/layers.yaml").status_code == 404
    assert (MODELING_DIR / "layers.yaml").is_file()


def test_a_drawing_a_job_works_on_is_not_erased(monkeypatch: pytest.MonkeyPatch) -> None:
    drawing = _new("a")
    (shot, *_) = _made(drawing)
    began = threading.Event()
    monkeypatch.setattr(jobs, "run_compute", _held(began))
    request = {"profile": "shots", "processing": processing("active", receiver_count=6)}
    running = client.post("/jobs/processing", json=request).json()
    assert began.wait(10)
    # Behind it: its line made again, its records computed, a shot's waves watched.
    queued = [
        client.post("/jobs/modeling", json={"name": "a"} | drawing).json(),
        client.post("/jobs/processing", json=request | {"profile": "a"}).json(),
        client.post("/jobs/wavefield", json={"drawing": "a", "record": shot}).json(),
    ]

    refusals = []
    for job in queued:
        refusals.append(client.delete("/modeling/drawings/a"))
        client.post(f"/jobs/{job['id']}/stop")
    erased = client.delete("/modeling/drawings/a")
    client.post(f"/jobs/{running['id']}/stop")

    # Each said, until it is stopped; the job that runs computes another profile: erased beside it.
    assert [one.status_code for one in refusals] == [409, 409, 409]
    assert [one.json()["detail"] for one in refusals] == [
        f"Drawing a is in use by a job queued on it ({kind}): stop it, or let it end, then erase it."
        for kind in ("modeling", "processing", "wavefield")
    ]
    assert erased.status_code == 204 and not (MODELING_DIR / "a").exists()
    assert _ended(running)["state"] == "stopped"


@pytest.mark.usefixtures("nowhere")
def test_without_specfem2d_a_drawing_is_checked_and_saved_and_its_line_says_how_to_install_it(
    modeling_folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = client.get("/machine").json()
    assert machine["specfem2d"] is None and INSTALL in machine["specfem2d_check"]
    drawing = _new("a")

    checks = client.post("/modeling/drawings/a/checks", json=drawing).json()
    saved = client.post("/modeling/drawings/a/save", json=drawing)
    monkeypatch.setattr(shots, "simulate", runs.simulate)  # sigpipe's runs: SPECFEM2D's own
    job = _ended(client.post("/jobs/modeling", json={"name": "a"} | drawing).json())

    assert [found["name"] for found in checks] == ["grid", *MESH_CHECKS]
    assert (
        saved.status_code == 204 and (modeling_folder / "a" / SHOT_MESH_FOLDER / "shot1").is_dir()
    )
    assert job["state"] == "failed" and INSTALL in job["error"]
    assert not (MODELING_DIR / "a" / RECORDS_FOLDER).exists() and _scratch() == []


def test_the_machine_says_what_it_offers(nowhere: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A route of its own: its cores the workers' ceiling of every page's jobs, Processing's too.
    assert client.get("/modeling/machine").status_code == 404
    machine = client.get("/machine").json()
    assert machine["core_count"] == os.cpu_count()
    assert set(machine) == {"core_count", "specfem2d", "specfem2d_check"}
    assert machine["specfem2d"] is None
    assert INSTALL in machine["specfem2d_check"]
    folder = fake_programs(nowhere / "build" / "bin", TESTED | {"cuda": True})
    monkeypatch.setenv(programs.VARIABLE, str(folder))
    machine = client.get("/machine").json()
    assert machine["specfem2d"] == {
        "source": "variable",
        "folder": str(folder),
        "version": programs.SPECFEM2D_VERSION,
        "commit": programs.SPECFEM2D_COMMIT,
        "cuda": True,
        "build_name": f"{programs.SPECFEM2D_VERSION}-{programs.SPECFEM2D_COMMIT}",
    }
    assert str(folder) in machine["specfem2d_check"]
    assert "Stacey" in machine["specfem2d_check"]  # the GPU's limit, as sigpipe tells it


# The Visualization page's routes: the lines the drawings made.


def _made(drawing: dict[str, Any]) -> list[str]:
    """Drawing a's line made of `drawing` (its job ended): its records' names."""
    job = _ended(client.post("/jobs/modeling", json={"name": "a"} | drawing).json())
    assert job["state"] == "succeeded", job
    return [record["name"] for record in client.get("/profiles/a").json()["records"]]


def _watched(shot: str) -> dict[str, Any]:
    """Shot `shot` of line a watched (its job ended)."""
    reply = client.post("/jobs/wavefield", json={"drawing": "a", "record": shot})
    assert reply.status_code == 202, reply.text
    return _ended(reply.json())


def test_a_made_lines_model_is_drawn_from_its_own_files() -> None:
    drawing = _new("a")
    drawing["drawing"]["regions"].insert(0, CAVITY)
    records = _made(drawing)
    # The drawing edited and saved since: the line is still the one made.
    edited = copy.deepcopy(drawing)
    del edited["drawing"]["regions"][0]
    assert client.post("/modeling/drawings/a/save", json=edited).status_code == 204

    reply = client.get("/modeling/lines/a/model")

    assert reply.status_code == 200, reply.text
    model = reply.json()
    assert model["drawing"] == Drawing.model_validate(drawing["drawing"]).model_dump(mode="json")
    # No region a soil: none named, no soil in the legend.
    assert model["soil_names"] == [None] * 4 and model["soil_colors"] == {}
    description, _ = read_line_files(MODELING_DIR / "a" / RECORDS_FOLDER)
    ground = described_ground(description)
    assert isinstance(ground, DrawnGround)
    names = ("shear_velocity_picture", "compressional_velocity_picture", "density_picture")
    pictures = ground_pictures(ground)
    assert [model[name] for name in names] == [
        None if one is None else one.model_dump(mode="json") for one in pictures
    ]
    shear, compressional, density = (model[name] for name in names)
    assert (shear["min_shear_velocity_m_per_s"], shear["max_shear_velocity_m_per_s"]) == (100, 450)
    assert (
        compressional["min_compressional_velocity_m_per_s"],
        compressional["max_compressional_velocity_m_per_s"],
    ) == (200, 900)
    assert (density["min_density_kg_per_m3"], density["max_density_kg_per_m3"]) == (1_700, 2_000)
    ring = np.array(model["curves_m"][0])
    np.testing.assert_allclose(np.hypot(*(ring - (5.0, 1.5)).T), 1.0)
    assert len(model["curves_m"]) == 4
    assert model["surface_curve_m"] is None and model["water_table_curve_m"] is None
    assert model["receiver_positions_m"] == [float(i) for i in range(12)]
    assert model["receiver_depths_m"] == [0.0] * 12
    assert model["shot_positions_m"] == list(shot_positions_m(LINE))
    assert model["shot_depths_m"] == [0.0] * 3 and model["shot_records"] == records
    # The shot at x = 6 stands on the receiver there: its record left that receiver out, as the
    # line's drawn shots say; the end shots, off the receivers, none.
    assert model["shot_left_out_receiver_indices"] == [[], [6], []]


def test_a_soil_lines_model_holds_its_soils_and_its_water_table() -> None:
    drawing = _new("a")
    # A soil drawing's line: a sand on top, a soil of its own properties under it, the water table
    # in the sand.
    own = {**SAND, "soil": SOILS[SoilType.LOAM].model_dump(mode="json")}
    drawing["drawing"]["regions"][0]["material"] = SAND
    drawing["drawing"]["regions"][1]["material"] = own
    drawing["drawing"]["water_table"] = {"points_m": [[0.0, 1.0]], "smooth": True}
    _made(drawing)

    model = client.get("/modeling/lines/a/model").json()

    assert model["drawing"]["regions"][0]["material"] == SAND
    curve = np.array(model["water_table_curve_m"])
    assert (
        curve[0].tolist() == [drawing["drawing"]["span_m"][0], 1.0] and (curve[:, 1] == 1.0).all()
    )
    # Its soils as sigpipe names them (None: a region of no soil), and their legend as it colours
    # them: a type's colour, then one of its own properties' in turn.
    soils = [soil_name(SoilType.SAND), soil_name(SOILS[SoilType.LOAM])]
    assert model["soil_names"] == [*soils, None]
    assert list(model["soil_colors"].items()) == list(soil_colors(soils).items())
    # Its grid painted by the soils' rock physics under the water table, as the line's files say.
    description, _ = read_line_files(MODELING_DIR / "a" / RECORDS_FOLDER)
    ground = described_ground(description)
    assert isinstance(ground, DrawnGround)
    shear, compressional, density = ground_pictures(ground)
    assert density is not None and (
        model["shear_velocity_picture"],
        model["compressional_velocity_picture"],
        model["density_picture"],
    ) == (
        shear.model_dump(mode="json"),
        compressional.model_dump(mode="json"),
        density.model_dump(mode="json"),
    )


def test_a_made_lines_meshes_are_listed_and_served_as_written(modeling_folder: Path) -> None:
    drawing = _new("a")
    _made(drawing)
    meshes = MODELING_DIR / "a" / RECORDS_FOLDER / MESH_FOLDER

    # One ground all along the line: one run makes its three shots.
    assert client.get("/modeling/lines/a/meshes").json() == ["all_shots"]
    picture = client.get("/modeling/lines/a/meshes/all_shots.png")
    assert picture.status_code == 200 and picture.headers["content-type"] == "image/png"
    assert picture.content == (meshes / "all_shots.png").read_bytes()
    gmsh = client.get("/modeling/lines/a/meshes/all_shots.msh")
    assert gmsh.status_code == 200 and gmsh.content == (meshes / "all_shots.msh").read_bytes()
    assert gmsh.headers["content-disposition"] == 'attachment; filename="all_shots.msh"'

    # A ground that changes: a run a shot.
    drawing["drawing"]["regions"].insert(0, CAVITY)
    _made(drawing)
    assert client.get("/modeling/lines/a/meshes").json() == ["shot1", "shot2", "shot3"]

    # A mesh's files alone, none outside the line's folder, no name but one of the folder's own.
    (meshes / "notes.txt").write_text("the user's", encoding="utf-8")
    (meshes / "outside.png").symlink_to(modeling_folder / "layers.yaml")
    assert client.get("/modeling/lines/a/meshes").json() == ["shot1", "shot2", "shot3"]
    for file in ("notes.txt", "outside.png", "all_shots.png"):
        assert client.get(f"/modeling/lines/a/meshes/{file}").status_code == 404, file
    assert client.get("/modeling/lines/a/meshes/.shot1.png").status_code == 422

    # As a person counts them, by shot and then by depth (write_line's names): numbers as numbers.
    for name in ("shots_10_m_down", "shots_2.5_m_down"):
        shutil.copy(meshes / "shot1.png", meshes / f"{name}.png")
    assert client.get("/modeling/lines/a/meshes").json() == [
        *("shot1", "shot2", "shot3"),
        *("shots_2.5_m_down", "shots_10_m_down"),
    ]


def test_a_shots_waves_are_watched_by_a_job_and_played_frame_by_frame(
    specfem_frames: list[runs.Run],
) -> None:
    drawing = _new("a")
    drawing["drawing"]["surface"] = {"points_m": [[0.0, 1.0], [11.0, 0.5]]}  # air above it
    shot = _made(drawing)[1]
    assert client.get("/modeling/lines/a/wavefields").json() == []

    reply = client.post("/jobs/wavefield", json={"drawing": "a", "record": shot})

    assert reply.status_code == 202, reply.text
    assert (reply.json()["kind"], reply.json()["target"]) == ("wavefield", f"a/{shot}")
    job = _ended(reply.json())
    assert job["state"] == "succeeded" and len(specfem_frames) == 1, job
    # Its view kept with the line, whole: alone in its shot's folder.
    path = view_file(MODELING_DIR / "a", shot)
    assert path.parent.parent == MODELING_DIR / "a" / WAVEFIELDS_FOLDER
    assert [one.name for one in path.parent.iterdir()] == [VIEW_FILE]
    view = Wavefield.load(path)
    assert client.get("/modeling/lines/a/wavefields").json() == [shot]
    # Its grid and times, then one frame at a time, null above the surface.
    assert client.get(f"/modeling/lines/a/wavefields/{shot}").json() == {
        "positions_m": view.positions_m.tolist(),
        "elevations_m": view.elevations_m.tolist(),
        "times_s": view.times_s.tolist(),
        "frame_count": VIEW_FRAME_COUNT,
    }
    frame = client.get(f"/modeling/lines/a/wavefields/{shot}/frames/7").json()
    assert frame["time_s"] == view.times_s[7]
    for name in ("vertical_amplitudes", "horizontal_amplitudes"):
        amplitudes = np.array(frame[name], dtype=float)  # null: NaN
        np.testing.assert_array_equal(amplitudes, getattr(view, name)[7])
    vertical = np.array(frame["vertical_amplitudes"], dtype=float)
    assert None in frame["vertical_amplitudes"][0] and np.nanmax(np.abs(vertical)) > 0  # a ring
    for outside in (-1, VIEW_FRAME_COUNT):
        reply = client.get(f"/modeling/lines/a/wavefields/{shot}/frames/{outside}")
        assert reply.status_code == 404, outside

    # Watched again on this request alone: run again, its view in place of the one before.
    assert _watched(shot)["state"] == "succeeded" and len(specfem_frames) == 2
    assert [one.name for one in path.parent.iterdir()] == [VIEW_FILE]


@pytest.mark.usefixtures("specfem_frames")
def test_a_stopped_watch_leaves_the_waves_watched_before(monkeypatch: pytest.MonkeyPatch) -> None:
    first, second, _ = _made(_new("a"))
    assert _watched(first)["state"] == "succeeded"
    kept = view_file(MODELING_DIR / "a", first).read_bytes()
    began = threading.Event()
    monkeypatch.setattr(wavefields, "simulate_frames", _held(began))

    for shot in (first, second):
        began.clear()
        job = client.post("/jobs/wavefield", json={"drawing": "a", "record": shot}).json()
        assert began.wait(10)
        client.post(f"/jobs/{job['id']}/stop")
        assert _ended(job)["state"] == "stopped", shot

    assert view_file(MODELING_DIR / "a", first).read_bytes() == kept
    assert [one.name for one in (MODELING_DIR / "a" / WAVEFIELDS_FOLDER).iterdir()] == [
        Path(first).stem
    ]
    assert client.get("/modeling/lines/a/wavefields").json() == [first]


@pytest.mark.usefixtures("specfem_frames")
def test_the_waves_watched_go_with_the_records_made_again() -> None:
    drawing = _new("a")
    shot = _made(drawing)[0]
    assert _watched(shot)["state"] == "succeeded"

    _made(drawing)

    assert not (MODELING_DIR / "a" / WAVEFIELDS_FOLDER).exists() and _scratch() == []
    assert client.get("/modeling/lines/a/wavefields").json() == []
    assert client.get(f"/modeling/lines/a/wavefields/{shot}").status_code == 404


def test_a_line_a_shot_or_waves_that_are_not_there_are_404() -> None:
    drawing = _new("a")  # begun, its line not made
    routes = ("model", "meshes", "meshes/all_shots.png", "wavefields", "wavefields/1.mseed")
    for line in ("a", "nowhere"):
        for route in (*routes, "wavefields/1.mseed/frames/0"):
            assert client.get(f"/modeling/lines/{line}/{route}").status_code == 404, (line, route)
        watched = {"drawing": line, "record": "1.mseed"}
        assert client.post("/jobs/wavefield", json=watched).status_code == 404
    shot = _made(drawing)[0]
    # No shot of the line's, even one named as a record but for its suffix.
    for other in ("9.mseed", f"{Path(shot).stem}.other"):
        watched = {"drawing": "a", "record": other}
        assert client.post("/jobs/wavefield", json=watched).status_code == 404, other
        assert client.get(f"/modeling/lines/a/wavefields/{other}").status_code == 404, other
    # Its waves not watched.
    for route in (f"wavefields/{shot}", f"wavefields/{shot}/frames/0"):
        assert client.get(f"/modeling/lines/a/{route}").status_code == 404, route
    # A name not of its folder's own refused, and a line whose ground is no drawing.
    assert client.get("/modeling/lines/.a/model").status_code == 422
    save_yaml(LINE, MODELING_DIR / "a" / RECORDS_FOLDER / DESCRIPTION_FILE)
    reply = client.get("/modeling/lines/a/model")
    assert reply.status_code == 422 and "not a drawing" in reply.json()["detail"]


NUMBER = {"type": "number"}


@pytest.mark.parametrize(
    ("model", "field", "dimension_count", "item"),
    [
        ("LineModel", "curves_m", 3, NUMBER),
        ("LineModel", "surface_curve_m", 2, NUMBER),
        ("Preview", "water_table_curve_m", 2, NUMBER),
        ("ShotDomain", "half_space_top_m", 2, NUMBER),
        # Null above the surface, as the frame says it.
        ("WavefieldFrame", "vertical_amplitudes", 2, {"type": ["number", "null"]}),
        ("WavefieldFrame", "horizontal_amplitudes", 2, {"type": ["number", "null"]}),
    ],
)
def test_each_array_the_page_reads_says_its_dimensions(
    model: str, field: str, dimension_count: int, item: dict[str, Any]
) -> None:
    # The page's types are generated from the API's schema: an array of points (x, depth) or a
    # frame's grid a list nested once a dimension, as sigpipe's array_schema says it.
    schema = app.openapi()["components"]["schemas"][model]["properties"][field]
    schema = next(one for one in schema.get("anyOf", [schema]) if one.get("type") != "null")
    found = 0
    while schema.get("type") == "array":
        found += 1
        schema = schema["items"]
    assert (found, schema) == (dimension_count, item)
