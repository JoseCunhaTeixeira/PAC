"""The Modeling app's routes on the modeling folder. The Drawing page's (pac.api.routers.modeling):
drawings begun blank or from one of its files (none outside it), opened again and erased (never
while a job works on one); the page's drawing previewed (its interfaces as drawn and as one sees
them, its grid painted by sigpipe and pictured), checked (its grid's checks and its shot's mesh's)
and saved; its source's wavelet plotted, its file kept beside the drawing; its chosen shot's domain
and mesh, which wait for its profile's receivers and a shot; every file a request names read inside
the modeling folder alone; its records modeled by a PAC job (queued behind the others, its progress
told, stopped, failing with its reason) into its folder, a synthetic profile that PAC's pages read
and compute as any, nothing written into the records folder, no drawing begun under a field
profile's name; the machine, SPECFEM2D missing too; and the soils. The Visualization page's
(pac.api.routers.modeled_profiles): a modeled profile's model from its own files (an elastic and a
soil drawing's), each shot's run listed and its mesh served (none outside its folder), its runs'
waves kept at its modeling and each shot's played from its run's frame by frame (replaced with the
records modeled again), a profile modeled before PAC kept them given a shot's by its run modeled
again by a PAC job (stopped, leaving what was kept), and what is not there 404. SPECFEM2D's
seismograms and dumps are the stub's (specfem_runs)."""

import copy
import json
import os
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
from paco.jobs import JOBS, Job
from paco.settings import default_workers
from sigpipe.algorithms.forward.waveform.fullwave import programs, runs, shots
from sigpipe.algorithms.forward.waveform.fullwave.checks import shot_mesh, shots_text
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.algorithms.grounds.drawing.interfaces import axes
from sigpipe.algorithms.grounds.drawing.picture import background_cells, background_ground, painted
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.applications.profile.modeling import (
    DESCRIPTION_FILE,
    DRAWN_FILE,
    MESH_FOLDER,
    MODEL_FOLDER,
    ChangingGround,
    ColumnGround,
    ProfileDescription,
    Receivers,
    Recording,
    Shots,
    ShotSource,
    described_ground,
    model_profile,
    read_description,
    read_profile_files,
    receiver_depths_m,
    receiver_positions_m,
    shot_depths_m,
    shot_positions_m,
    write_modeled_profile,
)
from sigpipe.figures.style import soil_colors
from sigpipe.objects.acquisition.profile import Profile
from sigpipe.objects.coordinate import POSITION_MARGIN_M, Coordinate
from sigpipe.objects.forward.mesh import MeshedRun, center_values
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import (
    BandWavelet,
    FileWavelet,
    Klauder,
    Ormsby,
    Ricker,
    Sinusoid,
)
from sigpipe.objects.grounds.drawing import Drawing, DrawnGround
from sigpipe.objects.grounds.ground import GridFile, LateralChange, ProfileGround
from sigpipe.objects.grounds.petro_model import SOILS, SoilType, soil_name
from sigpipe.objects.model import save_yaml
from sigpipe.objects.records.stream import time_margin_s
from sigpipe.running.tasks import check

from pac.api import jobs
from pac.api.main import app
from pac.api.routers import modeling as modeling_routes
from pac.api.routers.modeling import list_drawings
from pac.io.drawings import (
    DRAWING_FILE,
    RECORDS_FOLDER,
    SHOT_MESH_FOLDER,
    SHOT_RUNS_FILE,
    WAVEFIELDS_FOLDER,
    run_waves_file,
    saved_bytes,
)
from pac.io.paths import MODELING_DIR, PROCESSING_DIR, RECORDS_DIR
from pac.models import modeling as pac_modeling
from pac.models.modeling import KeptWaves
from pac.presets import new_profile
from pac.runners import modeling
from pac.views import (
    GATHER_SAMPLES,
    VIEW_FRAME_COUNT,
    drawn_pictures,
    ground_interfaces,
    ground_pictures,
    mesh_lines,
    shown_grid,
)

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
# A small profile: twelve receivers a metre apart, three shots (the ends and one at x = 6).
PROFILE = new_profile().replace(
    ground=ColumnGround(column=LAYERS),
    receivers=Receivers(count=12, spacing_m=1.0),
    shots=Shots(every=6),
    record=Recording(duration_s=0.5, sampling_frequency_hz=500.0, quantity="displacement"),
    seed=2,
)
# PROFILE spun about each shot (axisymmetric): sigpipe's by code alone, PAC's pages refusing it.
SPUN = PROFILE.replace(specfem2d=PROFILE.specfem2d.replace(geometry="axisymmetric"))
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
# The preview's views of a drawing's values: each view, its picture's field, its values' field,
# and the painted cells' row it pictures.
VIEWS = (
    ("shear_velocity", "shear_velocity_picture", "shear_velocities_m_per_s", 0),
    (
        "compressional_velocity",
        "compressional_velocity_picture",
        "compressional_velocities_m_per_s",
        1,
    ),
    ("density", "density_picture", "densities_kg_per_m3", 2),
)
# What sigpipe says where SPECFEM2D is found nowhere: how to install it.
INSTALL = "python -m sigpipe.specfem2d install"
# What the route says of a profile of the user's named as the drawing.
TAKEN = "the drawing's records would take its name"
# What the routes say of a file named outside the modeling folder.
OUTSIDE = "is outside the modeling folder. A drawing can only use files inside it."


@pytest.fixture(autouse=True)
def start(modeling_folder: Path) -> Path:
    """A profile's file in the modeling folder to begin a drawing from: layers.yaml (PROFILE)."""
    modeling_folder.mkdir()
    save_yaml(PROFILE, modeling_folder / "layers.yaml")
    return modeling_folder / "layers.yaml"


def _new(name: str, start: str | None = "layers.yaml") -> dict[str, Any]:
    reply = client.post("/modeling/drawings", json={"name": name, "start": start})
    assert reply.status_code == 201, reply.text
    return reply.json()


def _over_a_low_grid(drawing: dict[str, Any], modeling_folder: Path) -> dict[str, Any]:
    """`drawing` (the page's) over a grid of the modeling folder whose ground lies 1 m under the
    drawing's top (low.hdf5): the cells above it hold nothing."""
    low = LAYERS.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=-1.0))
    ground_grid(low, np.arange(-30.0, 31.0), 0.25, 20.0).save(modeling_folder / "low.hdf5")
    background = {"kind": "grid", "path": "../low.hdf5"}
    over = drawing["drawing"] | {"background": background, "interfaces": [], "layers": []}
    return drawing | {"drawing": over}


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
    """What a modeling left hidden in drawing a's folder (its scratch folder)."""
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
    # A blank drawing: one half-space, its profile placing nothing yet, so no mesh saved.
    assert [layer["name"] for layer in blank["drawing"]["layers"]] == ["half-space"]
    assert blank["drawing"]["interfaces"] == [] and blank["profile"]["receivers"] is None
    written = {p.name for p in (modeling_folder / "blank").iterdir()}
    assert written == {DRAWING_FILE, DESCRIPTION_FILE}
    # A layered one: the column's bases its interfaces.
    names = [layer["name"] for layer in layers["drawing"]["layers"]]
    assert names == ["layer 1", "layer 2", "half-space"]
    depths_m = [
        [depth_m for _, depth_m in one["points_m"]] for one in layers["drawing"]["interfaces"]
    ]
    assert depths_m == [[2.0, 2.0], [5.5, 5.5]]
    assert layers["profile"]["receivers"]["count"] == 12 and layers["shot"] == 0
    assert layers["profile"]["ground"] == {"kind": "drawing", "path": DRAWING_FILE}
    written = {p.name for p in (modeling_folder / "layered").iterdir()}
    assert written == {DRAWING_FILE, DESCRIPTION_FILE, SHOT_MESH_FOLDER}  # the drawing, no grid
    listed = {"drawings": ["blank", "layered"], "starts": ["layers.yaml"]}
    assert client.get("/modeling/drawings").json() == listed
    assert client.get("/modeling/drawings/layered").json() == layers


def test_a_drawing_takes_its_name_once_whole(
    modeling_folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Made aside and renamed in whole: while its shot is meshed (some seconds on a long profile), no
    # folder holds its name and none is listed, so a server stopped then leaves the name free.
    seen: list[tuple[bool, tuple[str, ...]]] = []

    def watched(folder: Path, drawn: Drawing, profile: ProfileDescription, shot: int) -> None:
        saved(folder, drawn, profile, shot)
        seen.append(((modeling_folder / "a").exists(), list_drawings().drawings))

    saved = modeling_routes.save
    monkeypatch.setattr(modeling_routes, "save", watched)
    _new("a")
    assert seen == [(False, ())]
    assert client.get("/modeling/drawings").json()["drawings"] == ["a"]
    assert sorted(entry.name for entry in modeling_folder.iterdir()) == ["a", "layers.yaml"]
    # Open to whom any folder made here is (not a temporary folder's owner alone).
    (modeling_folder / "plain").mkdir()
    modes = {folder: (modeling_folder / folder).stat().st_mode & 0o777 for folder in ("a", "plain")}
    assert modes["a"] == modes["plain"]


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
    # A profile's file outside the folder, named up out of it, by its own path or by a link in the
    # folder; and a file that is not there.
    elsewhere = tmp_path / "elsewhere.yaml"
    save_yaml(PROFILE, elsewhere)
    (modeling_folder / "link.yaml").symlink_to(elsewhere)
    for start in (
        str(elsewhere.relative_to(modeling_folder, walk_up=True)),
        str(elsewhere),
        "link.yaml",
        "missing.yaml",
    ):
        reply = client.post("/modeling/drawings", json={"name": "b", "start": start})
        assert reply.status_code == 422, start
        assert "is not a file in the modeling folder" in reply.json()["detail"], start
    assert not (modeling_folder / "b").exists()


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


@pytest.mark.parametrize("named", ["absolute", "up"])
def test_a_drawing_names_files_of_the_modeling_folder_alone(
    modeling_folder: Path, tmp_path: Path, named: str
) -> None:
    # A wavelet's file and a grid outside the modeling folder, named by their own path or up out
    # of it, by the page's drawing (its background, its profile's ground or wavelet) or as a wavelet
    # to plot: every route that reads or saves them refuses them (the page reaches PAC over the
    # network), the drawing left as it was saved and no profile modeled; in the modeling folder, up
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
    over_grid = drawing["drawing"] | {"background": grid, "interfaces": [], "layers": []}
    for edited, path in (
        (drawing | {"drawing": over_grid}, grid["path"]),
        (drawing | {"profile": drawing["profile"] | {"ground": grid}}, grid["path"]),
        (
            drawing | {"profile": drawing["profile"] | {"source": {"wavelet": wavelet}}},
            wavelet["path"],
        ),
    ):
        for route in ("preview", "domain", "mesh", "save"):
            reply = client.post(f"/modeling/drawings/a/{route}", json=edited)
            assert reply.status_code == 422, (route, edited)
            assert reply.json()["detail"] == f"{path} {OUTSIDE}"
        for job in ("modeling", "check"):
            reply = client.post(f"/jobs/{job}", json={"name": "a"} | edited)
            assert reply.status_code == 422 and reply.json()["detail"] == f"{path} {OUTSIDE}", job
    reply = client.post("/modeling/drawings/a/wavelet", json={"wavelet": wavelet})
    assert reply.status_code == 422 and reply.json()["detail"] == f"{wavelet['path']} {OUTSIDE}"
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
def test_a_drawing_is_never_begun_from_a_profile_naming_files_outside_the_folder(
    modeling_folder: Path, tmp_path: Path, named: str
) -> None:
    # A profile's file of the modeling folder, its ground a grid outside it or its wavelet a file
    # outside it, each named by its own path or up out of the folder.
    (tmp_path / "pulse.txt").write_text(WAVELET_TEXT, encoding="utf-8")
    ground_grid(LAYERS, np.arange(-30.0, 31.0), 0.5, 20.0).save(tmp_path / "ground.hdf5")

    def outside(name: str) -> Path:
        file = tmp_path / name
        return file if named == "absolute" else file.relative_to(modeling_folder, walk_up=True)

    for profile in (
        PROFILE.replace(ground=GridFile(path=outside("ground.hdf5"))),
        PROFILE.replace(source=ShotSource(wavelet=FileWavelet(path=outside("pulse.txt")))),
    ):
        save_yaml(profile, modeling_folder / "outside.yaml")
        reply = client.post("/modeling/drawings", json={"name": "b", "start": "outside.yaml"})
        assert reply.status_code == 422 and OUTSIDE in reply.json()["detail"], profile
        assert not (modeling_folder / "b").exists()


def test_a_drawing_too_big_to_paint_is_refused_before_any_route_paints_it(
    modeling_folder: Path,
) -> None:
    # A model 1000 km deep, as a mistyped depth gives it: 400 million cells, never painted.
    drawing = _new("a")
    drawing["drawing"]["depth_m"] = 1_000_000.0
    for route in ("preview", "domain"):
        reply = client.post(f"/modeling/drawings/a/{route}", json=drawing)
        assert reply.status_code == 422, (route, reply.text)
        assert "Too big to draw" in reply.text and "Make the model smaller" in reply.text
    # Its file edited so: opened, refused in the same words.
    file = modeling_folder / "a" / DRAWING_FILE
    saved = json.loads(file.read_text(encoding="utf-8"))
    file.write_text(json.dumps({**saved, "depth_m": 1_000_000.0}), encoding="utf-8")
    reply = client.get("/modeling/drawings/a")
    assert reply.status_code == 422 and reply.json()["detail"].startswith("Too big to draw: ")


def test_a_drawing_s_cells_are_counted_without_building_its_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A depth of 1e12 m: its axes would take terabytes; counted, refused at once.
    drawing = _new("a")
    drawing["drawing"]["depth_m"] = 1e12

    def built(*_: object) -> None:
        raise AssertionError("the grid's axes built")

    monkeypatch.setattr(pac_modeling, "axes", built, raising=False)  # were it imported again

    reply = client.post("/modeling/drawings/a/preview", json=drawing)

    assert reply.status_code == 422 and "Too big to draw" in reply.text


def test_the_preview_answers_the_visible_pieces(modeling_folder: Path) -> None:
    drawing = _new("a")
    drawing["drawing"]["shapes"].append(CAVITY)
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    assert reply.status_code == 200, reply.text
    preview = reply.json()
    drawn = Drawing.model_validate(drawing["drawing"])
    start_m, end_m = drawn.span_m
    # The interfaces and the cavity as drawn, whole.
    assert [interface[0] for interface in preview["drawn_interfaces_m"]] == [
        [start_m, 2.0],
        [start_m, 5.5],
    ]
    ring = np.array(preview["drawn_shapes_m"][0])
    np.testing.assert_allclose(np.hypot(*(ring - (5.0, 1.5)).T), 1.0)
    # As one sees them: the first interface on each side of the cavity, which hides it, the
    # second whole, the cavity's outline closed.
    (left, right), (deeper,) = preview["interface_pieces_m"]
    assert (left[0], right[-1], deeper[0], deeper[-1]) == (
        [start_m, 2.0],
        [end_m, 2.0],
        [start_m, 5.5],
        [end_m, 5.5],
    )
    crossing_m = np.sqrt(1.0 - 0.5**2)
    np.testing.assert_allclose(
        [left[-1][0], right[0][0]], [5.0 - crossing_m, 5.0 + crossing_m], atol=0.01
    )
    ((first, *_, last),) = preview["shape_pieces_m"][0]
    assert first == last
    assert preview["receiver_positions_m"] == [float(i) for i in range(12)]
    assert (
        preview["shot_positions_m"] == list(shot_positions_m(PROFILE)) and preview["empty"] is None
    )
    under = background_cells(drawn, background_ground(drawn, modeling_folder / "a"))
    grid = preview["shear_velocity_picture"]
    shear, _, _ = drawn_pictures(drawn, painted(drawn, under), "soils")
    assert shear is not None and grid == shear.model_dump(mode="json")
    positions_m, elevations_m = axes(drawn)
    across_m, down_m = drawn.cell_m
    assert (grid["start_m"], grid["end_m"]) == (
        positions_m[0] - across_m / 2,
        positions_m[-1] + across_m / 2,
    )
    assert grid["depth_m"] == elevations_m.size * down_m
    assert (grid["min_shear_velocity_m_per_s"], grid["max_shear_velocity_m_per_s"]) == (100, 450)

    assert preview["drawn_surface_m"] is None and preview["drawn_water_table_m"] is None
    drawing["drawing"]["surface"] = {"points_m": [[0.0, 1.0], [11.0, 0.5]]}
    preview = client.post("/modeling/drawings/a/preview", json=drawing).json()
    assert preview["drawn_surface_m"][0] == [start_m, 1.0]
    assert preview["drawn_surface_m"][-1][1] == 0.5

    # Over a background lying under the drawing's top: the cells above it hold nothing, said.
    del drawing["drawing"]["surface"]
    over = _over_a_low_grid(drawing, modeling_folder)
    preview = client.post("/modeling/drawings/a/preview", json=over).json()
    assert "grid cells have no ground" in preview["empty"]
    assert preview["interface_pieces_m"] == [] and len(preview["shape_pieces_m"]) == 1


def test_a_water_table_is_drawn_over_soils_only() -> None:
    drawing = _new("a")
    drawing["drawing"]["water_table"] = {"points_m": [[0.0, 2.5]], "smooth": True}
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    assert reply.status_code == 422 and "The water table is only for soils" in reply.text

    drawing["drawing"]["layers"][0]["material"] = SAND
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    assert reply.status_code == 200, reply.text
    table = np.array(reply.json()["drawn_water_table_m"])
    assert (
        table[0].tolist() == [drawing["drawing"]["span_m"][0], 2.5] and (table[:, 1] == 2.5).all()
    )


def test_soils_without_a_water_table_are_drawn_named_and_coloured_waiting_for_it() -> None:
    # A drawing still being drawn: previewed, its soils' cells empty (their velocities not known
    # yet), each soil named and coloured as sigpipe names and colours it; what needs the soils'
    # velocities refused, saying to draw the water table.
    drawing = _new("a")
    drawing["drawing"]["layers"][0]["material"] = SAND
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    assert reply.status_code == 200, reply.text
    preview = reply.json()
    waiting = (
        "The drawing has no water table, but soils (layer 1) get their velocities from it. Draw "
        "a water table."
    )
    assert preview["empty"] == waiting
    assert preview["soil_names"] == {"layer 1": "sand"}
    assert list(preview["soil_colors"].items()) == list(soil_colors(["sand"]).items())
    grid = preview["shear_velocity_picture"]
    values = np.array(grid["shear_velocities_m_per_s"], dtype=float)  # null: NaN
    down_m = Drawing.model_validate(drawing["drawing"]).cell_m[1]
    sand = (np.arange(values.shape[0]) + 0.5) * down_m < 2.0  # the rows over the first interface
    assert np.isnan(values[sand]).all() and not np.isnan(values[~sand]).any()
    assert (grid["min_shear_velocity_m_per_s"], grid["max_shear_velocity_m_per_s"]) == (250, 450)
    reply = client.post("/jobs/check", json={"name": "a"} | drawing)
    assert reply.status_code == 422 and reply.json()["detail"] == waiting, reply.text
    for route in ("domain", "mesh", "save"):
        reply = client.post(f"/modeling/drawings/a/{route}", json=drawing)
        assert reply.status_code == 422 and reply.json()["detail"] == waiting, (route, reply.text)
    # Its water table drawn: nothing empty; the picture's Vs still the elastic parts' alone, the
    # page showing the soil by its type.
    drawing["drawing"]["water_table"] = {"points_m": [[0.0, 1.0]], "smooth": True}
    preview = client.post("/modeling/drawings/a/preview", json=drawing).json()
    assert preview["empty"] is None and preview["soil_names"] == {"layer 1": "sand"}
    grid = preview["shear_velocity_picture"]
    values = np.array(grid["shear_velocities_m_per_s"], dtype=float)
    assert np.isnan(values[sand]).all() and not np.isnan(values[~sand]).any()
    assert (grid["min_shear_velocity_m_per_s"], grid["max_shear_velocity_m_per_s"]) == (250, 450)
    # An elastic drawing names no soil.
    elastic = client.post("/modeling/drawings/a/preview", json=_new("b")).json()
    assert elastic["soil_names"] == {} == elastic["soil_colors"]


def test_the_preview_pictures_the_view_shown(modeling_folder: Path) -> None:
    # The soils' view (the page's first where it has soils) the Vs without the soils' cells; each
    # other view its one picture, every cell's value, the soils' too once their water table is
    # drawn: one picture an answer.
    drawing = _new("a")
    drawing["drawing"]["layers"][0]["material"] = SAND
    drawing["drawing"]["water_table"] = {"points_m": [[0.0, 2.5]], "smooth": True}
    drawn = Drawing.model_validate(drawing["drawing"])
    cells = painted(drawn, background_cells(drawn, background_ground(drawn, modeling_folder / "a")))
    soils = client.post("/modeling/drawings/a/preview", json=drawing).json()
    assert soils["shown"] == "soils"
    assert [name for _, name, _, _ in VIEWS if soils[name] is not None] == [
        "shear_velocity_picture"
    ]
    shears = np.array(soils["shear_velocity_picture"]["shear_velocities_m_per_s"], dtype=float)
    masked = np.isnan(shears) & np.isfinite(cells[0].T)
    assert masked.any()  # the soil's cells, left out of the soils' view
    for shown, field, values_field, row in VIEWS:
        preview = client.post(
            "/modeling/drawings/a/preview", params={"shown": shown}, json=drawing
        ).json()
        assert preview["shown"] == shown
        assert [name for _, name, _, _ in VIEWS if preview[name] is not None] == [field]
        values = np.array(preview[field][values_field], dtype=float)
        np.testing.assert_allclose(values, cells[row].T, equal_nan=True)  # the soil's cells too
        assert np.isfinite(values[masked]).all()
    # Soils with no water table yet: no value in any view.
    drawing["drawing"]["water_table"] = None
    for shown, field, values_field, _ in VIEWS:
        reply = client.post("/modeling/drawings/a/preview", params={"shown": shown}, json=drawing)
        assert reply.status_code == 200, reply.text
        values = np.array(reply.json()[field][values_field], dtype=float)
        assert np.isnan(values[masked]).all()


def test_a_soil_under_anything_elastic_is_refused_with_where_it_lies(modeling_folder: Path) -> None:
    drawing = _new("a")
    drawn = drawing["drawing"]
    rock = drawn["layers"][-1]["material"]
    drawn["layers"][-1]["material"] = SAND  # under the two elastic layers
    drawn["water_table"] = {"points_m": [[0.0, 2.5]], "smooth": True}
    before = (modeling_folder / "a" / DRAWING_FILE).read_bytes()
    for route in ("preview", "save"):
        reply = client.post(f"/modeling/drawings/a/{route}", json=drawing)
        assert reply.status_code == 422, (route, reply.text)
        assert "Soils must lie on top, elastic below" in reply.json()["detail"], route
    assert (
        modeling_folder / "a" / DRAWING_FILE
    ).read_bytes() == before  # a refused save writes nothing

    # Soils on top, elastic below: the table in the soils, or under them, in the rock, dry.
    *over, under = drawn["layers"]
    drawn["layers"] = [*(layer | {"material": SAND} for layer in over), under | {"material": rock}]
    for depth_m, in_soils in ((2.5, True), (6.0, False)):
        drawn["water_table"] = {"points_m": [[0.0, depth_m]], "smooth": True}
        reply = client.post("/modeling/drawings/a/preview", json=drawing)
        assert reply.status_code == 200, reply.text
        assert [piece["in_soils"] for piece in reply.json()["water_table_pieces"]] == [in_soils]


def test_receivers_and_shots_stand_on_the_surface_in_pac(modeling_folder: Path) -> None:
    # PAC places them on the surface (sigpipe at any depth): a profile giving them depths, even of
    # 0, is refused at the profile on every route the page sends it to, the drawing left as saved
    # and no profile modeled; a drawing whose saved profile gives depths (written by code) opens
    # refused.
    drawing, started = _new("a"), [job["id"] for job in client.get("/jobs").json()]
    saved = _files(modeling_folder / "a")
    profile = drawing["profile"]
    by_hand = {"every": None, "between": False, "end_spacing_count": None, "times_s": None}
    for edited in (
        drawing
        | {
            "profile": profile
            | {"receivers": profile["receivers"] | {"depths_m": [0.0] * 11 + [1.5]}}
        },
        drawing
        | {
            "profile": profile
            | {"shots": by_hand | {"positions_m": [-1.0, 6.0], "depths_m": [0.0] * 2}}
        },
    ):
        for route in ("preview", "domain", "mesh", "save"):
            reply = client.post(f"/modeling/drawings/a/{route}", json=edited)
            assert reply.status_code == 422, (route, reply.text)
            assert [error["loc"] for error in reply.json()["detail"]] == [["body", "profile"]]
            assert "on the surface" in reply.text
        for job in ("modeling", "check"):
            reply = client.post(f"/jobs/{job}", json={"name": "a"} | edited)
            assert reply.status_code == 422 and "on the surface" in reply.text, job
    assert _files(modeling_folder / "a") == saved
    assert [job["id"] for job in client.get("/jobs").json()] == started

    description = modeling_folder / "a" / DESCRIPTION_FILE
    given = yaml.safe_load(description.read_text(encoding="utf-8"))
    given["shots"] = by_hand | {"positions_m": [-1.0, 6.0], "depths_m": [0.0, 2.0]}
    description.write_text(yaml.safe_dump(given), encoding="utf-8")
    reply = client.get("/modeling/drawings/a")
    assert reply.status_code == 422 and "on the surface" in reply.json()["detail"]


def test_receivers_stand_within_the_model_in_pac() -> None:
    # A row reaching past the model's side records ground nobody drew, its run meshing out to it:
    # refused at the profile on every route the page sends it to, no profile modeled; a receiver on
    # a side is within.
    drawing, started = _new("a"), [job["id"] for job in client.get("/jobs").json()]
    start_m, end_m = drawing["drawing"]["span_m"]
    profile = drawing["profile"]
    past = drawing | {
        "profile": profile | {"receivers": {"positions_m": [start_m, end_m - 1.0, end_m + 24.0]}}
    }
    for route in ("preview", "domain", "mesh", "save"):
        reply = client.post(f"/modeling/drawings/a/{route}", json=past)
        assert reply.status_code == 422, (route, reply.text)
        assert [error["loc"] for error in reply.json()["detail"]] == [["body", "profile"]]
        assert "1 receiver stands past the model's side" in reply.text
    for job in ("modeling", "check"):
        reply = client.post(f"/jobs/{job}", json={"name": "a"} | past)
        assert reply.status_code == 422 and "past the model's side" in reply.text, job
    assert [job["id"] for job in client.get("/jobs").json()] == started

    on_sides = drawing | {"profile": profile | {"receivers": {"positions_m": [start_m, end_m]}}}
    assert client.post("/modeling/drawings/a/preview", json=on_sides).status_code == 200


def test_a_drawing_saved_with_receivers_past_its_side_opens_and_begins_none(
    modeling_folder: Path,
) -> None:
    # Saved so before PAC kept the receivers within the model: it opens with its row, the page's
    # routes refusing it until the row is fixed; a drawing begun from its profile is refused before
    # it is saved.
    drawing = _new("a")
    start_m, end_m = drawing["drawing"]["span_m"]
    description = modeling_folder / "a" / DESCRIPTION_FILE
    given = yaml.safe_load(description.read_text(encoding="utf-8"))
    given["receivers"] = {"positions_m": [start_m, end_m + 24.0]}
    description.write_text(yaml.safe_dump(given), encoding="utf-8")

    reply = client.get("/modeling/drawings/a")

    assert reply.status_code == 200, reply.text
    assert reply.json()["profile"]["receivers"]["positions_m"] == [start_m, end_m + 24.0]
    begun = client.post("/modeling/drawings", json={"name": "b", "start": f"a/{DESCRIPTION_FILE}"})
    assert begun.status_code == 422 and "past the model's side" in begun.text
    assert not (modeling_folder / "b").exists()
    assert not list(modeling_folder.glob(".*"))  # nor the folder it was made in


def test_a_drawing_from_an_earlier_pac_is_refused_saying_it_must_be_converted(
    modeling_folder: Path,
) -> None:
    # Its profile's description still named as PAC named it before the profile (line.yaml): refused
    # in a sentence, as a run from an earlier PAC is, not by the file it lacks.
    _new("a")
    folder = modeling_folder / "a"
    (folder / DESCRIPTION_FILE).rename(folder / "line.yaml")

    reply = client.get("/modeling/drawings/a")

    assert reply.status_code == 422
    assert reply.json()["detail"] == "This drawing is from an earlier PAC and must be converted."


def test_pac_models_in_plane_strain_alone(modeling_folder: Path) -> None:
    # sigpipe spins a run about its shot too (axisymmetric), by code alone: in PAC an axisymmetric
    # profile is refused at the profile on every route the page sends it to, the drawing left as
    # saved and no profile modeled; a drawing whose saved profile is axisymmetric (written by code)
    # opens refused, and a profile's file that is begins no drawing.
    drawing, started = _new("a"), [job["id"] for job in client.get("/jobs").json()]
    saved = _files(modeling_folder / "a")
    spun = copy.deepcopy(drawing)
    spun["profile"]["specfem2d"]["geometry"] = "axisymmetric"
    for route in ("preview", "domain", "mesh", "save"):
        reply = client.post(f"/modeling/drawings/a/{route}", json=spun)
        assert reply.status_code == 422, (route, reply.text)
        assert [error["loc"] for error in reply.json()["detail"]] == [["body", "profile"]]
        assert "PAC runs plane strain only" in reply.text
    for job in ("modeling", "check"):
        reply = client.post(f"/jobs/{job}", json={"name": "a"} | spun)
        assert reply.status_code == 422 and "PAC runs plane strain only" in reply.text, job
    assert _files(modeling_folder / "a") == saved
    assert [job["id"] for job in client.get("/jobs").json()] == started

    description = modeling_folder / "a" / DESCRIPTION_FILE
    given = yaml.safe_load(description.read_text(encoding="utf-8"))
    given["specfem2d"]["geometry"] = "axisymmetric"
    description.write_text(yaml.safe_dump(given), encoding="utf-8")
    reply = client.get("/modeling/drawings/a")
    assert reply.status_code == 422 and "PAC runs plane strain only" in reply.json()["detail"]

    save_yaml(SPUN, modeling_folder / "spun.yaml")
    reply = client.post("/modeling/drawings", json={"name": "b", "start": "spun.yaml"})
    assert reply.status_code == 422 and "PAC runs plane strain only" in reply.json()["detail"]
    assert not (modeling_folder / "b").exists()


def test_a_refused_surface_or_water_table_says_why(modeling_folder: Path) -> None:
    drawing = _new("a")
    drawn = drawing["drawing"]
    drawn["surface"] = {"points_m": [[0.0, drawn["depth_m"]]], "smooth": False}
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    (error,) = reply.json()["detail"]
    assert reply.status_code == 422 and error["loc"] == ["body", "drawing"]
    assert "The surface has a point outside the model" in error["msg"]

    drawn["surface"] = {"points_m": [[0.0, 1.0], [11.0, 0.5]], "smooth": False}
    drawn["layers"][0]["material"] = SAND
    before = (modeling_folder / "a" / DRAWING_FILE).read_bytes()
    for table, said in (
        ([[0.0, 3.0], [4.0, 6.0]], "The steepest allowed is 1 in 4"),
        ([[0.0, 0.8], [11.0, 0.9]], "The water table must be under the surface"),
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
    drawn["layers"][0]["material"] = SAND
    drawn["surface"] = {"points_m": [[0.0, 1.0], [11.0, 0.5]], "smooth": False}
    drawn["water_table"] = {"points_m": [[0.0, 2.5], [11.0, 3.0]], "smooth": True}
    assert client.post("/modeling/drawings/a/save", json=drawing).status_code == 204
    opened = client.get("/modeling/drawings/a").json()
    assert opened["drawing"]["surface"] == drawn["surface"]
    assert opened["drawing"]["water_table"] == drawn["water_table"]
    # The saved profile's ground is the drawing, its cells standing on the surface: each column's
    # ground is its elevation.
    ground = described_ground(read_description(modeling_folder / "a" / DESCRIPTION_FILE))
    assert isinstance(ground, DrawnGround) and ground.drawing == Drawing.model_validate(drawn)
    depths_m = np.interp(ground.grid.positions_m, [0.0, 11.0], [1.0, 0.5])
    np.testing.assert_allclose(ground.grid.ground_elevations_m, -depths_m)


def test_a_refused_drawing_says_where() -> None:
    drawing = _new("a")
    drawing["drawing"]["layers"][1]["material"]["compressional_velocity_m_per_s"] = 300.0
    drawing["profile"]["receivers"]["count"] = 1
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    assert reply.status_code == 422
    errors = {tuple(error["loc"]): error["msg"] for error in reply.json()["detail"]}
    at = ("body", "drawing", "layers", 1, "material", "elastic")
    assert "Vp/Vs must be above √2" in errors[at]
    assert "greater than or equal to 2" in errors["body", "profile", "receivers", "count"]
    drawing = _new("b") | {"shot": 3}
    reply = client.post("/modeling/drawings/b/preview", json=drawing)
    assert reply.status_code == 422 and "one of the profile's 3 shots" in reply.text


def test_a_refused_par_file_entry_is_said_by_its_name_with_the_specfem2d_settings() -> None:
    drawing = _new("a")
    drawing["profile"]["specfem2d"]["par_file_entries"] = [["time_stepping_scheme", 2], ["DT", 1]]
    reply = client.post("/modeling/drawings/a/preview", json=drawing)
    assert reply.status_code == 422
    errors = {tuple(error["loc"]): error["msg"] for error in reply.json()["detail"]}
    assert "par_file_entries: DT is set from" in errors["body", "profile", "specfem2d"]


def test_a_request_with_an_unknown_field_is_refused_at_its_place(modeling_folder: Path) -> None:
    drawing = _new("a")
    wavelet = {"wavelet": drawing["profile"]["source"]["wavelet"]}
    # Every request body of the page, valid.
    requests: dict[tuple[str, str], dict[str, Any]] = {
        ("POST", "/modeling/drawings"): {"name": "b"},
        ("POST", "/modeling/drawings/a/preview"): drawing,
        ("POST", "/modeling/drawings/a/domain"): drawing,
        ("POST", "/modeling/drawings/a/mesh"): drawing,
        ("POST", "/modeling/drawings/a/save"): drawing,
        ("POST", "/jobs/modeling"): {"name": "a"} | drawing | {"workers": 1},
        ("POST", "/jobs/check"): {"name": "a"} | drawing | {"workers": 1},
        ("POST", "/modeling/drawings/a/wavelet"): wavelet,
    }
    started = [job["id"] for job in client.get("/jobs").json()]

    answers = {
        request: client.request(*request, json=body | {"unknown": 1})
        for request, body in requests.items()
    }

    # Refused, for that field alone, at its place in the body; nothing modeled, no job started.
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
    assert (
        reply.status_code == 422 and "needs min_frequency_hz below max_frequency_hz" in reply.text
    )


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

    # The profile on it checked, saved and opened again: its file named beside the drawing.
    drawing = client.get("/modeling/drawings/a").json()
    drawing["profile"]["source"]["wavelet"] = reply.json()
    checked = _checked(drawing)
    assert checked["state"] == "succeeded", checked
    assert [check["name"] for check in checked["profile_check"]["checks"]][:2] == [
        "Ground",
        "Mesh resolution",
    ]
    assert client.post("/modeling/drawings/a/save", json=drawing).status_code == 204
    assert client.get("/modeling/drawings/a").json()["profile"] == drawing["profile"]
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
            "The wavelet file mine.csv must hold two columns, time (s) and amplitude. Line 1 has "
            "3.",
        ),
        (
            "0 1\n0.002 2\n0.001 3\n",
            "The times in the wavelet file mine.csv must increase. Got 0.002 s then 0.001 s.",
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


def test_the_chosen_shots_domain_lies_around_the_model() -> None:
    # A blank drawing, one half-space, framed wider than the profile placed on it (24 receivers 2 m
    # apart, the two end shots a spacing out): its second shot chosen.
    drawing: dict[str, Any] = _new("a", None) | {"shot": 1}
    drawing["drawing"]["span_m"] = [-10.0, 60.0]
    drawing["profile"] |= {
        "receivers": {"count": 24, "spacing_m": 2.0},
        "shots": {"end_spacing_count": 1},
    }
    profile = ProfileDescription.model_validate(drawing["profile"])
    first_m, *_, last_m = receiver_positions_m(profile.receivers)

    reply = client.post("/modeling/drawings/a/domain", json=drawing)

    assert reply.status_code == 200, reply.text
    domain = reply.json()
    # The shot's own run over the model's frame, the ground the same all along: its absorbing
    # layers' inner edges at the frame's sides, at its bottom or past it (never inside it), past
    # the receivers; its outline beyond them.
    (start_m, end_m), depth_m = drawing["drawing"]["span_m"], drawing["drawing"]["depth_m"]
    assert domain["absorbing_left_m"] == pytest.approx(start_m, abs=POSITION_MARGIN_M)
    assert domain["absorbing_right_m"] == pytest.approx(end_m, abs=POSITION_MARGIN_M)
    assert domain["left_m"] < domain["absorbing_left_m"] < first_m
    assert last_m < domain["absorbing_right_m"] < domain["right_m"]
    assert domain["bottom_m"] < domain["absorbing_bottom_m"] <= -depth_m + POSITION_MARGIN_M
    # One half-space: its top the surface, across the outline.
    top_m = np.array(domain["half_space_top_m"])
    np.testing.assert_allclose(top_m[:, 1], 0.0)
    assert (top_m[0, 0], top_m[-1, 0]) == pytest.approx((domain["left_m"], domain["right_m"]))

    # Under Stacey's condition the outline's edges absorb: its inner edges are the outline.
    drawing["profile"]["specfem2d"]["absorbing_boundary"] = "stacey"
    stacey = client.post("/modeling/drawings/a/domain", json=drawing).json()
    assert [stacey[f"absorbing_{side}_m"] for side in ("left", "right", "bottom")] == [
        stacey[f"{side}_m"] for side in ("left", "right", "bottom")
    ]


def test_the_mesh_route_answers_each_edge_once_cpml_apart() -> None:
    # The layered drawing's second shot: its run's mesh as the section draws it, placed at that
    # shot along the profile.
    drawing: dict[str, Any] = _new("a") | {"shot": 1}

    reply = client.post("/modeling/drawings/a/mesh", json=drawing)

    assert reply.status_code == 200, reply.text
    ground = drawn_ground(Drawing.model_validate(drawing["drawing"]), MODELING_DIR / "a")
    places = (
        shot_positions_m(PROFILE),
        shot_depths_m(PROFILE),
        receiver_positions_m(PROFILE.receivers),
        receiver_depths_m(PROFILE.receivers),
    )
    mesh = shot_mesh(ground, *places, PROFILE.source.wavelet, PROFILE.specfem2d, 1)
    lines = mesh_lines(mesh, shot_positions_m(PROFILE)[1], PROFILE.specfem2d.absorbing_boundary)
    assert reply.json() == lines.model_dump(mode="json")
    assert len(lines.absorbing_edges) and len(lines.plain_edges)
    # Free edges: no C-PML, every edge plain.
    drawing["profile"]["specfem2d"]["absorbing_boundary"] = "none"
    free = client.post("/modeling/drawings/a/mesh", json=drawing).json()
    assert free["absorbing_edges"] == [] and free["plain_edges"]


def test_checks_domain_mesh_and_modeling_wait_for_receivers_and_a_shot(
    modeling_folder: Path,
) -> None:
    # A blank drawing: its profile places nothing yet, then its receivers alone.
    drawing = _new("a", None)
    started = [job["id"] for job in client.get("/jobs").json()]
    before = _files(modeling_folder / "a")
    for receivers, waiting in (
        (None, "Place the receivers first"),
        ({"count": 12, "spacing_m": 1.0}, "Place a shot first"),
    ):
        drawing["profile"]["receivers"] = receivers
        for route in ("domain", "mesh"):
            reply = client.post(f"/modeling/drawings/a/{route}", json=drawing)
            assert (reply.status_code, reply.json()["detail"]) == (422, waiting), route
        for job in ("modeling", "check"):
            reply = client.post(f"/jobs/{job}", json={"name": "a"} | drawing)
            assert (reply.status_code, reply.json()["detail"]) == (422, waiting), job
        # Previewed, and saved without a mesh.
        assert client.post("/modeling/drawings/a/preview", json=drawing).status_code == 200
    assert _files(modeling_folder / "a") == before
    assert [job["id"] for job in client.get("/jobs").json()] == started
    assert client.post("/modeling/drawings/a/save", json=drawing).status_code == 204
    assert not (modeling_folder / "a" / SHOT_MESH_FOLDER).exists()


def test_save_then_open_again(modeling_folder: Path) -> None:
    drawing = _new("a")
    drawing["drawing"]["shapes"].append(CAVITY | {"kind": "ellipse", "radii_m": [1.0, 0.5]})
    del drawing["drawing"]["shapes"][0]["radius_m"]
    drawing["profile"]["record"]["duration_s"] = 0.75
    assert client.post("/modeling/drawings/a/save", json=drawing).status_code == 204
    opened = client.get("/modeling/drawings/a").json()
    first = drawing["drawing"]["shapes"][0]
    assert opened["drawing"]["shapes"][0] == first | {"angle_degrees": 0.0}
    assert opened["profile"] == drawing["profile"]
    meshes = [path.name for path in (modeling_folder / "a" / SHOT_MESH_FOLDER).iterdir()]
    assert meshes == ["shot1"]  # the first of three shots' mesh

    shallow = _over_a_low_grid(drawing, modeling_folder)
    reply = client.post("/modeling/drawings/a/save", json=shallow)
    assert reply.status_code == 422 and "grid cells have no ground" in reply.json()["detail"]
    assert client.get("/modeling/drawings/a").json()["profile"]["record"]["duration_s"] == 0.75


# A Check's checks of the runs' meshes, after its Ground's.
MESH_CHECKS = ["Mesh resolution", "Element shapes", "Time step", "Edges"]


@pytest.fixture
def specfem2d_found(nowhere: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """SPECFEM2D's programs found where the variable names them (doing nothing: the runs and the
    modeling's trials are the stubs')."""
    folder = fake_programs(nowhere / "build" / "bin", TESTED | {"cpml_attenuation_fix": True})
    monkeypatch.setenv(programs.VARIABLE, str(folder))
    return folder


def _checked(drawing: dict[str, Any], workers: int = 3) -> dict[str, Any]:
    """The Check of drawing a as `drawing` (the page's) asks it, on `workers` cores, ended."""
    reply = client.post("/jobs/check", json={"name": "a"} | drawing | {"workers": workers})
    assert reply.status_code == 202, reply.text
    assert (reply.json()["kind"], reply.json()["target"]) == ("check", "a")
    return _ended(reply.json())


@pytest.mark.usefixtures("specfem2d_found")
def test_a_check_job_checks_every_shot_and_times_its_modeling() -> None:
    drawing = _new("a")
    drawing["profile"]["shots"]["every"] = 11  # the two end shots alone

    job = _checked(drawing)

    assert job["state"] == "succeeded", job
    # Its phase told with its progress: its shots meshed, then its modeling timed, the stub's one
    # trial last.
    assert (job["phase"], job["completed"], job["total"]) == ("timing", 1, 1)
    profile_check = job["profile_check"]
    assert [check["name"] for check in profile_check["checks"]] == [
        "Ground",
        *MESH_CHECKS,
        "Time to model",
    ]
    assert all(check["verdict"] == "holds" for check in profile_check["checks"]), profile_check
    modeling = profile_check["modeling_time"]
    assert (modeling["cores"], modeling["kept_count"]) == (3, 0)
    # As the stub tries them: one round, 100 steps at 1 s; the meshing's time first.
    (tried,) = modeling["rounds"]
    assert (tried["round_count"], tried["step_s"], tried["step_count"]) == (1, 1.0, 100)
    assert modeling["preparing_s"] > 0.0
    assert modeling["duration_s"] == pytest.approx(modeling["preparing_s"] + 100.0)
    # The drawing saved as it was asked, nothing modeled.
    assert read_description(MODELING_DIR / "a" / DESCRIPTION_FILE).shots.every == 11
    assert not (MODELING_DIR / "a" / RECORDS_FOLDER).exists() and _scratch() == []


@pytest.mark.usefixtures("specfem2d_found")
def test_a_check_names_the_shots_of_the_runs_it_fails_in() -> None:
    # Two points per wavelength, under the five validated: every run fails, each naming its shots.
    drawing = _new("a")
    drawing["profile"]["specfem2d"]["points_per_wavelength"] = 2.0

    job = _checked(drawing)

    assert job["state"] == "succeeded", job
    resolution = job["profile_check"]["checks"][1]
    shots = list(range(len(shot_positions_m(PROFILE))))
    assert (resolution["name"], resolution["verdict"]) == ("Mesh resolution", "fails")
    assert resolution["shot_indices"] == shots
    assert resolution["found"].startswith(f"In {shots_text(shots)}, the worst element has only ")


def test_a_drawing_with_empty_cells_is_refused_its_check_by_its_ground_sentence(
    modeling_folder: Path,
) -> None:
    # The Check reads the drawing saved, as a modeling does: one with empty cells cannot be saved.
    drawing = _over_a_low_grid(_new("a"), modeling_folder)
    before = saved_bytes(modeling_folder / "a")
    started = [job["id"] for job in client.get("/jobs").json()]

    reply = client.post("/jobs/check", json={"name": "a"} | drawing)

    assert reply.status_code == 422 and "grid cells have no ground" in reply.json()["detail"]
    assert saved_bytes(modeling_folder / "a") == before
    assert [job["id"] for job in client.get("/jobs").json()] == started


def test_the_drawings_check_route_is_gone() -> None:
    drawing = _new("a")
    assert client.post("/modeling/drawings/a/checks", json=drawing).status_code in (404, 405)


def test_a_closed_body_meshed_in_rows_is_refused_and_named_the_free_form_mesh(
    modeling_folder: Path,
) -> None:
    # Rows follow boundaries that run across the ground: a cavity's circle is refused by the
    # checks and the save, which write nothing; free-form, it is meshed.
    drawing = _new("a")
    drawing["drawing"]["shapes"].append(CAVITY)
    drawing["profile"]["specfem2d"]["meshing"] = "rows"
    before = sorted(path.name for path in (modeling_folder / "a").rglob("*"))
    for route, body in (
        ("/jobs/check", {"name": "a"} | drawing),
        ("/modeling/drawings/a/save", drawing),
    ):
        reply = client.post(route, json=body)
        assert reply.status_code == 422, route
        assert "a shape that lies entirely inside the ground" in reply.json()["detail"]
        assert 'Set Meshing to Free-form (meshing "free")' in reply.json()["detail"]
    assert sorted(path.name for path in (modeling_folder / "a").rglob("*")) == before

    drawing["profile"]["specfem2d"]["meshing"] = "free"
    assert client.post("/modeling/drawings/a/save", json=drawing).status_code == 204


def test_a_drawings_records_are_a_synthetic_profile_the_compute_pages_read_and_compute() -> None:
    drawing = _new("a")
    drawing["profile"]["record"] = {
        "duration_s": 1.6,
        "sampling_frequency_hz": 1_000.0,
        "quantity": "displacement",
    }
    reply = client.post("/jobs/modeling", json={"name": "a"} | drawing | {"workers": 2})
    assert reply.status_code == 202, reply.text
    assert (reply.json()["kind"], reply.json()["target"]) == ("modeling", "a")
    job = _ended(reply.json())
    # A drawing in plane strain: a run a shot, each over its frame.
    assert job["state"] == "succeeded" and job["completed"] == job["total"] == 3, job
    # A synthetic profile named as the drawing, in its folder, sigpipe's write_modeled_profile's
    # files.
    assert {"name": "a", "record_kind": "synthetic"} in client.get("/profiles").json()
    modeled = Profile.model_validate(client.get("/profiles/a").json())
    records = [record.name for record in modeled.records]
    assert len(records) == 3 and modeled.kind == "active"
    # Each read as long as drawn: its last sample at 1.6 s.
    assert all(abs(record.duration_s - 1.6) <= time_margin_s(1_000.0) for record in modeled.records)
    profile = MODELING_DIR / "a" / RECORDS_FOLDER
    assert {*records, DESCRIPTION_FILE, DRAWN_FILE} <= {path.name for path in profile.iterdir()}
    assert (profile / MODEL_FOLDER / DRAWING_FILE).is_file()
    description = ProfileDescription.model_validate(drawing["profile"])
    sources_m = [record.source.x_m for record in modeled.records if record.source is not None]
    assert sources_m == pytest.approx(shot_positions_m(description))
    assert [receiver.x_m for receiver in modeled.receivers] == [float(i) for i in range(12)]
    # Its records shown as any profile's, by PAC's gather route.
    gather = client.get(f"/profiles/a/records/{records[1]}/gather").json()
    assert gather["source_position_m"] == 6.0
    assert gather["positions_m"] == [float(i) for i in range(12)]
    assert np.array(gather["traces"]).shape == (12, 801) and GATHER_SAMPLES >= 801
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
    # Its profile listed with the runs as the computing pages list it: the field ones first.
    order = [one["name"] for one in client.get("/profiles").json()]
    assert order.index("a") > 0 and list(listed)[: len(order)] == order

    runs_kept = {record: f"shot{number}" for number, record in enumerate(records, 1)}
    assert _kept("a") == runs_kept  # a run a shot, its waves kept
    drawing["profile"]["shots"]["every"] = 11  # the two end shots alone: two runs
    again = _ended(client.post("/jobs/modeling", json={"name": "a"} | drawing).json())
    assert again["state"] == "succeeded" and again["completed"] == again["total"] == 2, again
    # The records modeled before replaced by the new ones, their waves by theirs, nothing else left.
    assert read_description(profile / DESCRIPTION_FILE).shots.every == 11
    assert client.get(f"/profiles/a/records/{records[2]}/gather").status_code == 404
    assert _kept("a") == {records[0]: "shot1", records[1]: "shot2"} and _scratch() == []
    assert sorted(path.name for path in (MODELING_DIR / "a" / WAVEFIELDS_FOLDER).iterdir()) == (
        sorted(["shot1.hdf5", "shot2.hdf5", SHOT_RUNS_FILE])
    )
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


def test_a_stopped_modeling_leaves_the_records_modeled_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    began = threading.Event()
    monkeypatch.setattr(modeling, "model_profile", _held(began))
    drawing = _new("a")
    # The drawing's records modeled before, as write_modeled_profile wrote them, and their runs'
    # waves.
    modeled = MODELING_DIR / "a" / RECORDS_FOLDER
    modeled.mkdir()
    (modeled / DESCRIPTION_FILE).write_text("the profile modeled before", encoding="utf-8")
    waves = MODELING_DIR / "a" / WAVEFIELDS_FOLDER
    waves.mkdir()
    (waves / SHOT_RUNS_FILE).write_text("their waves", encoding="utf-8")
    job = client.post("/jobs/modeling", json={"name": "a"} | drawing).json()
    assert began.wait(10)
    assert client.get(f"/jobs/{job['id']}").json()["state"] == "running"

    asked = client.post(f"/jobs/{job['id']}/stop").json()
    job = _ended(job)

    assert asked["state"] == "stopped" or asked["stopping"]
    assert job["state"] == "stopped" and not job["stopping"]
    assert [path.name for path in modeled.iterdir()] == [DESCRIPTION_FILE]
    assert (modeled / DESCRIPTION_FILE).read_text(encoding="utf-8") == "the profile modeled before"
    assert [path.name for path in waves.iterdir()] == [SHOT_RUNS_FILE]
    assert (waves / SHOT_RUNS_FILE).read_text(encoding="utf-8") == "their waves"
    assert _scratch() == []


def test_a_failed_modeling_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    workers: list[int] = []

    def failing(_: object, asked: int, **__: object) -> None:
        workers.append(asked)
        raise RuntimeError("SPECFEM2D's run grows at its end")

    monkeypatch.setattr(modeling, "model_profile", failing)
    drawing = _new("a")
    for body in (drawing, drawing | {"workers": 3}):
        job = _ended(client.post("/jobs/modeling", json={"name": "a"} | body).json())
        assert job["state"] == "failed" and job["error"] == "SPECFEM2D's run grows at its end"
    # Its runs one at a time unless asked; none at all refused.
    assert workers == [1, 3]
    reply = client.post("/jobs/modeling", json={"name": "a"} | drawing | {"workers": 0})
    assert reply.status_code == 422
    assert not (MODELING_DIR / "a" / RECORDS_FOLDER).exists() and _scratch() == []


def test_a_check_queued_while_its_drawing_is_saved_again_times_nothing_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drawing = _new("a")
    began = threading.Event()
    monkeypatch.setattr(jobs, "run_compute", _held(began))
    # A processing job running ahead, the Check queued behind it.
    request = {"profile": "shots", "processing": processing("active", receiver_count=6)}
    running = client.post("/jobs/processing", json=request).json()
    assert began.wait(10)
    queued = client.post("/jobs/check", json={"name": "a"} | drawing).json()
    deeper = copy.deepcopy(drawing)
    deeper["drawing"]["depth_m"] += 7.0

    saved = client.post("/modeling/drawings/a/save", json=deeper)
    client.post(f"/jobs/{running['id']}/stop")

    assert saved.status_code == 204
    job = _ended(queued)
    assert job["state"] == "failed" and job["profile_check"] is None
    assert job["error"] == "Drawing a was saved since this check was asked: check it again."


@pytest.mark.parametrize(
    ("route", "work"),
    [("modeling", "model_profile"), ("check", "check_profile")],
    ids=["modeled", "checked"],
)
def test_a_check_waits_for_its_drawings_modeling_or_check_and_holds_it_meanwhile(
    monkeypatch: pytest.MonkeyPatch, route: str, work: str
) -> None:
    began = threading.Event()
    monkeypatch.setattr(modeling, work, _held(began))
    drawing = _new("a")
    held = client.post(f"/jobs/{route}", json={"name": "a"} | drawing).json()
    assert began.wait(10)

    refused = client.post("/jobs/check", json={"name": "a"} | drawing)
    erased = client.delete("/modeling/drawings/a")

    assert refused.status_code == 409 and "then check it again" in refused.json()["detail"]
    assert erased.status_code == 409
    client.post(f"/jobs/{held['id']}/stop")
    assert _ended(held)["state"] == "stopped"


def test_a_shots_waves_are_modeled_on_the_machines_cores(monkeypatch: pytest.MonkeyPatch) -> None:
    _, second, _ = _modeled_by_code("a", SPUN)
    asked: list[int] = []

    def recorded(*_: object, workers: int = 1, **__: object) -> None:
        asked.append(workers)
        raise RuntimeError("recorded")

    monkeypatch.setattr(modeling, "shot_run_waves", recorded)

    job = _ended(client.post("/jobs/wavefield", json={"drawing": "a", "record": second}).json())

    assert job["state"] == "failed" and asked == [default_workers()]


def test_a_name_no_folder_can_take_is_refused_in_plain_words(modeling_folder: Path) -> None:
    before = sorted(path.name for path in modeling_folder.iterdir())
    for name, said in (
        (".hidden", "A name has no slash and does not begin with a dot."),
        ("a/b", "A name has no slash and does not begin with a dot."),
        ("..", "A name has no slash and does not begin with a dot."),
        ("", "Give the drawing a name."),
    ):
        reply = client.post("/modeling/drawings", json={"name": name})
        assert reply.status_code == 422, name
        (problem,) = reply.json()["detail"]
        assert (problem["loc"], problem["msg"]) == (["body", "name"], f"Value error, {said}"), name
    assert sorted(path.name for path in modeling_folder.iterdir()) == before


def test_a_name_too_long_for_a_folder_is_refused_in_plain_words(modeling_folder: Path) -> None:
    reply = client.post("/modeling/drawings", json={"name": "x" * 300})

    assert reply.status_code == 422
    (problem,) = reply.json()["detail"]
    assert problem["loc"] == ["body", "name"]
    assert problem["msg"] == "Value error, A name has 100 characters at most; this one has 300."
    assert not (modeling_folder / ("x" * 300)).exists()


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

        # The records modeled into the drawing's own folder, the field profile as it was; the name
        # both hold refused where the processing pages meet it, until one is renamed.
        assert job["state"] == "succeeded", job
        assert [path.name for path in (RECORDS_DIR / "a").iterdir()] == ["1.dat"]
        assert (MODELING_DIR / "a" / RECORDS_FOLDER / DESCRIPTION_FILE).is_file()
        reply = client.get("/profiles/a")
        assert reply.status_code == 404 and "Rename one of them." in reply.json()["detail"]
    finally:
        shutil.rmtree(RECORDS_DIR / "a")


def test_a_profile_asked_while_a_job_runs_waits_and_stops_before_it_starts(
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


def test_a_drawing_erased_leaves_the_list_with_its_profile_its_runs_kept() -> None:
    _made(_new("a"))
    request = {"profile": "a", "processing": processing("active", receiver_count=6)}
    run = _ended(client.post("/jobs/processing", json=request).json())["run"]
    _new("b")

    erased = client.delete("/modeling/drawings/a")

    # Its folder gone (the drawing, its profile's records) and its profile with it; the other
    # drawing and the file it began from kept, and its run, listed, to be erased in Processing.
    # Erased again it is none, as is a file that is no drawing: nothing erased.
    assert erased.status_code == 204
    assert not (MODELING_DIR / "a").exists()
    assert client.get("/modeling/drawings").json() == {"drawings": ["b"], "starts": ["layers.yaml"]}
    assert "a" not in [profile["name"] for profile in client.get("/profiles").json()]
    runs = [one["folder"] for profile in client.get("/runs").json() for one in profile["runs"]]
    assert run in runs and (PROCESSING_DIR / run).is_dir()
    assert client.delete("/modeling/drawings/a").status_code == 404
    assert client.delete("/modeling/drawings/layers.yaml").status_code == 404
    assert (MODELING_DIR / "layers.yaml").is_file()


def test_a_modeled_profile_erased_leaves_visualization_its_drawing_and_runs_kept() -> None:
    _made(_new("a"))
    request = {"profile": "a", "processing": processing("active", receiver_count=6)}
    run = _ended(client.post("/jobs/processing", json=request).json())["run"]
    assert (MODELING_DIR / "a" / WAVEFIELDS_FOLDER).is_dir()

    erased = client.delete("/modeling/profiles/a")

    # Its records and its runs' waves gone, its profile with them; its drawing kept (to model its
    # profile again) and its run, to be erased in Processing. Erased again it is none.
    assert erased.status_code == 204
    assert not (MODELING_DIR / "a" / RECORDS_FOLDER).exists()
    assert not (MODELING_DIR / "a" / WAVEFIELDS_FOLDER).exists()
    assert "a" not in [profile["name"] for profile in client.get("/profiles").json()]
    assert "a" in client.get("/modeling/drawings").json()["drawings"]
    assert (MODELING_DIR / "a" / DRAWING_FILE).is_file()
    assert (PROCESSING_DIR / run).is_dir()
    assert client.delete("/modeling/profiles/a").status_code == 404


def test_a_profile_modeled_without_a_drawing_is_erased_with_its_folder() -> None:
    # A profile as a library's: its folder holds its records alone.
    _made(_new("a"))
    for kept in (DRAWING_FILE, DESCRIPTION_FILE):
        (MODELING_DIR / "a" / kept).unlink()
    for kept in (SHOT_MESH_FOLDER, WAVEFIELDS_FOLDER):
        shutil.rmtree(MODELING_DIR / "a" / kept, ignore_errors=True)
    assert [entry.name for entry in (MODELING_DIR / "a").iterdir()] == [RECORDS_FOLDER]

    erased = client.delete("/modeling/profiles/a")

    assert erased.status_code == 204
    assert not (MODELING_DIR / "a").exists()
    assert "a" not in [profile["name"] for profile in client.get("/profiles").json()]


def test_a_profile_a_job_works_on_is_not_erased(monkeypatch: pytest.MonkeyPatch) -> None:
    _made(_new("a"))
    began = threading.Event()
    monkeypatch.setattr(jobs, "run_compute", _held(began))
    request = {"profile": "a", "processing": processing("active", receiver_count=6)}
    running = client.post("/jobs/processing", json=request).json()
    assert began.wait(10)

    refused = client.delete("/modeling/profiles/a")
    client.post(f"/jobs/{running['id']}/stop")
    assert _ended(running)["state"] == "stopped"
    erased = client.delete("/modeling/profiles/a")

    assert refused.status_code == 409
    assert refused.json()["detail"] == (
        "Profile a is in use by a processing job that is running. Stop it or let it end, then erase."
    )
    assert erased.status_code == 204 and not (MODELING_DIR / "a" / RECORDS_FOLDER).exists()


def test_a_drawing_a_job_works_on_is_not_erased(monkeypatch: pytest.MonkeyPatch) -> None:
    drawing = _new("a")
    (shot, *_) = _made(drawing)
    began = threading.Event()
    monkeypatch.setattr(jobs, "run_compute", _held(began))
    request = {"profile": "shots", "processing": processing("active", receiver_count=6)}
    running = client.post("/jobs/processing", json=request).json()
    assert began.wait(10)
    # Behind it: its profile modeled again, its records computed, a shot's run modeled again for its
    # waves.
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
        f"Drawing a is in use by a {kind} job that is queued. Stop it or let it end, then erase."
        for kind in ("modeling", "processing", "wavefield")
    ]
    assert erased.status_code == 204 and not (MODELING_DIR / "a").exists()
    assert _ended(running)["state"] == "stopped"


def test_a_drawing_whose_profile_a_job_models_is_not_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    drawing = _new("a")
    began = threading.Event()
    monkeypatch.setattr(jobs, "run_compute", _held(began))
    # A processing job running ahead, the profile's modeling queued behind it.
    request = {"profile": "shots", "processing": processing("active", receiver_count=6)}
    running = client.post("/jobs/processing", json=request).json()
    assert began.wait(10)
    modeling = client.post("/jobs/modeling", json={"name": "a"} | drawing).json()
    deeper = copy.deepcopy(drawing)
    deeper["drawing"]["depth_m"] += 7.0
    saved_before = _files(MODELING_DIR / "a")

    refused = client.post("/modeling/drawings/a/save", json=deeper)
    modeled_again = client.post("/jobs/modeling", json={"name": "a"} | deeper)
    unchanged = _files(MODELING_DIR / "a") == saved_before
    client.post(f"/jobs/{modeling['id']}/stop")
    saved = client.post("/modeling/drawings/a/save", json=drawing)
    client.post(f"/jobs/{running['id']}/stop")

    assert refused.status_code == modeled_again.status_code == 409
    assert refused.json()["detail"] == (
        "Drawing a is in use by a modeling job that is queued. Stop it or let it end, then save."
    )
    assert modeled_again.json()["detail"] == (
        "Drawing a is in use by a modeling job that is queued. Stop it or let it end, then model "
        "it again."
    )
    # What the first Model asked is what its job models.
    assert unchanged
    assert saved.status_code == 204
    assert _ended(running)["state"] == "stopped"


def test_a_profile_pacos_job_reads_is_neither_erased_nor_modeled_again() -> None:
    drawing = _new("a")
    _made(drawing)
    # PACo's job going on profile a, as the AI agent computes a set of it.
    job = Job("the next step of profile a", "chat", "a", "profile")
    JOBS.start(job, job.stop.wait)
    try:
        refused = [
            client.delete("/modeling/profiles/a"),
            client.delete("/modeling/drawings/a"),
            client.post("/jobs/modeling", json={"name": "a"} | drawing),
        ]
    finally:
        job.stop.set()
        assert job.done.wait(5)

    assert [one.status_code for one in refused] == [409, 409, 409]
    assert refused[0].json()["detail"] == (
        "Profile a is in use by PACo's job, the next step of profile a. Stop it or let it "
        "end, then erase."
    )
    assert (MODELING_DIR / "a" / RECORDS_FOLDER).exists()


@pytest.mark.usefixtures("nowhere")
def test_without_specfem2d_a_drawing_is_checked_untimed_and_saved_and_its_modeling_says_how_to_install_it(
    modeling_folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = client.get("/machine").json()
    assert machine["specfem2d"] is None and INSTALL in machine["specfem2d_check"]
    drawing = _new("a")

    checked = _checked(drawing)
    saved = client.post("/modeling/drawings/a/save", json=drawing)
    monkeypatch.setattr(shots, "simulate", runs.simulate)  # sigpipe's runs: SPECFEM2D's own
    job = _ended(client.post("/jobs/modeling", json={"name": "a"} | drawing).json())

    assert checked["state"] == "succeeded", checked
    # Meshed alone: its last phase the meshing, every shot meshed.
    assert checked["phase"] == "meshing" and checked["completed"] == checked["total"] > 0
    profile_check = checked["profile_check"]
    assert [found["name"] for found in profile_check["checks"]] == ["Ground", *MESH_CHECKS]
    assert profile_check["modeling_time"] is None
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
    assert machine["default_workers"] == default_workers()
    assert set(machine) == {
        "core_count",
        "default_workers",
        "specfem2d",
        "specfem2d_check",
        "validated_points_per_wavelength",
        "validated_pml_element_count",
    }
    assert machine["specfem2d"] is None
    assert INSTALL in machine["specfem2d_check"]
    record = TESTED | {"cuda": True, "cpml_attenuation_fix": True}
    folder = fake_programs(nowhere / "build" / "bin", record)
    monkeypatch.setenv(programs.VARIABLE, str(folder))
    machine = client.get("/machine").json()
    assert machine["specfem2d"] == {
        "source": "variable",
        "folder": str(folder),
        "version": programs.SPECFEM2D_VERSION,
        "commit": programs.SPECFEM2D_COMMIT,
        "cuda": True,
        "mpi": False,
        "cpml_attenuation_fix": True,  # what CI checks of its image
        "build_name": f"{programs.SPECFEM2D_VERSION}-{programs.SPECFEM2D_COMMIT}",
    }
    assert str(folder) in machine["specfem2d_check"]
    # The GPU's limit, as sigpipe tells it: plane strain without C-PML.
    assert 'absorbing_boundary "stacey" or "none"' in machine["specfem2d_check"]


# The Visualization page's routes: the profiles the drawings modeled.


def _made(drawing: dict[str, Any]) -> list[str]:
    """Drawing a's profile modeled from `drawing` (its job ended): its records' names."""
    job = _ended(client.post("/jobs/modeling", json={"name": "a"} | drawing).json())
    assert job["state"] == "succeeded", job
    return [record["name"] for record in client.get("/profiles/a").json()["records"]]


def _modeled_by_code(profile: str, description: ProfileDescription) -> list[str]:
    """Profile `profile` modeled by code, as PACo's library's profiles are, no drawing:
    `description` modeled by sigpipe and written into its folder (model_profile,
    write_modeled_profile), no waves kept; its records' names."""
    write_modeled_profile(
        model_profile(description, workers=1), MODELING_DIR / profile / RECORDS_FOLDER
    )
    return [record["name"] for record in client.get(f"/profiles/{profile}").json()["records"]]


def _rerun(shot: str) -> dict[str, Any]:
    """Shot `shot`'s run of profile a modeled again for its waves (its job ended)."""
    reply = client.post("/jobs/wavefield", json={"drawing": "a", "record": shot})
    assert reply.status_code == 202, reply.text
    return _ended(reply.json())


def _kept(profile: str) -> dict[str, str]:
    """The waves profile `profile` keeps: by each shot's record, its run's."""
    return KeptWaves.load(MODELING_DIR / profile / WAVEFIELDS_FOLDER / SHOT_RUNS_FILE).runs


def _modeled_before_waves(profile: str) -> None:
    """Modeled profile `profile` as a profile modeled before PAC kept its runs' waves: none kept."""
    shutil.rmtree(MODELING_DIR / profile / WAVEFIELDS_FOLDER)


def test_a_modeled_profiles_model_is_drawn_from_its_own_files() -> None:
    drawing = _new("a")
    drawing["drawing"]["shapes"].append(CAVITY)
    records = _made(drawing)
    # The drawing edited and saved since: the profile is still the one modeled.
    edited = copy.deepcopy(drawing)
    del edited["drawing"]["shapes"][0]
    assert client.post("/modeling/drawings/a/save", json=edited).status_code == 204

    reply = client.get("/modeling/profiles/a/model")

    assert reply.status_code == 200, reply.text
    model = reply.json()
    assert model["drawing"] == Drawing.model_validate(drawing["drawing"]).model_dump(mode="json")
    # No layer nor shape a soil: none named, no soil in the legend.
    assert model["soil_names"] == {} and model["soil_colors"] == {}
    description, _ = read_profile_files(MODELING_DIR / "a" / RECORDS_FOLDER)
    ground = described_ground(description)
    assert isinstance(ground, DrawnGround)
    names = ("shear_velocity_picture", "compressional_velocity_picture", "density_picture")
    pictures = ground_pictures(ground.grid, ground.drawing.cell_m)
    assert [model[name] for name in names] == [
        None if one is None else one.model_dump(mode="json") for one in pictures
    ]
    # Framed as drawn.
    assert (model["span_m"], model["depth_m"]) == (
        list(ground.drawing.span_m),
        ground.drawing.depth_m,
    )
    shear, compressional, density = (model[name] for name in names)
    assert (shear["min_shear_velocity_m_per_s"], shear["max_shear_velocity_m_per_s"]) == (100, 450)
    assert (
        compressional["min_compressional_velocity_m_per_s"],
        compressional["max_compressional_velocity_m_per_s"],
    ) == (200, 900)
    assert (density["min_density_kg_per_m3"], density["max_density_kg_per_m3"]) == (1_700, 2_000)
    # Its interfaces as the Drawing page's preview gives them.
    preview = client.post("/modeling/drawings/a/preview", json=drawing).json()
    names = ("drawn_interfaces_m", "drawn_shapes_m", "interface_pieces_m", "shape_pieces_m")
    assert [model[name] for name in names] == [preview[name] for name in names]
    ring = np.array(model["drawn_shapes_m"][0])
    np.testing.assert_allclose(np.hypot(*(ring - (5.0, 1.5)).T), 1.0)
    assert model["drawn_surface_m"] is None and model["drawn_water_table_m"] is None
    assert model["receiver_positions_m"] == [float(i) for i in range(12)]
    assert model["receiver_depths_m"] == [0.0] * 12
    assert model["shot_positions_m"] == list(shot_positions_m(PROFILE))
    assert model["shot_depths_m"] == [0.0] * 3 and model["shot_records"] == records
    # The shot at x = 6 stands on the receiver there: its record left that receiver out, as the
    # profile's drawn shots say; the end shots, off the receivers, none.
    assert model["shot_left_out_receiver_indices"] == [[], [6], []]


def test_a_soil_profiles_model_holds_its_soils_and_its_water_table() -> None:
    drawing = _new("a")
    # A soil drawing's profile: a sand on top, a soil of its own properties under it, the water
    # table in the sand.
    own = {**SAND, "soil": SOILS[SoilType.LOAM].model_dump(mode="json")}
    drawing["drawing"]["layers"][0]["material"] = SAND
    drawing["drawing"]["layers"][1]["material"] = own
    drawing["drawing"]["water_table"] = {"points_m": [[0.0, 1.0]], "smooth": True}
    _made(drawing)

    model = client.get("/modeling/profiles/a/model").json()

    assert model["drawing"]["layers"][0]["material"] == SAND
    table = np.array(model["drawn_water_table_m"])
    assert (
        table[0].tolist() == [drawing["drawing"]["span_m"][0], 1.0] and (table[:, 1] == 1.0).all()
    )
    # Each soil layer's soil as sigpipe names it (the half-space none), and their legend as it
    # colours them: a type's colour, then one of its own properties' in turn.
    soils = [soil_name(SoilType.SAND), soil_name(SOILS[SoilType.LOAM])]
    assert model["soil_names"] == {"layer 1": soils[0], "layer 2": soils[1]}
    assert list(model["soil_colors"].items()) == list(soil_colors(soils).items())
    # Its grid painted by the soils' rock physics under the water table, as the profile's files say.
    description, _ = read_profile_files(MODELING_DIR / "a" / RECORDS_FOLDER)
    ground = described_ground(description)
    assert isinstance(ground, DrawnGround)
    shear, compressional, density = ground_pictures(ground.grid, ground.drawing.cell_m)
    assert density is not None and (
        model["shear_velocity_picture"],
        model["compressional_velocity_picture"],
        model["density_picture"],
    ) == (
        shear.model_dump(mode="json"),
        compressional.model_dump(mode="json"),
        density.model_dump(mode="json"),
    )


def _not_drawn(profile: str) -> ProfileGround:
    """Modeled profile `profile`'s ground made two columns and a fault between them at x 4 m, as a
    profile modeled by code holds one (a changing ground): its stiff side's interfaces 3 and 7 m
    down."""
    stiff = layered((3.0, 4.0, 1_000.0), (300.0, 450.0, 900.0), (700.0, 1_000.0, 1_900.0), (1_800.0, 1_900.0, 2_100.0))  # fmt: skip
    fault = ProfileGround(
        change=LateralChange.FAULT, left=LAYERS, right=stiff, change_start_m=4.0, change_end_m=4.0
    )
    folder = MODELING_DIR / profile / RECORDS_FOLDER
    description, _ = read_profile_files(folder)
    save_yaml(description.replace(ground=ChangingGround(ground=fault)), folder / DESCRIPTION_FILE)
    return fault


def test_a_profile_over_a_ground_not_drawn_is_shown_by_its_columns() -> None:
    _made(_new("a"))
    fault = _not_drawn("a")

    reply = client.get("/modeling/profiles/a/model")

    assert reply.status_code == 200, reply.text
    model = reply.json()
    # No drawing, no soil: framed by its end shots (9 m past its receivers' ends) and a twentieth
    # of their 30 m past each, down to half as deep again past its deepest change.
    assert model["drawing"] is None and model["soil_names"] == {} == model["soil_colors"]
    assert (model["span_m"], model["depth_m"]) == ([-10.5, 22.5], 10.5)
    # Its grid there pictured and its boundaries drawn, as Visualization's views give them.
    grid, cell_m = shown_grid(fault, (-10.5, 22.5), 10.5)
    names = ("shear_velocity_picture", "compressional_velocity_picture", "density_picture")
    assert [model[name] for name in names] == [
        None if one is None else one.model_dump(mode="json")
        for one in ground_pictures(grid, cell_m)
    ]
    interfaces = ground_interfaces(fault, (-10.5, 22.5), 10.5).model_dump(mode="json")
    assert {name: model[name] for name in interfaces} == interfaces
    assert model["interface_pieces_m"][-1] == [[[4.0, 0.0], [4.0, 10.5]]]  # the fault
    # Its receivers and shots as the profile's files place them.
    assert model["receiver_positions_m"] == [float(i) for i in range(12)]
    assert model["shot_positions_m"] == list(shot_positions_m(PROFILE))

    # A ground risen above elevation 0, where the section begins: refused, saying why.
    risen = LAYERS.replace(position=Coordinate(x_m=0.0, y_m=0.0, z_m=2.0))
    folder = MODELING_DIR / "a" / RECORDS_FOLDER
    description, _ = read_profile_files(folder)
    save_yaml(description.replace(ground=ColumnGround(column=risen)), folder / DESCRIPTION_FILE)
    reply = client.get("/modeling/profiles/a/model")
    assert reply.status_code == 422 and "above elevation 0" in reply.json()["detail"]


def test_a_modeled_profiles_shots_runs_are_listed_and_each_drawn_from_its_own_mesh(
    modeling_folder: Path,
) -> None:
    # Profiles modeled by code, as PACo's library's are, their ground one column all along: one run
    # models their three shots, folded (in its own frame, the same at each shot), laid along the
    # profile at the first, every shot it models where it stands; in plane strain under C-PML one
    # side of the shot, spun about it (sigpipe's axisymmetric runs, by code alone) that side then
    # its mirror.
    for profile, description in (("b", PROFILE), ("c", SPUN)):
        shots = _modeled_by_code(profile, description)
        folded = MODELING_DIR / profile / RECORDS_FOLDER / MESH_FOLDER
        assert client.get(f"/modeling/profiles/{profile}/meshes").json() == dict.fromkeys(
            shots, "all_shots"
        )
        drawn = client.get(f"/modeling/profiles/{profile}/meshes/all_shots/drawn").json()
        model = client.get(f"/modeling/profiles/{profile}/model").json()
        _assert_drawn(drawn, MeshedRun.load(folded / "all_shots.hdf5"), model)
        assert drawn["folded"] is True
        assert [x for x, _ in drawn["shot_positions_m"]] == pytest.approx(shot_positions_m(PROFILE))

    # A drawing's, in plane strain: a run a shot, at that shot along the profile; each shot's run
    # listed in the shots' order.
    drawing = _new("a")
    shots = _made(drawing)
    each_shots = dict(zip(shots, ("shot1", "shot2", "shot3"), strict=True))
    meshes = MODELING_DIR / "a" / RECORDS_FOLDER / MESH_FOLDER
    listed = client.get("/modeling/profiles/a/meshes").json()
    assert listed == each_shots and list(listed) == shots
    drawn = client.get("/modeling/profiles/a/meshes/shot2/drawn").json()
    model = client.get("/modeling/profiles/a/model").json()
    _assert_drawn(drawn, MeshedRun.load(meshes / "shot2.hdf5"), model)
    assert drawn["folded"] is False
    assert [x for x, _ in drawn["shot_positions_m"]] == pytest.approx(
        [shot_positions_m(PROFILE)[1]]
    )

    # A run whose mesh was not kept (its profile modeled before PAC kept them) is said so; none
    # other.
    (meshes / "shot3.hdf5").unlink()
    reply = client.get("/modeling/profiles/a/meshes/shot3/drawn")
    # In the page's words: no run's name of sigpipe's.
    assert reply.status_code == 404
    assert reply.json()["detail"] == (
        "Profile a was modeled before PAC kept meshes. Model it again to see its meshes."
    )
    # A profile without a drawing (a library's, modeled by a script): nothing to model it again
    # from.
    drawing_file = MODELING_DIR / "a" / DRAWING_FILE
    kept = drawing_file.read_bytes()
    drawing_file.unlink()
    assert client.get("/modeling/profiles/a/meshes/shot3/drawn").json()["detail"] == (
        "Profile a was modeled before PAC kept meshes. It has no drawing, so only a script can "
        "model it again."
    )
    drawing_file.write_bytes(kept)
    assert client.get("/modeling/profiles/a/meshes/shot9/drawn").status_code == 404

    # The profile's own runs alone, each read from the profile's folder: no other file, none outside
    # it, no name but one of the folder's own. Their files are served none: they lie in the
    # profile's folder, in data/modeling (the page draws each mesh itself).
    (meshes / "notes.txt").write_text("the user's", encoding="utf-8")
    (meshes / "outside.msh").symlink_to(modeling_folder / "layers.yaml")
    (meshes / "outside.hdf5").symlink_to(modeling_folder / "layers.yaml")
    assert client.get("/modeling/profiles/a/meshes").json() == each_shots
    assert client.get("/modeling/profiles/a/meshes/outside/drawn").status_code == 404
    assert client.get("/modeling/profiles/a/meshes/.shot1/drawn").status_code == 422
    for file in ("notes.txt", "shot1.msh", "shot1.png", "shot1.hdf5"):
        assert client.get(f"/modeling/profiles/a/meshes/{file}").status_code == 404, file

    # A file named as none of the profile's runs (another's, put there) is no shot's mesh.
    shutil.copy(meshes / "shot1.msh", meshes / "shots_10_m_down.msh")
    assert client.get("/modeling/profiles/a/meshes").json() == each_shots

    # Stacey's condition: its absorbing edges marked, no element in absorbing layers.
    drawing["profile"]["specfem2d"]["absorbing_boundary"] = "stacey"
    _made(drawing)
    drawn = client.get("/modeling/profiles/a/meshes/shot1/drawn").json()
    model = client.get("/modeling/profiles/a/model").json()
    _assert_drawn(drawn, MeshedRun.load(meshes / "shot1.hdf5"), model)
    assert drawn["absorbing_elements"] == [] and drawn["absorbing_boundary_edges"]


def _assert_drawn(drawn: dict[str, Any], run: MeshedRun, model: dict[str, Any]) -> None:
    """`drawn` (a run's mesh as the page draws it) is `run`'s, on the profile whose `model` the
    Model tab draws: laid along the profile at its shot (a folded run's, the same at each shot it
    models, at the first) and down (depth, its z negated), an axisymmetric run's side then that
    side's mirror across the shot, to the millimetre: its edges as the editor draws a shot's
    (mesh_lines), each element's corners and Vs at its center GLL point, its absorbing layers'
    elements (C-PML) or edges (Stacey's), its top (the mesh's surface points), the shots it models
    where they stand (its source the first), the profile's receivers where they stand, the frame its
    nodes span and the Model tab's frame."""
    mesh = run.mesh
    sides = (1.0, -1.0) if mesh.axisymmetric else (1.0,)  # r along the profile, then the other way
    node_count, element_count = len(mesh.node_positions_m), len(mesh.element_nodes)
    shots_m = [model["shot_positions_m"][i] for i in run.shot_indices]
    laid_m = shots_m[0] if run.folded else run.shot_position_m
    lines = mesh_lines(mesh, laid_m, run.absorbing_boundary)
    assert drawn["lines"] == lines.model_dump(mode="json")
    elements = mesh.element_nodes.tolist()
    if mesh.axisymmetric:  # the mirror's, counterclockwise across the shot
        elements += (mesh.element_nodes[:, [1, 0, 3, 2]] + node_count).tolist()
    assert drawn["element_nodes"] == elements
    assert drawn["shear_velocities_m_per_s"] == pytest.approx(
        np.tile(center_values(mesh.shear_velocities_m_per_s), len(sides))
    )
    cpml = run.absorbing_boundary == "c-pml"
    layers = sorted(mesh.pml_regions[:, 0].tolist()) if cpml else []
    assert drawn["absorbing_elements"] == [
        element + side * element_count for side in range(len(sides)) for element in layers
    ]
    stacey = run.absorbing_boundary == "stacey"  # a section's: no Stacey's condition spun
    edges = mesh.absorbing_edges[:, 1:3].tolist() if stacey else []
    assert drawn["absorbing_boundary_edges"] == edges
    assert drawn["absorbing_boundary"] == run.absorbing_boundary

    def placed(points_m: np.ndarray) -> np.ndarray:
        return np.column_stack((points_m[:, 0] + laid_m, 0.0 - points_m[:, 1]))

    source_m = placed(run.source_position_m[None])[0]
    shot_places_m = np.array(drawn["shot_positions_m"])
    assert shot_places_m == pytest.approx(np.array([[x, source_m[1]] for x in shots_m]), abs=1e-3)
    assert shot_places_m[0] == pytest.approx(source_m, abs=1e-3)
    # The profile's receivers (its ground's surface at elevation 0 here), each station of a run of
    # one shot standing at one of them (a folded run's are distances from each shot, not places).
    receivers_m = np.array(drawn["receiver_positions_m"])
    assert receivers_m == pytest.approx(
        np.column_stack((model["receiver_positions_m"], model["receiver_depths_m"])), abs=1e-3
    )
    for station_m in () if run.folded else placed(run.station_positions_m):
        assert np.abs(receivers_m - station_m).max(axis=1).min() < 1e-3, station_m
    surface_m = mesh.surface_points_m
    if mesh.axisymmetric:  # the mirror's from its end to the axis, then the side's
        surface_m = np.vstack((surface_m[:0:-1] * [-1.0, 1.0], surface_m))
    assert drawn["surface_m"] == pytest.approx(placed(surface_m), abs=1e-3)
    nodes_m = placed(np.vstack([mesh.node_positions_m * [side, 1.0] for side in sides]))
    assert drawn["span_m"] == pytest.approx([nodes_m[:, 0].min(), nodes_m[:, 0].max()], abs=1e-3)
    assert drawn["depth_m"] == pytest.approx(nodes_m[:, 1].max(), abs=1e-3)
    assert drawn["ground_span_m"] == pytest.approx(model["span_m"], abs=1e-3)
    assert drawn["ground_depth_m"] == pytest.approx(model["depth_m"], abs=1e-3)


def test_a_profiles_modeling_keeps_its_runs_waves_each_shot_played_from_its_runs(
    specfem_runs: list[runs.Run],
) -> None:
    # A drawing's profile: a run a shot (shot1 to shot3), each dumping its waves as it models them;
    # each run's waves kept once, its shot's read from them at its place and its time in its
    # record (sigpipe's shot_waves), frame by frame.
    drawing = _new("a")
    drawing["profile"]["noise"]["clean"] = False  # each shot at the time given in its record
    drawing["profile"]["shots"]["times_s"] = [0.0, 0.01, 0.025]
    records = _made(drawing)

    runs_kept = {record: f"shot{number}" for number, record in enumerate(records, 1)}
    assert [len(run.frame_steps) for run in specfem_runs] == [VIEW_FRAME_COUNT] * 3
    folder = MODELING_DIR / "a" / WAVEFIELDS_FOLDER
    assert sorted(path.name for path in folder.iterdir()) == sorted(
        [*(f"{run}.hdf5" for run in runs_kept.values()), SHOT_RUNS_FILE]
    )
    assert _kept("a") == runs_kept
    assert client.get("/modeling/profiles/a/wavefields").json() == records
    description, drawn = read_profile_files(MODELING_DIR / "a" / RECORDS_FOLDER)
    lead_s = description.source.wavelet.lead_time_s
    assert len({shot.time_s for shot in drawn.shots}) == 3  # each shot at its time in its record
    # The film within its record: no frame past its last sample, at the duration drawn.
    sampling_hz = description.record.sampling_frequency_hz
    last_sample_s = description.record.duration_s
    cut = 0
    for shot in drawn.shots:
        view = Wavefield.load(run_waves_file(MODELING_DIR / "a", runs_kept[shot.record]))
        axes = client.get(f"/modeling/profiles/a/wavefields/{shot.record}").json()
        assert axes["positions_m"] == pytest.approx(view.positions_m + shot.position_m, abs=1e-9)
        assert axes["elevations_m"] == pytest.approx(view.elevations_m, abs=1e-9)
        times_s = view.times_s + shot.time_s - lead_s
        within = times_s <= last_sample_s + 0.5 / sampling_hz
        assert axes["times_s"] == pytest.approx(times_s[within], abs=1e-12)
        assert axes["frame_count"] == within.sum()
        cut += VIEW_FRAME_COUNT - within.sum()
        frame = client.get(f"/modeling/profiles/a/wavefields/{shot.record}/frames/7").json()
        assert frame["time_s"] == pytest.approx(axes["times_s"][7], abs=1e-12)
        for name in ("vertical_amplitudes", "horizontal_amplitudes"):
            amplitudes = np.array(frame[name], dtype=float)  # null: NaN
            np.testing.assert_array_equal(amplitudes, getattr(view, name)[7])
    assert cut > 0  # the later shots' runs reach past their records' ends
    for outside in (-1, VIEW_FRAME_COUNT):
        reply = client.get(f"/modeling/profiles/a/wavefields/{records[0]}/frames/{outside}")
        assert reply.status_code == 404, outside


def test_a_ground_that_changes_keeps_each_shots_runs_waves_the_air_above_null() -> None:
    drawing = _new("a")
    drawing["drawing"]["surface"] = {"points_m": [[0.0, 1.0], [11.0, 0.5]]}  # air above it

    records = _made(drawing)

    # A run each shot, named as its mesh, its waves its shot's: each shot's run as its meshes say.
    assert _kept("a") == {record: f"shot{number}" for number, record in enumerate(records, 1)}
    assert _kept("a") == client.get("/modeling/profiles/a/meshes").json()
    frame = client.get(f"/modeling/profiles/a/wavefields/{records[1]}/frames/7").json()
    vertical = np.array(frame["vertical_amplitudes"], dtype=float)
    assert None in frame["vertical_amplitudes"][0] and np.nanmax(np.abs(vertical)) > 0  # a ring


def test_a_profile_modeled_before_pac_kept_its_waves_gets_a_shots_by_its_run_again(
    specfem_runs: list[runs.Run],
) -> None:
    # A profile modeled by code (no waves kept), spun about its shots (sigpipe's axisymmetric runs,
    # by code alone), its ground one column all along: one run models its three shots.
    first, second, third = _modeled_by_code("a", SPUN)
    specfem_runs.clear()
    assert client.get("/modeling/profiles/a/wavefields").json() == []
    reply = client.get(f"/modeling/profiles/a/wavefields/{second}")
    assert reply.status_code == 404 and "modeled before PAC kept" in reply.json()["detail"]

    reply = client.post("/jobs/wavefield", json={"drawing": "a", "record": second})

    assert reply.status_code == 202, reply.text
    assert (reply.json()["kind"], reply.json()["target"]) == ("wavefield", f"a/{second}")
    job = _ended(reply.json())
    assert job["state"] == "succeeded" and job["errors"] == [], job
    # Its run alone (one SPECFEM2D run), the one that models the three shots: each one's waves.
    assert [len(run.frame_steps) for run in specfem_runs] == [VIEW_FRAME_COUNT]
    assert _kept("a") == dict.fromkeys((first, second, third), "all_shots")
    assert client.get("/modeling/profiles/a/wavefields").json() == [first, second, third]
    assert client.get(f"/modeling/profiles/a/wavefields/{third}/frames/0").status_code == 200

    # In plane strain, a drawing's: a run a shot, the shot's alone modeled again.
    drawing = _new("b")
    _ended(client.post("/jobs/modeling", json={"name": "b"} | drawing).json())
    _modeled_before_waves("b")
    records = [record["name"] for record in client.get("/profiles/b").json()["records"]]
    reply = client.post("/jobs/wavefield", json={"drawing": "b", "record": records[1]})
    assert _ended(reply.json())["state"] == "succeeded"
    assert _kept("b") == {records[1]: "shot2"}
    assert client.get("/modeling/profiles/b/wavefields").json() == [records[1]]


def test_a_shots_waves_are_kept_over_the_frame_the_profiles_model_is_shown_in() -> None:
    # A profile over a ground not drawn, its runs' sections far past its profile and deeper: a
    # shot's waves kept over its model's frame (-10.5 to 22.5 m, 10.5 m down), each edge's nearest
    # point past it with them.
    shot = _made(_new("a"))[1]
    _not_drawn("a")
    _modeled_before_waves("a")

    assert _rerun(shot)["state"] == "succeeded"

    axes = client.get(f"/modeling/profiles/a/wavefields/{shot}").json()
    positions_m, elevations_m = axes["positions_m"], axes["elevations_m"]
    spacing_m = positions_m[1] - positions_m[0]  # along as down
    assert -10.5 - spacing_m < positions_m[0] <= -10.5
    assert 22.5 - spacing_m < positions_m[-1] < 22.5 + spacing_m
    assert elevations_m[0] == pytest.approx(0.0)
    assert -10.5 - spacing_m < elevations_m[-1] < -10.5 + spacing_m


def test_a_stopped_run_modeled_again_leaves_the_waves_kept_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second, third = _made(_new("a"))  # a run a shot
    kept = run_waves_file(MODELING_DIR / "a", "shot1").read_bytes()
    (MODELING_DIR / "a" / WAVEFIELDS_FOLDER / "shot2.hdf5").unlink()  # its waves to model again
    began = threading.Event()
    monkeypatch.setattr(shots, "simulate", _held(began))

    for shot in (first, second):
        began.clear()
        job = client.post("/jobs/wavefield", json={"drawing": "a", "record": shot}).json()
        assert began.wait(10)
        client.post(f"/jobs/{job['id']}/stop")
        assert _ended(job)["state"] == "stopped", shot

    assert run_waves_file(MODELING_DIR / "a", "shot1").read_bytes() == kept
    assert not run_waves_file(MODELING_DIR / "a", "shot2").exists()
    assert client.get("/modeling/profiles/a/wavefields").json() == [first, third]


def test_a_profile_a_shot_or_waves_that_are_not_there_are_404() -> None:
    drawing = _new("a")  # begun, its profile not modeled
    routes = ("model", "meshes", "meshes/all_shots.png", "wavefields", "wavefields/1.mseed")
    for profile in ("a", "nowhere"):
        for route in (*routes, "wavefields/1.mseed/frames/0"):
            assert client.get(f"/modeling/profiles/{profile}/{route}").status_code == 404, (
                profile,
                route,
            )
        rerun = {"drawing": profile, "record": "1.mseed"}
        assert client.post("/jobs/wavefield", json=rerun).status_code == 404
    shot, *others = _made(drawing)
    # No shot of the profile's, even one named as a record but for its suffix.
    for other in ("9.mseed", f"{Path(shot).stem}.other"):
        rerun = {"drawing": "a", "record": other}
        assert client.post("/jobs/wavefield", json=rerun).status_code == 404, other
        assert client.get(f"/modeling/profiles/a/wavefields/{other}").status_code == 404, other
    # Its waves not kept: a profile modeled before PAC kept them, or its run's view gone.
    (MODELING_DIR / "a" / WAVEFIELDS_FOLDER / "shot1.hdf5").unlink()
    for route in (f"wavefields/{shot}", f"wavefields/{shot}/frames/0"):
        assert client.get(f"/modeling/profiles/a/{route}").status_code == 404, route
    assert client.get("/modeling/profiles/a/wavefields").json() == others
    # A name not of its folder's own refused.
    assert client.get("/modeling/profiles/.a/model").status_code == 422


def test_a_profiles_waves_whose_list_does_not_read_are_422_the_reason_said() -> None:
    shot = _made(_new("a"))[0]
    (MODELING_DIR / "a" / WAVEFIELDS_FOLDER / SHOT_RUNS_FILE).write_text('{"runs": [1]}')

    for route in ("wavefields", f"wavefields/{shot}", f"wavefields/{shot}/frames/0"):
        reply = client.get(f"/modeling/profiles/a/{route}")
        assert reply.status_code == 422, route
        assert "runs" in reply.json()["detail"], route


NUMBER = {"type": "number"}


@pytest.mark.parametrize(
    ("model", "field", "dimension_count", "item"),
    [
        ("ProfileModel", "drawn_interfaces_m", 3, NUMBER),
        ("ProfileModel", "shape_pieces_m", 4, NUMBER),
        ("Preview", "interface_pieces_m", 4, NUMBER),
        ("MeshLines", "positions_m", 2, NUMBER),
        ("MeshLines", "absorbing_edges", 2, NUMBER),
        ("ProfileModel", "drawn_surface_m", 2, NUMBER),
        ("Preview", "drawn_water_table_m", 2, NUMBER),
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
