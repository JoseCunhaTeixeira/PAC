"""PAC's presets: the processing its forms start a line from in each mode; a passive-active
window's two sides stacked apart where they differ, then their images stacked."""

import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from sigpipe.applications.line.folder import IMAGE_FILE, STREAM_FILE, load_image
from sigpipe.applications.line.processing import ProcessingMode
from sigpipe.pipelines.steps.dispersion import StackImagesLinear

from pac.api.main import app
from pac.io.paths import PROCESSING_DIR, RECORDS_DIR
from pac.presets import preset

client = TestClient(app)


@pytest.mark.parametrize("mode", list(ProcessingMode))
def test_each_preset_reads_as_its_mode(mode: ProcessingMode) -> None:
    processing = preset(mode)

    assert processing.mode == mode and processing.windows.steps
    # Each record as recorded, detrended, saved for its windows and drawn: neither muted nor
    # filtered until a line asks.
    steps = [step.step for step in processing.records.steps]
    assert steps == ["DetrendConstant", "DetrendLinear", "Save", "Plot"]


def _run(profile: str, body: dict[str, Any]) -> Path:
    """The folder of `profile`'s run of processing `body`, once its job succeeded."""
    request = {"profile": profile, "processing": body, "workers": 2}
    job = client.post("/jobs/processing", json=request).json()
    for _ in range(600):
        job = client.get(f"/jobs/{job['id']}").json()
        if job["state"] not in ("queued", "running"):
            break
        time.sleep(0.5)
    assert job["state"] == "succeeded", job
    return PROCESSING_DIR / job["run"]


def _passive_active(*, stacked: bool = True) -> dict[str, Any]:
    """The passive-active preset on windows of 6 receivers every 3 (at 2.5, 5.5 and 8.5 m), its
    images' stack left out where not `stacked`."""
    line = preset(ProcessingMode.PASSIVE_ACTIVE)
    line = line.replace(windowing=line.windowing.replace(receiver_count=6, receiver_step=3))
    if not stacked:
        line = line.replace(windows=line.windows.without(StackImagesLinear))
    return line.model_dump(mode="json")


@pytest.fixture(scope="module")
def uneven() -> Iterator[tuple[Path, Path]]:
    """The shots' line with its fifth receiver 0.4 m farther along, processed passive-active with
    the preset and without its images' stack: the two runs' folders; the profile and its runs
    removed after."""
    name = "uneven-shots"
    folder = RECORDS_DIR / name
    shutil.copytree(RECORDS_DIR / "shots", folder)
    positions = folder / "receiver_positions.yaml"
    receivers = yaml.safe_load(positions.read_text(encoding="utf-8"))
    receivers[4]["x_m"] = 4.4
    positions.write_text(yaml.safe_dump(receivers), encoding="utf-8")
    try:
        yield _run(name, _passive_active()), _run(name, _passive_active(stacked=False))
    finally:
        shutil.rmtree(folder)
        shutil.rmtree(PROCESSING_DIR / name)


def test_an_uneven_passive_active_window_saves_one_image(uneven: tuple[Path, Path]) -> None:
    # The window at 2.5 m (receivers 0 to 5, the fifth off its spacing) has its traces at other
    # distances from its last receiver than from its first: the shot past the line, correlated
    # with its last receiver, and the one before it, with its first, are a stack each, their
    # images stacked into the one the window saves.
    stacked, _ = uneven

    images = sorted(path.name for path in (stacked / "xmid_2.50").glob("DispersionImage_*.hdf5"))
    assert images == [IMAGE_FILE]


def test_an_even_passive_active_windows_image_is_its_one_stacks(uneven: tuple[Path, Path]) -> None:
    # The window at 8.5 m (receivers 6 to 11, evenly spaced): one geometry, one stack, its image as
    # the preset without the images' stack makes it.
    stacked, alone = uneven

    assert load_image(stacked / "xmid_8.50") == load_image(alone / "xmid_8.50")


def test_an_uneven_windows_stacks_are_each_its_gather_on_its_virtual_source(
    uneven: tuple[Path, Path],
) -> None:
    # The window at 2.5 m holds a stack each geometry, in the order sigpipe saved them: the near
    # shot's on the window's first receiver, the far shot's on its last, each trace at its own
    # receiver; the even window at 8.5 m holds one.
    stacked, _ = uneven
    run = stacked.relative_to(PROCESSING_DIR).as_posix()

    near, far = client.get(f"/visualization/{run}/dispersion/2.5/gathers").json()
    (even,) = client.get(f"/visualization/{run}/dispersion/8.5/gathers").json()

    assert (near["name"], far["name"], even["name"]) == (
        STREAM_FILE,
        "Stream_0001.hdf5",
        STREAM_FILE,
    )
    assert near["source_position_m"] == min(near["positions_m"])
    assert far["source_position_m"] == max(far["positions_m"])
    assert sorted(near["positions_m"]) == sorted(far["positions_m"])


def test_an_uneven_windows_stacks_are_each_measured_from_its_virtual_source(
    uneven: tuple[Path, Path],
) -> None:
    # Each stack measured as sigpipe saved it, its report beside it (Stream_Report_0000.json,
    # Stream_Report_0001.json): on the window's card, apart from its image's and its curve's
    # measures, each with the virtual source it is taken on, the window's first receiver and its
    # last.
    stacked, _ = uneven
    run = stacked.relative_to(PROCESSING_DIR).as_posix()

    card = client.get(f"/visualization/{run}/dispersion/2.5/card").json()

    near, far = card["stacks"]
    assert (near["virtual_source"]["x_m"], far["virtual_source"]["x_m"]) == (0.0, 5.0)
    assert "snr_db" in {one["name"] for one in near["measures"]}
    assert [one["name"] for one in far["measures"]] == [one["name"] for one in near["measures"]]
    assert not [one for one in card["measures"] if one in near["measures"] + far["measures"]]
    # Each its own spectra, as sigpipe saved them beside it (TraceSpectra_0000, _0001).
    url = f"/visualization/{run}/dispersion/2.5/spectra"
    spectra = [client.get(url, params={"stack": stack}).json() for stack in (0, 1)]
    assert all(len(one["amplitudes"]) == len(one["positions_m"]) > 1 for one in spectra)
    assert spectra[0] != spectra[1] and spectra[0] == client.get(url).json()
    assert client.get(url, params={"stack": 2}).status_code == 404
