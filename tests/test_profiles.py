"""The profiles PAC's processing pages read (pac.io.profiles): the field profiles of the records
folder and the synthetic ones its drawings made, each found by its name alone and listed with its
records; a name both hold, or none, refused."""

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sigpipe.applications.line.modeling import DESCRIPTION_FILE
from sigpipe.objects.model import save_yaml

from pac.api.main import app
from pac.io.drawings import RECORDS_FOLDER
from pac.io.paths import RECORDS_DIR
from pac.io.profiles import load_profile, profile_folder, record_kinds
from pac.presets import new_line

client = TestClient(app)


def _synthetic(modeling_folder: Path, name: str) -> Path:
    """Drawing `name`'s records: a copy of the field profile shots, with a line's file, as a line
    made writes them."""
    folder = modeling_folder / name / RECORDS_FOLDER
    shutil.copytree(RECORDS_DIR / "shots", folder)
    save_yaml(new_line(), folder / DESCRIPTION_FILE)
    return folder


def test_a_field_profile_is_found_in_the_records_folder() -> None:
    assert profile_folder("shots") == RECORDS_DIR / "shots"
    assert load_profile("shots")[1].name == "shots"
    assert client.get("/profiles/shots").json()["name"] == "shots"


def test_a_synthetic_profile_is_found_in_its_drawings_folder_named_as_the_drawing(
    modeling_folder: Path,
) -> None:
    folder = _synthetic(modeling_folder, "made")

    path, profile = load_profile("made")

    assert profile_folder("made") == path == folder and profile.name == "made"
    assert client.get("/profiles/made").json()["name"] == "made"


def test_a_name_both_hold_is_refused_its_records_none(modeling_folder: Path) -> None:
    _synthetic(modeling_folder, "shots")
    assert record_kinds()["shots"] is None
    said = "exists as a field profile and as a drawing's synthetic records. Rename one of them."
    with pytest.raises(ValueError, match=said):
        profile_folder("shots")
    reply = client.get("/profiles/shots")
    assert reply.status_code == 404 and said in reply.json()["detail"]


def test_a_name_no_profile_has_is_refused_naming_the_profiles(modeling_folder: Path) -> None:
    _synthetic(modeling_folder, "made")
    (modeling_folder / "drawn").mkdir()  # a drawing whose records are not made
    for name in ("missing", "drawn", "../records", "made/records"):
        with pytest.raises(ValueError) as refused:
            profile_folder(name)
        said = f"Unknown profile '{name}'. Available profiles: noise, shots, made."
        assert str(refused.value) == said


def test_the_profiles_are_listed_with_their_records(modeling_folder: Path) -> None:
    _synthetic(modeling_folder, "made")
    _synthetic(modeling_folder, "another")
    (modeling_folder / "drawn").mkdir()
    # A records folder without its line's file is no line made (as Modeling's Visualization says).
    shutil.copytree(RECORDS_DIR / "shots", modeling_folder / "half" / RECORDS_FOLDER)
    assert client.get("/modeling/lines/half/model").status_code == 404

    assert client.get("/profiles").json() == [
        {"name": "noise", "record_kind": "field"},
        {"name": "shots", "record_kind": "field"},
        {"name": "another", "record_kind": "synthetic"},
        {"name": "made", "record_kind": "synthetic"},
    ]
    assert record_kinds() == {
        "noise": "field",
        "shots": "field",
        "another": "synthetic",
        "made": "synthetic",
    }
