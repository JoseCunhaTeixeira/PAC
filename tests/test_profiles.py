"""The profiles PAC's processing pages read (pac.io.profiles): the field profiles of the records
folder and the synthetic ones its drawings modeled, each found by its name alone and listed with its
records; a name both hold, or none, refused. PACo's chat lists the same, on PAC's folders."""

import shutil
from pathlib import Path

import anyio
import pytest
from fastapi.testclient import TestClient
from mcp import Client
from mcp.types import CallToolResult
from paco.server import server
from paco.settings import get_settings
from sigpipe.applications.profile.modeling import DESCRIPTION_FILE
from sigpipe.objects.model import save_yaml

from pac import agent
from pac.api.main import app
from pac.io.drawings import RECORDS_FOLDER
from pac.io.paths import RECORDS_DIR
from pac.io.profiles import listed_profiles, load_profile, profile_folder, record_kinds
from pac.presets import new_profile

client = TestClient(app)


def _synthetic(modeling_folder: Path, name: str) -> Path:
    """Drawing `name`'s records: a copy of the field profile shots, with a profile's file, as a
    modeling writes them."""
    folder = modeling_folder / name / RECORDS_FOLDER
    shutil.copytree(RECORDS_DIR / "shots", folder)
    save_yaml(new_profile(), folder / DESCRIPTION_FILE)
    return folder


def test_a_field_profile_is_found_in_the_records_folder() -> None:
    assert profile_folder("shots") == RECORDS_DIR / "shots"
    assert load_profile("shots")[1].name == "shots"
    assert client.get("/profiles/shots").json()["name"] == "shots"


def test_a_synthetic_profile_is_found_in_its_drawings_folder_named_as_the_drawing(
    modeling_folder: Path,
) -> None:
    folder = _synthetic(modeling_folder, "modeled")

    path, profile = load_profile("modeled")

    assert profile_folder("modeled") == path == folder and profile.name == "modeled"
    assert client.get("/profiles/modeled").json()["name"] == "modeled"


def test_a_name_both_hold_is_refused_its_records_none(modeling_folder: Path) -> None:
    _synthetic(modeling_folder, "shots")
    assert record_kinds()["shots"] is None
    said = "exists as a field profile and as a drawing's synthetic records. Rename one of them."
    with pytest.raises(ValueError, match=said):
        profile_folder("shots")
    reply = client.get("/profiles/shots")
    assert reply.status_code == 404 and said in reply.json()["detail"]


def test_a_name_no_profile_has_is_refused_in_plain_words(modeling_folder: Path) -> None:
    _synthetic(modeling_folder, "modeled")
    (modeling_folder / "drawn").mkdir()  # a drawing whose records are not modeled
    for name in ("missing", "drawn", "../records", "modeled/records"):
        with pytest.raises(ValueError) as refused:
            profile_folder(name)
        assert str(refused.value) == f"No profile named {name}."


def test_the_profiles_are_listed_with_their_records(modeling_folder: Path) -> None:
    _synthetic(modeling_folder, "modeled")
    _synthetic(modeling_folder, "another")
    (modeling_folder / "drawn").mkdir()
    # A records folder without its profile's file is no profile modeled (as Modeling's Visualization
    # says).
    shutil.copytree(RECORDS_DIR / "shots", modeling_folder / "half" / RECORDS_FOLDER)
    assert client.get("/modeling/profiles/half/model").status_code == 404

    assert client.get("/profiles").json() == [
        {"name": "noise", "record_kind": "field"},
        {"name": "shots", "record_kind": "field"},
        {"name": "another", "record_kind": "synthetic"},
        {"name": "modeled", "record_kind": "synthetic"},
    ]
    assert record_kinds() == {
        "noise": "field",
        "shots": "field",
        "another": "synthetic",
        "modeled": "synthetic",
    }


def test_pacos_chat_lists_the_profiles_pac_lists(
    modeling_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A synthetic profile beside the field ones; two drawings whose profile is not modeled, no
    # profile: one with no records, one with its records but not its profile's file. PACo's folders
    # elsewhere, holding a profile of their own, read once already.
    _synthetic(modeling_folder, "synthetic_a")
    (modeling_folder / "drawing_b").mkdir()
    shutil.copytree(RECORDS_DIR / "shots", modeling_folder / "half_d" / RECORDS_FOLDER)
    shutil.copytree(RECORDS_DIR / "shots", tmp_path / "elsewhere_c")
    for name in ("RECORDS", "MODELING", "PROCESSING", "SILEX_MODELS"):
        monkeypatch.setenv(f"PACO_{name}_DIR", str(tmp_path))
    get_settings.cache_clear()
    assert get_settings().records_dir == tmp_path

    agent._use_pacs_folders()  # pyright: ignore[reportPrivateUsage]  # as a conversation starts
    # PAC's guide too, which the chat reads.
    assert get_settings().guide_file == agent.GUIDE_FILE

    async def listed() -> CallToolResult:
        async with Client(server) as tools:
            return await tools.call_tool("profiles", {})

    result = anyio.run(listed)
    assert not result.is_error and result.structured_content is not None, result
    # PAC's profiles, in its order, each with its records' kind (a list comes wrapped, as MCP
    # structures one: {"result": [...]}).
    found = [(one["name"], one["record_kind"]) for one in result.structured_content["result"]]
    assert found == [(one.name, one.record_kind) for one in listed_profiles()]
    assert [name for name, _ in found] == ["noise", "shots", "synthetic_a"]
