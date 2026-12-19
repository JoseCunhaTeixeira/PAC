"""PAC's file of what the assistant's sets try (data/settings/assistant_choices.yaml): written once
where missing, PACo's values commented out; read and saved through /agent/choices, PACo's own
model taking the values, those differing from PACo's written uncommented alone."""

import re
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from paco.assistant.choices import Choices, choices, read_choices
from paco.settings import get_settings

from pac import agent, assistant_choices
from pac.api.main import app

client = TestClient(app)
PACOS = read_choices(None)
DUMPED = PACOS.model_dump(mode="json")


@pytest.fixture(autouse=True)
def _from_no_file() -> Iterator[None]:
    """Each test from no file of PAC's; after it, the file as PAC keeps it (written where missing,
    PACo's values commented out), for PACo's settings, pointed at it by a conversation's start,
    refuse a file that is not there; and PACo's settings read anew."""
    assistant_choices.FILE.unlink(missing_ok=True)
    yield
    assistant_choices.FILE.unlink(missing_ok=True)
    assistant_choices.write_where_needed()
    get_settings.cache_clear()


def _own(text: str) -> list[str]:
    """The lines of `text` giving a value: those not commented out."""
    return [line for line in text.splitlines() if line and not line.startswith("#")]


def test_pac_writes_its_assistant_choices_when_it_starts() -> None:
    with TestClient(app):
        assert assistant_choices.FILE.is_file()


def test_pac_writes_an_earlier_pacs_file_in_todays_lines_when_it_starts_its_values_kept() -> None:
    # An earlier PAC's file: its header of the time, no line for a key it did not know
    # (place_count), and a value of its own.
    assistant_choices.FILE.parent.mkdir(parents=True, exist_ok=True)
    assistant_choices.FILE.write_text(
        "# What the assistant tries.\n\nmute_cone_widening: 3.5\n", encoding="utf-8"
    )

    with TestClient(app):
        written = assistant_choices.FILE.read_text(encoding="utf-8")

    assert written.startswith(assistant_choices.HEADER)
    assert re.search(r"^#place_count: ", written, re.MULTILINE)
    assert _own(written) == ["mute_cone_widening: 3.5"]


def test_pacs_assistant_choices_are_pacos_commented_out_each_one_uncommented_in_pacos_place() -> (
    None
):
    assistant_choices.write_where_needed()

    written = assistant_choices.FILE.read_text(encoding="utf-8")
    listed = [
        line[1:].partition(":")[0] for line in written.splitlines() if re.match(r"#\w+:", line)
    ]
    assert sorted(listed) == sorted(Choices.model_fields)
    agent._use_pacs_folders()  # pyright: ignore[reportPrivateUsage]  # PACo reads PAC's file
    assert choices() == PACOS
    # Each line valid alone, its # removed: PACo's value, until changed.
    assistant_choices.FILE.write_text(
        re.sub(r"^#(\w+:)", r"\1", written, flags=re.M), encoding="utf-8"
    )
    assert choices() == PACOS
    changed = written.replace("#mute_cone_widening: 1.5", "mute_cone_widening: 2.0")
    assistant_choices.FILE.write_text(changed, encoding="utf-8")
    assert choices() == PACOS.replace(mute_cone_widening=2.0)
    # Written once: the user's file kept.
    assistant_choices.write_where_needed()
    assert assistant_choices.FILE.read_text(encoding="utf-8") == changed


def test_the_choices_read_are_pacos_until_changed() -> None:
    body = client.get("/agent/choices").json()

    assert body["values"] == body["defaults"] == DUMPED


def test_saved_choices_are_written_uncommented_alone_shortest_first_and_read_by_paco(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given = DUMPED | {"window_receiver_counts": [29, 5, 5, 47], "mute_cone_widening": 2.0}

    body = client.put("/agent/choices", json=given).json()

    written = assistant_choices.FILE.read_text(encoding="utf-8")
    assert _own(written) == ["window_receiver_counts: [5, 29, 47]", "mute_cone_widening: 2.0"]
    assert body["values"] == DUMPED | {
        "window_receiver_counts": [5, 29, 47],
        "mute_cone_widening": 2.0,
    }
    assert body["defaults"] == DUMPED
    monkeypatch.setenv("PACO_ASSISTANT_CHOICES_FILE", str(assistant_choices.FILE))
    get_settings.cache_clear()
    assert choices() == PACOS.replace(window_receiver_counts=(5, 29, 47), mute_cone_widening=2.0)


def test_a_small_number_saved_is_read_back_a_number() -> None:
    given = DUMPED | {"selection_thresholds": [None, 0.00001]}

    client.put("/agent/choices", json=given)

    assert client.get("/agent/choices").json()["values"]["selection_thresholds"] == [None, 1e-05]


def test_choices_saved_as_pacos_leave_every_value_commented() -> None:
    client.put("/agent/choices", json=DUMPED | {"mute_cone_widening": 2.0})

    client.put("/agent/choices", json=DUMPED)

    saved = assistant_choices.FILE.read_text(encoding="utf-8")
    assistant_choices.FILE.unlink()
    assistant_choices.write_where_needed()
    assert saved == assistant_choices.FILE.read_text(encoding="utf-8")


def test_a_value_paco_refuses_is_said_at_its_key_and_nothing_is_written() -> None:
    client.get("/agent/choices")  # the file written
    before = assistant_choices.FILE.read_text(encoding="utf-8")
    fastest = DUMPED["standard_mute_max_velocity_m_per_s"]

    refused = client.put("/agent/choices", json=DUMPED | {"window_receiver_counts": [2]})
    crossed = client.put(
        "/agent/choices", json=DUMPED | {"standard_mute_min_velocity_m_per_s": fastest}
    )

    assert refused.status_code == crossed.status_code == 422
    # At its key, the value first (then the list it leaves empty: pydantic counts what passed).
    reasons = refused.json()["detail"]
    assert reasons[0]["loc"] == ["body", "window_receiver_counts", 0]
    assert {tuple(one["loc"][:2]) for one in reasons} == {("body", "window_receiver_counts")}
    assert assistant_choices.FILE.read_text(encoding="utf-8") == before


def test_a_file_broken_by_hand_is_said_naming_it_and_its_key() -> None:
    assistant_choices.FILE.parent.mkdir(parents=True, exist_ok=True)
    assistant_choices.FILE.write_text("widenning: 2\n", encoding="utf-8")

    refused = client.get("/agent/choices")

    assert refused.status_code == 422
    said = refused.json()["detail"]
    assert "assistant_choices.yaml" in said and "widenning" in said


def test_pacos_values_written_over_a_file_broken_by_hand() -> None:
    assistant_choices.FILE.parent.mkdir(parents=True, exist_ok=True)
    assistant_choices.FILE.write_text("widenning: 2\n", encoding="utf-8")

    reset = client.delete("/agent/choices")

    assert reset.status_code == 200
    assert reset.json()["values"] == reset.json()["defaults"] == DUMPED
    assert _own(assistant_choices.FILE.read_text(encoding="utf-8")) == []
