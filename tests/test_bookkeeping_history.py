"""A window's history in a run (pac.bookkeeping.history): the changes made to its results, each in
its own record; a stage done again, or a curve changed, leaving nothing older of what was made of
it in place, kept aside in its replaced/ folder, and the other windows' and stages' history kept."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from sigpipe.applications.profile.folder import REPLACED_FOLDER

from pac.bookkeeping.history import (
    ATTEMPTS_FOLDER,
    CHANGES_FILE,
    Change,
    curve_changed,
    forget,
    read_changes,
    record_change,
    redone,
)


def _run(tmp_path: Path) -> Path:
    """A run whose window xmid_5.00 was picked, inverted twice (the first attempt archived) and
    given a soil column; and a neighbour, xmid_6.50, inverted."""
    run = tmp_path / "run"
    for unit in ("xmid_5.00", "xmid_6.50"):
        window = run / unit
        window.mkdir(parents=True)
        (window / "DispersionImage_0000.hdf5").write_text("image", encoding="utf-8")
        (window / "DispersionCurves_0000.json").write_text("picks", encoding="utf-8")
        (window / "DispersionCurves_Report_0000.json").write_text("{}", encoding="utf-8")
        (window / "SeismicInversion_Result_0000.hdf5").write_text("models", encoding="utf-8")
        (window / "SeismicInversion_Chains_0000.json").write_text("best", encoding="utf-8")
    window = run / "xmid_5.00"
    (window / "PetroInversion_Model_0000.json").write_text("soil", encoding="utf-8")
    archive = window / ATTEMPTS_FOLDER / "1_inversion"
    archive.mkdir(parents=True)
    (archive / "SeismicInversion_Result_0000.hdf5").write_text("first models", encoding="utf-8")
    (run / "SeismicInversion_VelocitySection_0000.png").write_text("section", encoding="utf-8")
    (run / "petro_inversion_config.json").write_text("{}", encoding="utf-8")
    return run


def _replaced(window: Path, stage: str) -> Path:
    """The one folder the window's replaced files of `stage` were set aside in."""
    (folder,) = (
        one for one in (window / REPLACED_FOLDER).iterdir() if one.name.partition("_")[2] == stage
    )
    return folder


def test_an_inversion_done_again_forgets_the_windows_earlier_ones(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"

    # The inversion alone: the petrophysical inversion reads the picks, not the models.
    forget(window, "inversion", results=False)

    # Its archived attempt forgotten; its picks, soil column and its neighbour's untouched.
    assert not (window / ATTEMPTS_FOLDER).exists()
    assert (window / "PetroInversion_Model_0000.json").exists()
    assert (window / "SeismicInversion_Result_0000.hdf5").exists()
    assert (run / "SeismicInversion_VelocitySection_0000.png").exists()
    # Kept all the same: the archive set aside.
    archived = _replaced(window, "inversion") / ATTEMPTS_FOLDER / "1_inversion"
    assert (archived / "SeismicInversion_Result_0000.hdf5").read_text(
        encoding="utf-8"
    ) == "first models"


def test_forgetting_a_stage_leaves_the_attempts_of_another_alone(tmp_path: Path) -> None:
    # An older agent's attempts, <n>_<stage>: the seismic inversion's name ends the soil column's.
    window = tmp_path / "xmid_5.00"
    for name in ("1_inversion", "2_petro_inversion"):
        (window / ATTEMPTS_FOLDER / name).mkdir(parents=True)

    forget(window, "inversion", results=False)

    assert [path.name for path in (window / ATTEMPTS_FOLDER).iterdir()] == ["2_petro_inversion"]


def test_an_inversion_redone_sets_its_archive_aside_with_what_it_replaced(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"
    aside = f"{REPLACED_FOLDER}/20261208-100000-000000_inversion"
    (window / aside).mkdir(parents=True)
    (window / aside / "SeismicInversion_Result_0000.hdf5").write_text("replaced", encoding="utf-8")

    redone(window, "inversion", aside)

    # The new result in place; the earlier attempt beside what the new one replaced.
    assert (window / "SeismicInversion_Result_0000.hdf5").read_text(encoding="utf-8") == "models"
    assert not (window / ATTEMPTS_FOLDER).exists()
    assert (window / aside / ATTEMPTS_FOLDER / "1_inversion").is_dir()
    assert [path.name for path in (window / REPLACED_FOLDER).iterdir()] == [Path(aside).name]


def test_picks_changed_by_hand_erase_what_was_made_of_the_old_ones(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"

    # The fundamental mode's curve changed: the seismic inversion that inverted it, and the soil
    # column made of it.
    forgotten = curve_changed(window, 0)

    assert forgotten == ("inversion", "petro_inversion")
    # The picks stay (the page that changed them saved them), and the image they were read on.
    left = {path.name for path in window.iterdir()}
    assert left == {
        "DispersionImage_0000.hdf5",
        "DispersionCurves_0000.json",
        "DispersionCurves_Report_0000.json",
        REPLACED_FOLDER,
    }
    # What was made of the old picks, set aside, each stage's apart.
    assert {path.name for path in _replaced(window, "inversion").iterdir()} == {
        ATTEMPTS_FOLDER,
        "SeismicInversion_Result_0000.hdf5",
        "SeismicInversion_Chains_0000.json",
    }
    assert {path.name for path in _replaced(window, "petro_inversion").iterdir()} == {
        "PetroInversion_Model_0000.json"
    }
    # The profile files left to whoever saves the profile again (applications.profile.products: its
    # products record what they were made of); the run's configuration kept.
    assert (run / "SeismicInversion_VelocitySection_0000.png").exists()
    assert (run / "petro_inversion_config.json").exists()
    assert (run / "xmid_6.50" / "SeismicInversion_Result_0000.hdf5").exists()


def test_a_higher_modes_change_leaves_the_soil_column_made_of_mode_0(tmp_path: Path) -> None:
    window = _run(tmp_path) / "xmid_5.00"

    forgotten = curve_changed(window, 1)

    # A result that cannot say what it inverted is forgotten as if it inverted the mode; the soil
    # column is made of the fundamental mode alone.
    assert forgotten == ("inversion",)
    assert (window / "PetroInversion_Model_0000.json").exists()


def test_each_windows_changes_are_its_own_record(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"
    lasso = Change(
        at=datetime(2026, 10, 24, 12, 4, tzinfo=UTC),
        stage="picking",
        how="lasso",
        mode=0,
        inputs={"lasso_vertices": [[5.0, 300.0], [30.0, 300.0], [30.0, 200.0]]},
        result={"point_count": 12, "band_hz": [5.0, 30.0]},
        aside="replaced/x_picking",
        later=("inversion",),
    )
    inverted = Change(
        at=datetime(2026, 10, 24, 12, 9, tzinfo=UTC), stage="inversion", how="inversion"
    )
    record_change(window, lasso)
    record_change(window, inverted)
    with (window / CHANGES_FILE).open("a", encoding="utf-8") as file:
        file.write('{"at": "2026-10-24T12:10')  # the last line, while written

    assert read_changes(window) == (lasso, inverted)
    assert read_changes(run / "xmid_6.50") == ()


def test_a_change_says_how_by_its_method_who_by_its_curves_origin() -> None:
    # Its method one of those PAC records (an older agent's tracker read in runs from before); no
    # name of who made it, which every change would say "user": a curve's origin says whose it is.
    at = datetime(2026, 10, 24, 12, 4, tzinfo=UTC)
    for how in ("lasso", "box", "auto", "delete", "inversion", "petro", "tracker"):
        Change(at=at, stage="picking", how=how)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValidationError, match="Input should be 'lasso'"):
        Change(at=at, stage="picking", how="lassoo")  # pyright: ignore[reportArgumentType]
    assert "actor" not in Change.model_fields


def test_a_changes_mode_is_a_number() -> None:
    at = datetime(2026, 10, 24, 12, 4, tzinfo=UTC)
    assert Change(at=at, stage="picking", how="lasso", mode=1).mode == 1
    for refused in ("M0", -1):
        with pytest.raises(ValidationError):
            Change(at=at, stage="picking", how="lasso", mode=refused)  # pyright: ignore[reportArgumentType]


def test_a_line_with_a_key_the_change_does_not_know_is_not_read(tmp_path: Path) -> None:
    at = datetime(2026, 10, 24, 12, 4, tzinfo=UTC)
    known = Change(at=at, stage="picking", how="lasso", mode=0)
    record_change(tmp_path, known)
    with (tmp_path / CHANGES_FILE).open("a", encoding="utf-8") as file:
        file.write('{"at": "2026-10-24T12:05:00Z", "stage": "picking", "how": "box", "who": 1}\n')

    with pytest.raises(ValidationError, match="who"):
        Change.model_validate_json(
            '{"at": "2026-10-24T12:05:00Z", "stage": "picking", "how": "box", "who": 1}'
        )
    assert read_changes(tmp_path) == (known,)
