"""Who made a window's curves: an automatic picker, or a person (masw.bookkeeping.origin). The
records name each mode with its wave (mode_name: rayleigh_0)."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from masw.bookkeeping.origin import (
    AUTO_FILE,
    EDITS_FILE,
    Origin,
    auto_at,
    curve_origin,
    edited_at,
    hand_modes,
    mark_auto,
    mark_edited,
    pick_origin,
)
from sigpipe.applications.line.picking import CURVES_FILE, load_curves
from sigpipe.objects.acquisition.acquisition import UNKNOWN_ACQUISITION
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionCurves


def _origin(window: Path, mode: int, picked_at: datetime | None = None) -> Origin:
    """Who made the curve of Rayleigh waves' mode `mode` in window folder `window`."""
    return curve_origin(window, wave_type="rayleigh", mode=mode, picked_at=picked_at)


def _picked(window: Path, modes: tuple[int, ...]) -> None:
    """Window folder `window` given a curve of each of `modes`, as its picks."""
    curves = tuple(
        DispersionCurve(
            frequencies_hz=np.array([10.0, 20.0]),
            velocities_m_per_s=np.array([300.0, 250.0]),
            wave_type="rayleigh",
            velocity_type="phase",
            mode=mode,
            acquisition=UNKNOWN_ACQUISITION,
        )
        for mode in modes
    )
    DispersionCurves(curves=curves).save(window / CURVES_FILE)


def test_the_records_name_each_mode_with_its_wave(tmp_path: Path) -> None:
    mark_auto(tmp_path, wave_type="love", modes=(0, 1))
    mark_edited(tmp_path, wave_type="love", mode=1)

    assert set(json.loads((tmp_path / AUTO_FILE).read_text())["modes"]) == {"love_0", "love_1"}
    assert set(json.loads((tmp_path / EDITS_FILE).read_text())["modes"]) == {"love_1"}
    # Another wave's mode 0: not picked.
    assert auto_at(tmp_path, wave_type="rayleigh", mode=0) is None
    assert edited_at(tmp_path, wave_type="rayleigh", mode=1) is None


def test_a_higher_mode_picked_automatically_is_automatic_until_changed_by_hand(
    tmp_path: Path,
) -> None:
    mark_auto(tmp_path, wave_type="rayleigh", modes=(0, 1))
    assert _origin(tmp_path, 1) == "auto"
    mark_edited(tmp_path, wave_type="rayleigh", mode=1)
    assert _origin(tmp_path, 1) == "hand"
    assert _origin(tmp_path, 0) == "auto"


def test_a_curve_nobody_changed_by_hand_is_a_programs(tmp_path: Path) -> None:
    # No record at all: a run from before the records, or a program that keeps none (PACo's).
    assert _origin(tmp_path, 0) == "auto"
    # The automatic pick of mode 0 says nothing of mode 1, which nobody changed by hand either.
    mark_auto(tmp_path, wave_type="rayleigh", modes=(0,))
    assert _origin(tmp_path, 1, datetime.now(UTC)) == "auto"


def test_a_curve_changed_by_hand_with_no_automatic_pick_known_is_a_persons(
    tmp_path: Path,
) -> None:
    mark_edited(tmp_path, wave_type="rayleigh", mode=1)
    assert _origin(tmp_path, 1) == "hand"


def test_marking_some_modes_keeps_the_others_times(tmp_path: Path) -> None:
    mark_auto(tmp_path, wave_type="rayleigh", modes=(0, 1))
    first = auto_at(tmp_path, wave_type="rayleigh", mode=1)
    mark_auto(tmp_path, wave_type="rayleigh", modes=(0,))
    again = auto_at(tmp_path, wave_type="rayleigh", mode=0)
    assert auto_at(tmp_path, wave_type="rayleigh", mode=1) == first
    assert again is not None and first is not None and again >= first


def test_an_older_automatic_record_stands_for_mode_0_alone(tmp_path: Path) -> None:
    at = datetime.now(UTC) - timedelta(minutes=5)
    (tmp_path / AUTO_FILE).write_text(json.dumps({"picked_at": at.isoformat()}), encoding="utf-8")
    assert auto_at(tmp_path, wave_type="rayleigh", mode=0) == at
    assert auto_at(tmp_path, wave_type="rayleigh", mode=1) is None


def test_a_mode_changed_by_hand_after_its_automatic_pick_is_the_persons(tmp_path: Path) -> None:
    picked = datetime.now(UTC) - timedelta(hours=1)

    assert _origin(tmp_path, 0, picked) == "auto"
    mark_edited(tmp_path, wave_type="rayleigh", mode=1)
    # Mode 1, with no automatic pick of its own, is a person's; mode 0, left as it was picked
    # automatically, stays its own.
    assert _origin(tmp_path, 1, picked) == "hand"
    assert _origin(tmp_path, 0, picked) == "auto"
    mark_edited(tmp_path, wave_type="rayleigh", mode=0)
    assert _origin(tmp_path, 0, picked) == "hand"
    # Picked automatically again afterwards: the picker's again.
    assert _origin(tmp_path, 0, datetime.now(UTC) + timedelta(seconds=1)) == "auto"


def test_an_older_record_without_modes_stands_for_every_mode(tmp_path: Path) -> None:
    before = datetime.now(UTC) - timedelta(minutes=5)
    (tmp_path / EDITS_FILE).write_text(
        json.dumps({"edited_at": before.isoformat()}), encoding="utf-8"
    )

    mark_edited(tmp_path, wave_type="rayleigh", mode=1)

    # Mode 0's change by hand, from the older record, is kept beside mode 1's.
    assert edited_at(tmp_path, wave_type="rayleigh", mode=0) == before
    edited = edited_at(tmp_path, wave_type="rayleigh", mode=1)
    assert edited is not None and edited > before


def test_the_modes_a_person_picked_are_the_windows_hand_modes(tmp_path: Path) -> None:
    _picked(tmp_path, (0, 1, 2))
    mark_auto(tmp_path, wave_type="rayleigh", modes=(0, 1))
    mark_edited(tmp_path, wave_type="rayleigh", mode=1)

    # Mode 0 stays the picker's; mode 1 was changed by hand after its automatic pick; mode 2,
    # which nobody changed by hand, is a program's too.
    assert hand_modes(tmp_path) == {1}


def test_a_window_without_picks_has_no_hand_modes(tmp_path: Path) -> None:
    assert hand_modes(tmp_path) == set()


def test_a_window_of_higher_modes_alone_is_a_persons_once_one_is_changed_by_hand(
    tmp_path: Path,
) -> None:
    _picked(tmp_path, (1, 2))
    assert pick_origin(tmp_path, load_curves(tmp_path), {}) == "auto"

    mark_edited(tmp_path, wave_type="rayleigh", mode=2)

    assert pick_origin(tmp_path, load_curves(tmp_path), {}) == "hand"
