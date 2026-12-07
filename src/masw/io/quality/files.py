"""A run's files as the Quality views read them: its folder and manifest (run.json), the values
its preset gave each stage, each window's picked fundamental mode and window.json (the records it
stacks), the line's geometry (where every receiver and every shot of the profile lies), and the
line's products as sigpipe saved them."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from masw.io.paths import output_folder
from sigpipe.dataio.dispersion.picks import load_curves
from sigpipe.dataio.run import RunManifest, xmid_of
from sigpipe.dataio.run.products import LineProduct, load_product
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.window import Window

MANIFEST_FILE = "run.json"
WINDOW_FILE = "window.json"
NOT_SAVED = "Not saved: the run's Measure saves it."


class NeedsMeasuring(Exception):
    """What a view reads, not saved, that only the run's Measure saves: a line's product not saved
    since the run's windows changed (a run from before its line's products, or one another
    program wrote since), a window's chains or a record's spectra saved before they were. Not a
    ValueError: the API answers it as itself (masw.api.main), not as a run or a unit missing."""

    def __init__(self) -> None:
        super().__init__(NOT_SAVED)


def pac_inverted(config: Path, unit: str) -> bool:
    """Whether PAC's last inversion job in the run, as its configuration `config` says, inverted
    window `unit`."""
    if not config.exists():
        return False
    positions = json.loads(config.read_text(encoding="utf-8")).get("positions") or ()
    return any(abs(float(one) - xmid_of(unit)) < 1e-6 for one in positions)


def folder_path(folder: str) -> Path:
    """Output folder `folder`; raises ValueError when there is none."""
    path = output_folder(folder)
    if not path.is_dir():
        raise ValueError(f"Output folder not found: {folder}")
    return path


def line_product[P: LineProduct](folder: str, kind: type[P]) -> P:
    """Run `folder`'s `kind` as sigpipe saved it (load_product); raises ValueError when there is
    no such run, NeedsMeasuring when its windows changed since."""
    product = load_product(folder_path(folder), kind)
    if product is None:
        raise NeedsMeasuring
    return product


def read_manifest(folder: Path) -> RunManifest | None:
    """The run's manifest; None for a folder of the older layout, which has none."""
    path = folder / MANIFEST_FILE
    return (
        RunManifest.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None
    )


# The farthest distance older runs recorded for none (an older sigpipe's stand-in).
FORMER_UNBOUNDED_M = 1_000.0


def shot_distances(windowing: Mapping[str, Any]) -> tuple[float, float | None]:
    """The distances from a window's middle its shots lie within: the nearest (0 for none), the
    farthest (None for none, as an older run's 1000 m)."""
    near, far = windowing.get("min_distance"), windowing.get("max_distance")
    farthest = None if far is None or float(far) >= FORMER_UNBOUNDED_M else float(far)
    return (0.0 if near is None else float(near)), farthest


def preset_stage(manifest: RunManifest | None, stage: str) -> dict[str, Any]:
    """The values the run's pipelines received for one stage of its preset (windowing, dispersion...)."""
    if manifest is None:
        return {}
    values: object = manifest.preset.model_dump(mode="json").get(stage)
    return cast(dict[str, Any], values) if isinstance(values, dict) else {}


def merged(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """`base` with `overrides` on it, nested dictionaries merged key by key."""
    result = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merged(result[key], cast(dict[str, Any], value))
        else:
            result[key] = value
    return result


def fundamental(window: Path) -> DispersionCurve | None:
    """The window's picked fundamental mode, mode 0 of its wave; None when none is picked."""
    return next((curve for curve in load_curves(window) if curve.mode == 0), None)


def read_window(window: Path) -> Window | None:
    """The records window folder `window` stacks, as the run built it; None without its
    window.json."""
    path = window / WINDOW_FILE
    return Window.load(path) if path.exists() else None


@dataclass(frozen=True)
class Line:
    """The profile's geometry along the line."""

    receivers: tuple[float, ...]  # every receiver's x, in order
    sources: dict[str, float]  # each record's source x, by file name; none for a passive line


def line_geometry(manifest: RunManifest) -> Line:
    """The line of the run's profile, as the run read it (its run.json)."""
    profile = manifest.profile
    return Line(
        receivers=tuple(receiver.x for receiver in profile.receivers),
        sources={
            record.name: record.source.x for record in profile.records if record.source is not None
        },
    )
