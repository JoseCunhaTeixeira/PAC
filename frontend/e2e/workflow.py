"""A run as PACo's workflow writes one, for the end-to-end tests (e2e/processing.spec.ts): a copy
of run <run> of the processing folder <processing> (the stored profile `shots` processed in active
mode) with each shot's own trigger and mute, a window's own shots and band, a window length tried
beside the run's own with their images, and the record of the workflow's choices, each with its
reason (tests/workflow.py). Says its folder (<profile>/<run_id>)."""

import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # PAC's folder: its tests' helpers

from tests.workflow import own_shots_and_window


def main(processing: Path, run: str) -> None:
    source = processing / run
    # A run's id as sigpipe names them (its time and four hex digits), the newest.
    folder = source.parent / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-e2e1"
    own_shots_and_window(source, folder)
    print(f"{source.parent.name}/{folder.name}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
