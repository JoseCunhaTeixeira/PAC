"""A run as PACo's old workflow wrote one, for the end-to-end tests (e2e/processing.spec.ts): a
copy of run <run> of the processing folder <processing> (the stored profile `shots` processed in
active mode) with each shot's own trigger and mute, a window's own shots and band, the images of
the window lengths it tried and its record, workflow.json (tests/assistant_runs.py). Says its
folder (<profile>/<run_id>)."""

import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # PAC's folder: its tests' helpers

from tests.assistant_runs import old_workflow_run


def main(processing: Path, run: str) -> None:
    source = processing / run
    # A run's id as sigpipe names them (its time and four hex digits), the newest.
    folder = source.parent / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-e2e1"
    old_workflow_run(source, folder)
    print(f"{source.parent.name}/{folder.name}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
