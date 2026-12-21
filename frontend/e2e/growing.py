"""A run as sigpipe's profile runner leaves it while it computes it, for the end-to-end tests
(e2e/processing.spec.ts): a copy of run <run> of the processing folder <processing>, its first
window finished (tests/growing.py), then held by sigpipe's computing as the runner holds it. Says
its folder (<profile>/<run_id>) once held; each "finish" read on stdin finishes its next window,
"end" the others and the run (its run.json saying it completed), its lock then let go; each said
done by a line."""

import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # PAC's folder: its tests' helpers

from sigpipe.applications.profile.folder import MANIFEST_FILE, computing
from tests.growing import computed_so_far, finish_window


def main(processing: Path, run: str) -> None:
    source = processing / run
    # A run's id as sigpipe names them (its time and four hex digits), the newest.
    folder = source.parent / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-e2e0"
    manifest = computed_so_far(source, folder, 1)
    finished = 1
    with computing(folder):
        print(f"{source.parent.name}/{folder.name}", flush=True)
        for line in sys.stdin:
            if line.strip() == "finish":
                finished += 1
                finish_window(folder, manifest, finished)
                print("finished", flush=True)
                continue
            for count in range(finished + 1, len(manifest.windows) + 1):
                finish_window(folder, manifest, count)
            manifest.replace(run_id=folder.name).save(folder / MANIFEST_FILE)
            break
    print("ended", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
