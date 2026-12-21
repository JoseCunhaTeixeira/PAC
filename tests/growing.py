"""A run as sigpipe's profile runner leaves it while it computes it, made of a computed run: its
windows that finished listed in its run.json, its end None, the others' outputs staged (sigpipe's
STAGING) beside their window.json; and each window finished as the runner finishes one. PAC's
tests read such a run, its end-to-end tests watch one grow (e2e/growing.py)."""

import shutil
from pathlib import Path

from sigpipe.applications.profile.folder import WINDOW_FILE
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from sigpipe.running.stopping import STAGING, commit


def computed_so_far(run_folder: Path, folder: Path, finished: int) -> RunManifest:
    """A copy of run `run_folder` at `folder` (its run's id, the folder's name) as the profile
    runner leaves it while it computes it, its first `finished` windows done; `run_folder`'s
    manifest, whose windows finish_window finishes."""
    shutil.copytree(run_folder, folder)
    manifest = RunManifest.load(run_folder / MANIFEST_FILE)
    for window in manifest.windows[finished:]:
        staged = folder / window.folder / STAGING
        staged.mkdir()
        for entry in list(staged.parent.iterdir()):
            if entry.name not in (WINDOW_FILE, STAGING):
                entry.replace(staged / entry.name)
    _listing(folder, manifest, finished)
    return manifest


def finish_window(folder: Path, manifest: RunManifest, count: int) -> None:
    """Window `count` (from 1) of `manifest`'s finished in run `folder` as the profile runner
    finishes one: its outputs committed, then run.json rewritten listing it."""
    commit(folder / manifest.windows[count - 1].folder)
    _listing(folder, manifest, count)


def _listing(folder: Path, manifest: RunManifest, finished: int) -> None:
    """Run `folder`'s run.json as the profile runner writes it while the run grows: `manifest`'s
    first `finished` windows, its end and its finish None, its run's id its folder's name."""
    manifest.replace(
        run_id=folder.name,
        windows=manifest.windows[:finished],
        ended=None,
        finished_at=None,
    ).save(folder / MANIFEST_FILE)
