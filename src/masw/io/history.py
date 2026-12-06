"""A window's seismic or petrophysical inversion done again by hand in PAC replaces all it had
of it: its earlier attempts' archived results are set aside with sigpipe's `forget`. A curve
changed in PAC keeps the window's picks, its history (sigpipe.dataio.run.origin tells whose each
curve is now), and sets aside what was made of the older curve, which the new one makes wrong:
the seismic inversion that inverted it and, the fundamental mode's, the soil column; once the
change is recorded, the line is saved again (line_changed)."""

import logging
import threading
from contextlib import AbstractContextManager
from pathlib import Path

from pydantic import ValidationError

from masw.io.paths import FileUnreadable
from sigpipe.dataio.inversion.files import predicted_path
from sigpipe.dataio.run.history import Stage, forget
from sigpipe.dataio.run.products import LineProduct
from sigpipe.dataio.run.writing import RunBusy, run_lock
from sigpipe.objects.dispersion import DispersionCurves, Mode
from sigpipe.runs.line import save_line, save_line_figures

logger = logging.getLogger(__name__)


def redone(window: Path, stage: Stage, aside: str | None = None) -> None:
    """`window`'s `stage` done again by hand, its new result in place: its earlier attempts at
    it forgotten, their archived results set aside with the results it replaced (`aside`, in the
    window, when it replaced some)."""
    into = window / aside if aside is not None else None
    forget(window.parent, window.name, stage, later=False, results=False, into=into)


def curve_changed(window: Path, mode: Mode) -> tuple[Stage, ...]:
    """`window`'s curve of `mode` picked again or deleted in PAC (by hand, or by PAC's automatic
    picking): what was made of the older curve forgotten, the seismic inversion that inverted
    that mode and the soil column (made of the fundamental mode); the window's picks kept, its
    history. The stages forgotten; the caller saves the line once the change is recorded
    (line_changed)."""
    run_folder, unit = window.parent, window.name
    later: list[Stage] = []
    if _inverted(window, mode):
        forget(run_folder, unit, "inversion", later=False)
        later.append("inversion")
    if mode.number == 0 and any(window.glob("PetroInversion_*")):
        forget(run_folder, unit, "petro_inversion", later=False)
        later.append("petro_inversion")
    return tuple(later)


# How long a page waits for a run another program writes, before it is refused.
WAIT_S = 5.0


def writing(run_folder: Path) -> AbstractContextManager[None]:
    """`run_folder` held while PAC writes it: shared with PAC's other pages and jobs, a writer
    of its own kept out meanwhile (sigpipe's run_lock). Raises RunBusy, saying so, while one
    writes it."""
    return run_lock(run_folder, "PAC", shared=True, wait_s=WAIT_S)


def line_changed(run_folder: Path) -> None:
    """Run `run_folder`'s line saved again where its windows changed (sigpipe's save_line), so a
    page's next read of it is current; its figures drawn from it in a thread, the answer not
    waiting for them. A window's file from an earlier PAC, which sigpipe does not read, raises
    FileUnreadable; a line that cannot be saved otherwise is logged: its pages say it is not
    saved."""
    try:
        saved = save_line(run_folder)
    except ValidationError as exc:
        raise FileUnreadable(f"A window's {exc.title} file") from exc
    except Exception:
        logger.exception("Could not save the line of %s", run_folder)
        return
    if saved:
        # Not a daemon, whichever thread answers the pick (the test client's workers are daemons,
        # uvicorn's are not): PAC's exit waits for the figures being drawn rather than cut them.
        threading.Thread(
            target=_draw,
            args=(run_folder, saved),
            name=f"line figures {run_folder.name}",
            daemon=False,
        ).start()


def _draw(run_folder: Path, kinds: tuple[type[LineProduct], ...]) -> None:
    """The figures of the line's `kinds` drawn from them as saved (sigpipe's save_line_figures);
    not while another program writes the run: it draws them itself."""
    try:
        with writing(run_folder):
            save_line_figures(run_folder, kinds)
    except RunBusy:
        logger.info("The line's figures of %s left to its writer", run_folder)
    except Exception:
        logger.exception("Could not draw the line's figures of %s", run_folder)


def _inverted(window: Path, mode: Mode) -> bool:
    """Whether `window`'s seismic inversion inverted `mode`'s curve: the curves its models predict
    hold that mode (the forward model labels them by number); an inversion whose curves cannot
    tell, as if it did."""
    if not any(window.glob("SeismicInversion_*")):
        return False
    for path in sorted(window.glob(predicted_path(window, "*").name)):
        try:
            curves = DispersionCurves.load(path).curves
        except OSError, ValueError:
            continue
        return any(curve.mode.number == mode.number for curve in curves)
    return True
