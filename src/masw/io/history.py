"""A window's seismic or petrophysical inversion done again by hand in PAC replaces all it had
of it: its earlier attempts' archived results are set aside with sigpipe's `forget`. A curve
changed in PAC keeps the window's picks, its history (sigpipe.dataio.run.origin tells whose each
curve is now), and sets aside what was made of the older curve, which the new one makes wrong:
the seismic inversion that inverted it and, the fundamental mode's, the soil column."""

import logging
import threading
from contextlib import AbstractContextManager
from pathlib import Path

from sigpipe.base.dispersion_curve import Mode
from sigpipe.dataio.dispersion.loading import load_dispersion_curves
from sigpipe.dataio.dispersion.picks import pseudo_sections, save_picks_figures
from sigpipe.dataio.run.history import Stage, forget
from sigpipe.dataio.run.products import save_product
from sigpipe.dataio.run.writing import RunBusy, run_lock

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
    history. The stages forgotten."""
    run_folder, unit = window.parent, window.name
    later: list[Stage] = []
    if _inverted(window, mode):
        forget(run_folder, unit, "inversion", later=False)
        later.append("inversion")
    if mode.number == 0 and any(window.glob("PetroInversion_*")):
        forget(run_folder, unit, "petro_inversion", later=False)
        later.append("petro_inversion")
    redraw_picks(run_folder)
    return tuple(later)


# One redraw of a run's picks figures at a time.
_PICKS_FIGURES = threading.Lock()
# How long a page waits for a run another program writes, before it is refused.
WAIT_S = 5.0


def writing(run_folder: Path) -> AbstractContextManager[None]:
    """`run_folder` held while PAC writes it: shared with PAC's other pages and jobs, a writer
    of its own kept out meanwhile (sigpipe's run_lock). Raises RunBusy, saying so, while one
    writes it."""
    return run_lock(run_folder, "PAC", shared=True, wait_s=WAIT_S)


def redraw_picks(run_folder: Path) -> threading.Thread:
    """The run's pseudo-sections of its picked curves saved again (sigpipe's pseudo_sections)
    and their figures drawn from them (save_picks_figures), in a thread: the pick's answer does
    not wait for them. Not while another program writes the run: it saves them itself."""

    def draw() -> None:
        with _PICKS_FIGURES:
            try:
                with writing(run_folder):
                    product = pseudo_sections(run_folder)
                    save_product(run_folder, product)
                    save_picks_figures(run_folder, product)
            except RunBusy:
                logger.info("The picks' figures of %s left to its writer", run_folder)
            except Exception:
                logger.exception("Could not draw the picks' figures of %s", run_folder)

    thread = threading.Thread(target=draw, daemon=True)
    thread.start()
    return thread


def _inverted(window: Path, mode: Mode) -> bool:
    """Whether `window`'s seismic inversion inverted `mode`'s curve: its models' curves hold that
    mode (the forward model labels them by number); an inversion whose curves cannot tell, as if
    it did."""
    if not any(window.glob("SeismicInversion_*")):
        return False
    for path in sorted(window.glob("SeismicInversion_DispersionCurves_0000_*.csv")):
        try:
            (curves,) = load_dispersion_curves([path])
        except OSError, ValueError:
            continue
        return any(curve.mode.number == mode.number for curve in curves)
    return True
