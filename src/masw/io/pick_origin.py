"""Who picked a window's curves, by sigpipe's rule (sigpipe.dataio.run.origin): automatically,
or a person in PAC, by hand. PAC records each change a person makes to a mode's curve and each
automatic pick of each mode."""

from collections.abc import Collection
from pathlib import Path

from sigpipe.base.dispersion_curve import Mode
from sigpipe.dataio.run.origin import M0, Origin, curve_origin

# How a curve was picked, in words.
PICKED: dict[Origin, str] = {"auto": "automatically", "hand": "by hand"}


def pick_origin(window: Path, modes: Collection[Mode]) -> Origin | None:
    """Who made the curves of window folder `window`, holding `modes` (none: None): its M0's
    maker; a person's when it holds higher modes alone."""
    if not modes:
        return None
    if M0 not in modes:
        return "hand"
    return curve_origin(window, M0, None)
