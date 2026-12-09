"""The Petrophysical inversion page's data: the Silex models it inverts with (SilexModel), a
run's windows inverted (PetroInversionRunConfig), and their soils along the line
(PetroGridPlot)."""

from typing import Literal

from pydantic import Field

from pac.models.request import Request
from sigpipe.objects.grounds.petro_model import PetroGrid
from sigpipe.objects.inversion.silex import SilexCard
from sigpipe.objects.model import Model

type SilexModelSource = Literal["bundled", "imported"]


class PetroInversionRunConfig(Request):
    folder: str
    positions_m: list[float] = Field(min_length=1)
    model_name: str
    workers: int = Field(gt=0)


class PetroGridPlot(Model):
    """A run's soils along the line as the Visualization page plots them: sigpipe's PetroGrid
    (`grid`) and its soils' legend (`soil_colors`: sigpipe's soil_colors of the grid's soil_names,
    each soil's colour, in the legend's order)."""

    grid: PetroGrid
    soil_colors: dict[str, str]


class SilexModel(Model):
    """A Silex model the petro page can invert with: where it comes from, and what it was trained
    on (its card, which names it)."""

    source: SilexModelSource
    card: SilexCard
