"""The Petrophysical inversion page's data: the Silex models it inverts with (SilexModel), a
run's windows inverted (PetroInversionRunConfig), and their soils along the profile
(PetroGridPlot)."""

from typing import Literal

from pydantic import Field
from sigpipe.objects.grounds.petro_model import PetroGrid
from sigpipe.objects.inversion.silex import SilexCard
from sigpipe.objects.model import Model

from pac.models.request import Request, RunFolder, WorkerCount

type SilexModelSource = Literal["bundled", "imported"]


class PetroInversionRunConfig(Request):
    folder: RunFolder
    positions_m: list[float] = Field(min_length=1)
    model_name: str
    workers: WorkerCount


class PetroGridPlot(Model):
    """A run's soils along the profile as the Visualization page plots them: sigpipe's PetroGrid
    (`grid`), its soils' legend (`soil_colors`: sigpipe's soil_colors of the grid's soil_names,
    each soil's colour, in the legend's order) and its N's (`coordination_number_colors`:
    sigpipe's coordination_number_colors of the grid's coordination_numbers, each class's colour,
    a cell's class sigpipe's coordination_number_classes)."""

    grid: PetroGrid
    soil_colors: dict[str, str]
    coordination_number_colors: dict[int, str]


class SilexModel(Model):
    """A Silex model the petro page can invert with: where it comes from, and what it was trained
    on (its card, which names it)."""

    source: SilexModelSource
    card: SilexCard
