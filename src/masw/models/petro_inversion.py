from pydantic import BaseModel, ConfigDict, Field

from masw.models.request import Request
from sigpipe.objects.grounds.petro_model import PetroGrid


class PetroInversionRunConfig(Request):
    folder: str
    positions_m: list[float] = Field(min_length=1)
    model_name: str
    workers: int = Field(gt=0)


class PetroGridPlot(BaseModel):
    """A run's soils along the line as the Visualization page plots them: sigpipe's PetroGrid
    (`grid`) and its soils' legend (`soil_colors`: sigpipe's soil_colors of the grid's soil_names,
    each soil's colour, in the legend's order)."""

    model_config = ConfigDict(frozen=True)

    grid: PetroGrid
    soil_colors: dict[str, str]
