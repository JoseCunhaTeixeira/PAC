from pydantic import BaseModel, Field, NonNegativeInt

from sigpipe.algorithms.inversion.seismic.parameters import InversionParameters


class InversionRunConfig(BaseModel):
    folder: str
    positions: list[float] = Field(min_length=1)
    modes: list[NonNegativeInt] = Field(min_length=1)
    parameters: InversionParameters  # sigpipe's: the one inversion schema of PAC and PACo
    n_workers: int = Field(gt=0)
