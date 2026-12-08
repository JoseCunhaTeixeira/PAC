from pydantic import Field, NonNegativeInt

from masw.models.request import Request
from sigpipe.objects.inversion.inversion import AnyPrior, Sampling


class InversionRunConfig(Request):
    folder: str
    positions_m: list[float] = Field(min_length=1)
    modes: list[NonNegativeInt] = Field(min_length=1)
    prior: AnyPrior  # sigpipe's: the one inversion schema of PAC and PACo
    sampling: Sampling
    workers: int = Field(gt=0)
