from pydantic import BaseModel, Field, NonNegativeInt

from sigpipe.objects.inversion.inversion import AnyPrior, Sampling


class InversionRunConfig(BaseModel):
    folder: str
    positions: list[float] = Field(min_length=1)
    modes: list[NonNegativeInt] = Field(min_length=1)
    prior: AnyPrior  # sigpipe's: the one inversion schema of PAC and PACo
    sampling: Sampling
    n_workers: int = Field(gt=0)
