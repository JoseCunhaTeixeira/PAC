from pydantic import Field

from masw.models.request import Request


class PetroInversionRunConfig(Request):
    folder: str
    positions_m: list[float] = Field(min_length=1)
    model_name: str
    workers: int = Field(gt=0)
