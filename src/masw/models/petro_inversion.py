from pydantic import BaseModel, Field


class PetroInversionRunConfig(BaseModel):
    folder: str
    positions_m: list[float] = Field(min_length=1)
    model_name: str
    workers: int = Field(gt=0)
