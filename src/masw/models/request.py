from pydantic import BaseModel, ConfigDict


class Request(BaseModel):
    """The base of PAC's request bodies: a field they do not know is refused (a 422 naming it), as
    sigpipe's objects refuse theirs, never dropped by a form of an older PAC."""

    model_config = ConfigDict(extra="forbid")
