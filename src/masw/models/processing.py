from pydantic import Field

from masw.models.request import Request
from sigpipe.applications.line.processing import LineProcessing


class ProcessingRequest(Request):
    """A profile processed by a line's processing (sigpipe.applications.line.processing: its mode,
    its windows and its steps, the one schema of PAC's forms), on `workers` processes."""

    profile: str
    processing: LineProcessing
    workers: int = Field(default=1, gt=0)
