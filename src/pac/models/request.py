"""The base of PAC's request bodies, how a body names a run (RunFolder) and the worker processes
a job takes (WorkerCount)."""

from typing import Annotated

from pydantic import AfterValidator, Field, StringConstraints
from sigpipe.objects.model import Model
from sigpipe.running.workers import core_count

# A run in a body: <profile>/<run_id>, as the pages name it, two names of their folders' own, or
# an older layout's <profile> alone (said to be converted, as every reader says it); no other
# spelling of the same folder (a job is matched to its run by it).
RUN_FOLDER_PATTERN = r"^[^/\\.][^/\\]*(/[^/\\.][^/\\]*)?$"
type RunFolder = Annotated[str, StringConstraints(pattern=RUN_FOLDER_PATTERN)]


def server_cores() -> int:
    """The cores this server may use (sigpipe's core_count: its cgroup's quota where lower than
    the machine's), one where not known: the most worker processes a job takes, as GET /machine
    serves them."""
    return core_count() or 1


def _within_cores(count: int) -> int:
    """`count` worker processes, refused over the cores this server may use (server_cores; not in
    the API's schema, which is every machine's)."""
    cores = server_cores()
    if count > cores:
        raise ValueError(f"at most the {cores} cores this server may use")
    return count


# A job's worker processes: one at least, the cores this server may use at most.
type WorkerCount = Annotated[int, Field(gt=0), AfterValidator(_within_cores)]


class Request(Model):
    """The base of PAC's request bodies: sigpipe's Model, a field they do not know refused (a 422
    naming it), as sigpipe's objects refuse theirs, never dropped by a form of an older PAC."""
