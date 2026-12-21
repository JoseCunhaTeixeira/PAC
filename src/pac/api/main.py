"""PAC's API: the app its pages call (FastAPI), its routers by page; a run's file of another
version said one way (409), a run not measured yet another (404); the chat's conversations ended
as PAC stops; matplotlib on its Agg backend."""

import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from importlib.metadata import version as _pkg_version

import matplotlib

# Force the non-interactive Agg backend before any module imports pyplot.
# FastAPI runs synchronous endpoints (e.g. dispersion picking, which plots
# and saves a PNG on every pick) in a worker thread, not the process's main
# thread. matplotlib's default backend can be TkAgg, which creates Tk
# objects tied to whichever thread made them; when those objects are later
# garbage-collected from a different thread (or after no Tk main loop is
# running), Tk raises "main thread is not in main loop". Agg has no
# GUI/main-loop concept, so it has no such thread affinity.
matplotlib.use("Agg")

import anyio.to_thread
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from sigpipe.running.workers import one_thread_each

from pac import agent_settings, assistant_choices
from pac.agent import sessions
from pac.api.routers import (
    agent,
    dispersion,
    inversion,
    jobs,
    modeled_profiles,
    modeling,
    petro_inversion,
    presets,
    profiles,
    runs,
    visualization,
)
from pac.io.paths import FileUnreadable
from pac.io.quality.files import NeedsMeasuring
from pac.logging_config import setup_logging
from pac.models.modeling import Machine
from pac.runners.modeling import machine

logger = logging.getLogger(__name__)
# How long PAC waits at shutdown for its conversations to end (their transcripts saved) and
# PACo's job to stop, in all.
SHUTDOWN_S = 60.0

# One thread in each process of PAC's jobs (numpy's BLAS, OpenMP, TensorFlow's pools), set
# before the first pool starts: the workers asked are the cores a job takes.
one_thread_each()

__version__ = _pkg_version("PAC")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    setup_logging()
    # The agent's settings its page saved, over compose's; the assistant's choices, PAC's file of
    # them there to change.
    agent_settings.load()
    assistant_choices.write_where_needed()
    logger.info("PAC API starting")
    yield
    logger.info("PAC API shutting down")
    # The agent's conversations ended before the process, their transcripts saved, and PACo's
    # job stopped.
    if left := await anyio.to_thread.run_sync(sessions.shut, SHUTDOWN_S):
        logger.warning("Still ending at shutdown: %s", ", ".join(left))


app = FastAPI(title="PAC API", version=__version__, lifespan=lifespan)

# The browser's address of the frontend, localhost or 127.0.0.1 (as a dev server bound to it says).
_cors_origins = [
    origin.strip()
    for origin in os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Answers compressed for a browser that takes them so: a modeled profile's model holds each cell's
# values (megabytes of JSON, tens of kilobytes compressed); figures and streams as they are.
app.add_middleware(GZipMiddleware, compresslevel=6)

app.include_router(profiles.router)
app.include_router(presets.router)
app.include_router(jobs.router)
app.include_router(runs.router)
app.include_router(dispersion.router)
app.include_router(inversion.router)
app.include_router(petro_inversion.router)
app.include_router(visualization.router)
app.include_router(modeling.router)
app.include_router(modeled_profiles.router)
app.include_router(agent.router)


@app.exception_handler(NeedsMeasuring)
def needs_measuring(_request: Request, exc: NeedsMeasuring) -> JSONResponse:
    """What a view reads, not saved, that only the run's Measure saves: not found, said so, for
    the view to show the Measure button in its place."""
    return JSONResponse(status_code=404, content={"detail": str(exc), "needs_measuring": True})


@app.exception_handler(FileUnreadable)
def file_unreadable(_request: Request, exc: FileUnreadable) -> JSONResponse:
    """A run's file from an earlier PAC, wherever it is read: refused, said to be converted."""
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/machine")
def get_machine() -> Machine:
    """What the machine offers every page's jobs: its cores, the most workers a job takes, and
    SPECFEM2D's programs, which a profile's modeling needs."""
    return machine()
