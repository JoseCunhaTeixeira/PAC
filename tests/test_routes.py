"""PAC's routes, the interface a page or a script reads: each thing named one way in every path,
each router's routes under its one prefix, every job started one way, no route nothing calls, no
router importing another (what they share is in a module of pac.api that is no router), and what a
route cannot do answered as what it is (a file not there refused, a disk's failure the server's)."""

import ast
import re
from pathlib import Path
from typing import Any, get_args

import pytest
from fastapi import APIRouter, HTTPException
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from pac.api import main
from pac.api.answers import answered
from pac.api.main import app
from pac.models.jobs import JobKind

client = TestClient(app)

ROUTERS = Path(main.__file__).parent / "routers"

# Every word a path names a thing by, each one thing: a profile, one of its records, a run
# (<profile>/<run_id>), a window by its middle, a window length PACo's workflow tried (its
# receivers), a curve's mode (or a processing's, sigpipe's word for both), a drawing, a mesh's
# file, a frame of a shot's waves, a figure's file, a job, a conversation.
VOCABULARY = {
    "profile",
    "record",
    "run",
    "xmid_m",
    "window_receiver_count",
    "mode",
    "drawing",
    "file",
    "frame",
    "figure",
    "job_id",
    "session_id",
}


def _operations() -> list[tuple[str, str, dict[str, Any]]]:
    """Every (method, path, operation) of the API's schema."""
    paths: dict[str, dict[str, dict[str, Any]]] = app.openapi()["paths"]
    return [
        (method, path, operation)
        for path, ops in paths.items()
        for method, operation in ops.items()
    ]


def test_a_path_names_each_thing_one_way() -> None:
    named = {name for _, path, _ in _operations() for name in re.findall(r"\{(\w+)\}", path)}

    assert named <= VOCABULARY, sorted(named - VOCABULARY)


@pytest.mark.parametrize("module", sorted(path.stem for path in ROUTERS.glob("[!_]*.py")))
def test_a_routers_routes_are_under_its_one_prefix(module: str) -> None:
    router: APIRouter = __import__(f"pac.api.routers.{module}", fromlist=["router"]).router
    prefixes = {route.path.split("/")[1] for route in router.routes if isinstance(route, APIRoute)}

    assert len(prefixes) == 1, prefixes


def test_every_job_is_started_one_way_by_its_kind() -> None:
    started = sorted(
        path
        for method, path, operation in _operations()
        if method == "post"
        and operation["responses"]
        .get("202", {})
        .get("content", {})
        .get("application/json", {})
        .get("schema", {})
        .get("$ref", "")
        .endswith("/Job")
    )

    assert started == sorted(f"/jobs/{kind}" for kind in get_args(JobKind.__value__))


def test_the_runs_are_listed_once_as_the_pages_list_them() -> None:
    answer = app.openapi()["paths"]["/runs"]["get"]["responses"]["200"]["content"]
    assert answer["application/json"]["schema"]["items"]["$ref"].endswith("/ProfileRuns")
    assert not [path for _, path, _ in _operations() if path.startswith("/quality")]


@pytest.mark.parametrize(("method", "path"), [("get", "/version"), ("post", "/config")])
def test_no_route_nothing_calls(method: str, path: str) -> None:
    assert getattr(client, method)(path).status_code in (404, 405)


@pytest.mark.parametrize("module", sorted(ROUTERS.glob("[!_]*.py")), ids=lambda path: path.stem)
def test_no_router_imports_another(module: Path) -> None:
    imported = [
        node.module
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom) and node.module is not None
    ]

    assert not [name for name in imported if name.startswith("pac.api.routers")]


@pytest.mark.parametrize(
    ("error", "refused_status", "status"),
    [
        (FileNotFoundError(2, "No such file or directory", "run.json"), 404, 404),
        (FileNotFoundError(2, "No such file or directory", "drawing.json"), 422, 422),
        (ValueError("No window at 3 m"), 404, 404),
        (PermissionError(13, "Permission denied", "run.json"), 404, 500),
        (OSError(28, "No space left on device"), 422, 500),
    ],
)
def test_a_file_not_found_is_refused_and_any_other_disk_error_is_the_servers(
    error: Exception, refused_status: int, status: int
) -> None:
    # What is not there is refused as the route refuses (no such run: 404; a drawing's file: 422);
    # a disk that fails (a permission, a full disk) is the server's failure, said with its reason.
    def fail() -> None:
        raise error

    with pytest.raises(HTTPException) as answer:
        answered(fail, refused_status)

    assert (answer.value.status_code, answer.value.detail) == (status, str(error))
