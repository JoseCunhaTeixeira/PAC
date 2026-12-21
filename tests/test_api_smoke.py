"""Smoke tests: the FastAPI app builds and its basic endpoints respond, and it does not start
where its folders are named as before.

These don't exercise MASW/inversion logic, just that the app wires up --
routers import, dependencies resolve, and the server answers requests.
"""

import os
import subprocess
import sys

from fastapi.testclient import TestClient

from pac.api.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_openapi_schema_builds() -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert response.json()["info"]["title"] == "PAC API"


def test_every_schema_is_named_alone() -> None:
    # Two of one name (sigpipe's, PACo's) are named by their modules instead, in the page's types
    # too (schema.ts).
    names = app.openapi()["components"]["schemas"]
    assert [name for name in names if "__" in name] == []


def test_a_folder_named_as_before_stops_pac_saying_its_new_name() -> None:
    # An older docker compose file's names, which PAC read before it was named PAC alone.
    renamed = {
        "MASW_RECORDS_DIR": "PAC_RECORDS_DIR",
        "MASW_PROCESSING_DIR": "PAC_PROCESSING_DIR",
        "MASW_SILEX_MODELS_DIR": "PAC_SILEX_MODELS_DIR",
        "MASW_MODELING_DIR": "PAC_MODELING_DIR",
    }

    started = subprocess.run(
        [sys.executable, "-c", "import pac.api.main"],
        env=os.environ | dict.fromkeys(renamed, "data"),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert started.returncode != 0
    said = started.stderr.splitlines()[-1]
    assert all(f"{before} is now {after}" in said for before, after in renamed.items()), said
