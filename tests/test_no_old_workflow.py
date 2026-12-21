"""PAC without PACo's old workflow: PAC takes from PACo its chat, and what its pages show of PACo's
assistant (a run's record and its checks as they stand, the Silex model covering a run's curves, a
profile's questions and their pictures, who made a run), and a run the old agent made (its QC log,
its study's journal) opens in Visualization as any run does. PAC computing only what its pages draw
that sigpipe does not give, in one module (pac/views.py): sigpipe reads the records and computes the
rest."""

import ast
import json
import re
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from pac.api.main import app
from pac.io.paths import PROCESSING_DIR

from .synthetic import processing

client = TestClient(app)
SOURCE = Path(__file__).parents[1] / "src" / "pac"
FRONTEND = Path(__file__).parents[1] / "frontend" / "src"
# The old agent's words: its gates (the signal check, G1...) and the states they gave (passed,
# flagged, rejected). A verdict is PACo's checks' own since they came back: a curve's or a
# model's, passed, marked or refused.
OLD_WORDS = re.compile(r"\b(?:gates?|G[1-8]|signal check)\b|flagged, rejected", re.IGNORECASE)
# What PAC takes from PACo: its chat (its server's jobs among it, stopped as PAC stops), and what
# PAC's pages show of PACo's assistant: a run's record (the inversion card) and its checks of the
# curves and models as they stand (Visualization's badges), the Silex model covering a run's
# curves (the petro page), a profile's questions and their sets' pictures (the chat: their files in
# its sessions' folders), who made a run (the run card's badge: folders.run_maker, as the
# chat's tools say it), the runs they read inverted (the chat's buttons to Visualization: their
# summaries), and what its sets try (PAC's file of the choices, PACo's commented out, which the
# AI agent's settings popup reads and saves).
CHAT = frozenset(
    {"paco.agent", "paco.llm", "paco.settings", "paco.stopping", "paco.server", "paco.jobs"}
)
ASSISTANT = frozenset(
    {
        "paco.assistant.record",
        "paco.assistant.choices",
        "paco.assistant.finishing",
        "paco.assistant.inversion",
        "paco.assistant.questions",
        "paco.assistant.session",
        "paco.assistant.sets",
        "paco.folders",
    }
)
# What PAC leaves to sigpipe: reading records, and every computation on them.
COMPUTING = frozenset({"numpy", "scipy", "obspy"})
# The one module that may import them: what PAC's pages draw that sigpipe does not give.
VIEWS = SOURCE / "views.py"


def _imported(path: Path) -> set[str]:
    """The modules `path` imports."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
    return found


def test_pac_imports_only_the_chat_and_what_its_pages_show_of_the_assistant_from_paco() -> None:
    outside = sorted(
        (name, str(path.relative_to(SOURCE)))
        for path in SOURCE.rglob("*.py")
        for name in _imported(path)
        if name.split(".")[0] == "paco"
        and ".".join(name.split(".")[:2]) not in CHAT
        and name not in ASSISTANT
    )

    assert outside == []


def test_pac_computes_only_what_its_pages_draw_in_its_views() -> None:
    # sigpipe reads the records and computes; what only PAC's pages draw is PAC's, in VIEWS alone
    # (the Modeling app's helpers, in one module): no other module imports what computes.
    computing = sorted(
        (name, str(path.relative_to(SOURCE)))
        for path in SOURCE.rglob("*.py")
        if path != VIEWS
        for name in _imported(path)
        if name.split(".")[0] in COMPUTING
    )

    assert computing == []


def test_pac_says_nothing_of_the_old_agents_gates() -> None:
    files = [
        *SOURCE.rglob("*.py"),
        *(path for path in FRONTEND.rglob("*") if path.suffix in (".ts", ".tsx", ".css")),
    ]
    found = sorted(
        f"{path.name}:{number}: {line.strip()}"
        for path in files
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if OLD_WORDS.search(line)
    )

    assert found == []


def test_pac_reads_none_of_the_old_agents_files() -> None:
    # The old agent's QC log, which it kept in its runs: what it said of its picks is not read
    # (old runs are converted by the upgrade script; the old workflow is not kept).
    found = sorted(
        f"{path.relative_to(SOURCE)}:{number}"
        for path in SOURCE.rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"qc_log|QC_LOG", line)
    )

    assert found == []


def _wait(job: dict[str, Any]) -> dict[str, Any]:
    for _ in range(600):
        job = client.get(f"/jobs/{job['id']}").json()
        if job["state"] not in ("queued", "running"):
            return job
        time.sleep(0.5)
    raise AssertionError("the job did not end")


def test_a_run_the_old_agent_made_opens() -> None:
    request = {
        "profile": "shots",
        "processing": processing("active", receiver_count=6, receiver_step=3),
    }
    job = _wait(client.post("/jobs/processing", json=request).json())
    assert job["state"] == "succeeded"
    folder: str = job["run"]
    run_folder = PROCESSING_DIR / folder
    # What the old agent left in its runs: its QC log, its gates' thresholds, its trials, and its
    # study's journal beside the profile's runs.
    attempt: dict[str, Any] = {
        "unit": "line",
        "stage": "preprocessing",
        "attempt": 1,
        "status": "succeeded",
        "results": [{"gate": "G1", "verdict": "pass", "metrics": [], "flags": []}],
    }
    (run_folder / "qc_log.jsonl").write_text(json.dumps(attempt) + "\n", encoding="utf-8")
    (run_folder / "qc_config.json").write_text('{"signal": {"min_snr_db": 99}}', encoding="utf-8")
    (run_folder / "mute.json").write_text('{"kept": "standard"}', encoding="utf-8")
    study = run_folder.parent / "studies" / run_folder.name
    study.mkdir(parents=True)
    (study / "journal.jsonl").write_text('{"kind": "decision", "text": "kept"}\n', encoding="utf-8")
    manifest = json.loads((run_folder / "run.json").read_text(encoding="utf-8"))
    record = manifest["records"][0]["name"]
    xmid_m = client.get(f"/visualization/{folder}/dispersion/overview").json()["cells"][0]["x_m"]

    answers = {
        path: client.get(path)
        for path in (
            "/runs",
            f"/runs/{folder}",
            f"/visualization/{folder}/sources/{xmid_m}",
            f"/visualization/{folder}/records/overview",
            f"/visualization/{folder}/records/{record}/card",
            f"/visualization/{folder}/dispersion/overview",
            f"/visualization/{folder}/dispersion/{xmid_m}/card",
            f"/visualization/{folder}/inversion/overview",
            f"/visualization/{folder}/inversion/{xmid_m}/card",
            f"/visualization/{folder}/petro/overview",
            f"/visualization/{folder}/petro/{xmid_m}/card",
        )
    }

    # Each answers, as for any run, saying nothing of the old agent or its gates.
    assert {path: answer.status_code for path, answer in answers.items()} == dict.fromkeys(
        answers, 200
    )
    said = " ".join(answer.text for answer in answers.values()).lower()
    assert "agent" not in said and '"g1"' not in said and "verdict" not in said
