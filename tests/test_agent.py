"""The chat page's backend with a scripted model standing in for the user's: each conversation an
agent in this process whose tools are PACo's server's, on PAC's folders; the page reads the
conversation as events."""

import contextlib
import http.server
import json
import re
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import anyio
import pytest
from fastapi.testclient import TestClient
from openai.types.chat import (
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageParam,
)
from paco.agent.loop import STOPPED as NOTED
from paco.jobs import JOBS, Job
from paco.llm.protocol import Reply
from paco.llm.settings import Provider
from paco.server import server

from pac import agent
from pac.api.main import app
from pac.io.paths import PROCESSING_DIR, SETTINGS_DIR
from pac.io.private import is_private, write_private

client = TestClient(app)
# PACo's tools, as the chat page names their steps (AGENT_STEPS).
TOOLS = {
    "profiles",
    "settings",
    "start",
    "keep",
    "ask_again",
    "give",
    "fix_picks",
    "invert",
    "run_status",
    "stop_run",
    "runs",
    "invert_petro",
    "guide",
}
# The chat page's words for each tool's steps.
AGENT_STEPS = Path(__file__).parents[1] / "frontend" / "src" / "components" / "agentSteps.ts"


class Says:
    """Answers every message with `text` at once; keeps what it was given."""

    def __init__(self, text: str = "hello") -> None:
        self.text = text
        self.name: str | None = None  # a model with no name, its context not said
        self.context: int | None = None
        self.seen: list[list[ChatCompletionMessageParam]] = []
        self.tools: list[ChatCompletionFunctionToolParam] | None = None

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
        *,
        thinking: bool | None = None,  # noqa: ARG002
    ) -> Reply:
        self.seen.append(list(messages))
        self.tools = tools
        return Reply(content=self.text, tool_calls=())


class Thinking(Says):
    """Thinks until told to answer: an answer running for as long as a test needs."""

    def __init__(self) -> None:
        super().__init__("Done.")
        self.thinking = threading.Event()
        self.done = threading.Event()

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
        *,
        thinking: bool | None = None,  # noqa: ARG002
    ) -> Reply:
        self.thinking.set()
        while not self.done.is_set():
            await anyio.sleep(0.05)
        return await super().__call__(messages, tools)


def _events(session: str, after: int = 0) -> dict[str, Any]:
    for _ in range(300):
        body = client.get(f"/agent/sessions/{session}/events", params={"after": after}).json()
        if not body["busy"]:
            return body
        time.sleep(0.1)
    raise AssertionError("the agent did not answer")


def _transcripts() -> list[dict[str, Any]]:
    """The conversations saved as they ended, beside the chat's settings (its owner's alone), none
    among the runs."""
    assert not (PROCESSING_DIR / "agent_logs").exists()
    folder = SETTINGS_DIR / "conversations"
    return [json.loads(path.read_text(encoding="utf-8")) for path in folder.glob("*.json")]


def test_without_a_model_the_page_says_what_to_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PACO_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("PACO_LLM_MODEL", raising=False)
    monkeypatch.chdir("/")  # no .env to read the settings from

    found = client.get("/agent/status").json()

    assert not found["available"]
    assert "PACO_LLM_BASE_URL" in found["reason"] and "PACO_LLM_MODEL" in found["reason"]
    refused = client.post("/agent/sessions")
    assert refused.status_code == 503 and "PACO_LLM_BASE_URL" in refused.json()["detail"]


def test_an_empty_model_is_one_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    # As compose passes it when .env names none: the model is the user's choice, no default.
    monkeypatch.setenv("PACO_LLM_BASE_URL", "http://model:8000/v1")
    monkeypatch.setenv("PACO_LLM_MODEL", "")

    found = client.get("/agent/status").json()

    assert not found["available"] and found["reason"] == (
        "The agent has no model yet. Choose one in its settings (PACO_LLM_MODEL)."
    )


def test_a_model_server_that_does_not_answer_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PACO_LLM_BASE_URL", "http://127.0.0.1:9/v1")  # nothing listens there
    monkeypatch.setenv("PACO_LLM_MODEL", "Qwen/Qwen3-14B-FP8")

    found = client.get("/agent/status").json()

    assert not found["available"] and found["model"] == "Qwen/Qwen3-14B-FP8"
    assert "http://127.0.0.1:9/v1 does not answer" in found["reason"]


def test_a_gateway_serving_no_model_list_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    # A company's gateway may serve the chat and refuse /models (400, 401, 404): it answers, all
    # the status asks.
    class NoList(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(400)
            self.end_headers()

    server = http.server.HTTPServer(("127.0.0.1", 0), NoList)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("PACO_LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("PACO_LLM_MODEL", "company-model")
    try:
        found = client.get("/agent/status").json()
    finally:
        server.shutdown()
        server.server_close()

    assert found["available"], found


@contextlib.contextmanager
def provider_api(status: int, body: object) -> Generator[tuple[str, list[str]]]:
    """A provider's API standing in for the real one: its address, and the paths asked of it,
    each answered with `status` and `body`."""
    asked: list[str] = []

    class Answers(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asked.append(self.path)
            sent = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(sent)))
            self.end_headers()
            self.wfile.write(sent)

    server = http.server.HTTPServer(("127.0.0.1", 0), Answers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", asked
    finally:
        server.shutdown()
        server.server_close()


def _reached_at(provider: Provider, address: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """`provider`'s own API at `address`, for its client and the check alike: Anthropic's where
    ANTHROPIC_BASE_URL says, the others' at PACo's addresses (paco.llm.chat)."""
    from paco.llm import chat

    if provider == "anthropic":
        monkeypatch.setenv("ANTHROPIC_BASE_URL", address)
    else:
        monkeypatch.setitem(chat.ADDRESSES, provider, address)


def test_a_key_the_provider_no_longer_takes_is_said_before_any_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A key saved, then revoked at the provider: PAC starts with it set.
    monkeypatch.delenv("PACO_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("PACO_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("PACO_LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("PACO_LLM_API_KEY", "sk-ant-revoked")
    invalid = {"type": "error", "error": {"type": "authentication_error", "message": "invalid"}}
    with provider_api(401, invalid) as (address, asked):
        _reached_at("anthropic", address, monkeypatch)
        found = client.get("/agent/status").json()
        refused = client.post("/agent/sessions")

    assert (found["available"], found["model"]) == (False, "claude-sonnet-5-5")
    assert found["reason"].startswith("Anthropic's API refused the API key (AuthenticationError")
    # Asked of the models API alone, which costs no token; no conversation starts.
    assert asked == ["/v1/models/claude-sonnet-5-5"] * 2
    assert (refused.status_code, refused.json()["detail"]) == (503, found["reason"])


def test_the_chat_page_has_words_for_every_tool_pacos_server_offers() -> None:
    text = AGENT_STEPS.read_text(encoding="utf-8")
    start = text.index("const LABELS")
    worded = set(re.findall(r"^  (\w+): \[", text[start : text.index("\n};", start)], re.MULTILINE))

    assert {tool.name for tool in anyio.run(server.list_tools)} == worded == TOOLS


def test_a_message_gets_the_model_s_answer() -> None:
    model = Says("hello")
    session = agent.sessions.create(model)

    sent = client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Who are you?"})
    assert sent.status_code == 202
    body = _events(session.id)

    # The model's text; it was offered PACo's tools, those the chat page names (agentSteps.ts).
    assert [(event["kind"], event["text"]) for event in body["events"]] == [
        ("user", "Who are you?"),
        ("answer", "hello"),
    ]
    assert {tool["function"]["name"] for tool in model.tools or ()} == TOOLS
    assert not body["closed"] and body["progress"] is None
    # The menu learns of the answer.
    listed = {one["id"]: one for one in client.get("/agent/sessions").json()}
    assert listed[session.id]["answer_count"] == 1
    # The page asks for what it has not seen yet.
    later = client.get(f"/agent/sessions/{session.id}/events", params={"after": 1}).json()
    assert [event["kind"] for event in later["events"]] == ["answer"]

    assert client.delete(f"/agent/sessions/{session.id}").status_code == 204
    assert client.get(f"/agent/sessions/{session.id}/events").status_code == 404
    # Its transcript saved as it ended: the model's call, no tool step.
    assert session.wait(20)
    asked = {"role": "user", "content": "Who are you?"}
    (saved,) = [one for one in _transcripts() if asked in one["messages"]]
    assert [step["kind"] for step in saved["steps"]] == ["model"]


def test_pac_stopping_waits_for_each_conversations_end() -> None:
    session = agent.sessions.create(Says())
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Before PAC stops"})
    _events(session.id)

    left = agent.sessions.shut(20)

    # Every conversation closed, and its end done before PAC goes on stopping: its transcript
    # saved.
    assert left == [] and session.closed
    assert agent.sessions.get(session.id) is None
    asked = {"role": "user", "content": "Before PAC stops"}
    assert any(asked in one["messages"] for one in _transcripts())


def test_pac_stopping_stops_pacos_job_and_waits_for_its_end() -> None:
    # A job of PACo's going, its conversation ended long ago: it stops as soon as asked.
    job = Job("the workflow's run of profile p")
    JOBS.start(job, job.stop.wait)

    assert agent.sessions.shut(20) == []
    assert job.stop.is_set() and job.done.is_set()


def test_one_message_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    session = agent.sessions.create(Says())
    monkeypatch.setattr(session, "busy", True)

    busy = client.post(f"/agent/sessions/{session.id}/messages", json={"text": "and now?"})

    assert busy.status_code == 409
    assert client.post("/agent/sessions/nope/messages", json={"text": "hi"}).status_code == 404
    agent.sessions.close(session.id)


class CountsTokens(Says):
    """Answers at once, each call's tokens told, as a provider's API tells them."""

    def __init__(self) -> None:
        super().__init__("Nothing to say.")
        self.calls = 0

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
        *,
        thinking: bool | None = None,  # noqa: ARG002
    ) -> Reply:
        self.calls += 1
        await super().__call__(messages, tools)
        return Reply(
            content=self.text,
            tool_calls=(),
            prompt_tokens=1_200,
            completion_tokens=80,
            cached_tokens=1_000,
        )


def test_each_answer_and_its_conversation_say_the_tokens() -> None:
    model = CountsTokens()
    session = agent.sessions.create(model).id
    for text in ("What is MASW?", "And now?"):
        client.post(f"/agent/sessions/{session}/messages", json={"text": text})
        _events(session)

    answers = [one["tokens"] for one in _events(session)["events"] if one["kind"] == "answer"]
    listed = next(one for one in client.get("/agent/sessions").json() if one["id"] == session)
    agent.sessions.close(session)

    # Each answer its call's tokens; the conversation's, all of them.
    assert model.calls == 2
    assert (
        answers
        == [
            {"prompt_token_count": 1_200, "cached_token_count": 1_000, "completion_token_count": 80}
        ]
        * 2
    )
    assert listed["tokens"] == {
        "prompt_token_count": 2_400,
        "cached_token_count": 2_000,
        "completion_token_count": 160,
    }


def test_an_answer_stopped_midway_leaves_a_conversation_that_goes_on() -> None:
    model = Thinking()
    session = agent.sessions.create(model).id
    client.post(f"/agent/sessions/{session}/messages", json={"text": "Think it over."})
    assert model.thinking.wait(20)

    assert client.post(f"/agent/sessions/{session}/stop").status_code == 204
    body = _events(session)

    assert [(event["kind"], event["text"]) for event in body["events"]] == [
        ("user", "Think it over."),
        ("stopped", agent.STOPPED),
    ]
    # The conversation goes on, from a history the model can read.
    model.done.set()
    client.post(f"/agent/sessions/{session}/messages", json={"text": "Are you there?"})
    body = _events(session, 2)
    assert [event["text"] for event in body["events"]] == ["Are you there?", "Done."]
    assert model.seen[-1][-3:] == [
        {"role": "user", "content": "Think it over."},
        {"role": "assistant", "content": NOTED},
        {"role": "user", "content": "Are you there?"},
    ]
    assert client.post("/agent/sessions/nope/stop").status_code == 404
    agent.sessions.close(session)


def test_a_conversation_deleted_while_answering_is_stopped_first() -> None:
    model = Thinking()
    session = agent.sessions.create(model)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Think it over."})
    assert model.thinking.wait(20)

    assert client.delete(f"/agent/sessions/{session.id}").status_code == 204

    assert session.id not in {one["id"] for one in client.get("/agent/sessions").json()}
    assert session.wait(20)  # its answer stopped, the conversation ended
    assert session.events[-1].kind == "stopped" and not session.busy


def test_the_conversations_are_listed_the_latest_first() -> None:
    first = agent.sessions.create(Says()).id
    second = agent.sessions.create(Says()).id
    client.post(f"/agent/sessions/{first}/messages", json={"text": "What can I process?"})
    _events(first)

    listed = client.get("/agent/sessions").json()

    mine = [one for one in listed if one["id"] in (first, second)]
    assert [(one["id"], one["title"], one["busy"]) for one in mine] == [
        (first, "What can I process?", False),
        (second, "", False),
    ]
    agent.sessions.close(first)
    agent.sessions.close(second)


# ------------------------------------------------------------------- the agent's settings popup


@pytest.fixture
def fresh_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No settings saved, none in the environment or in a .env: as a new install. Whatever a
    save puts in the environment is taken away when the test ends."""
    from pac import agent_settings

    monkeypatch.chdir(tmp_path)  # away from a developer's own .env
    agent_settings.SETTINGS_FILE.unlink(missing_ok=True)
    for name in (*agent_settings.NAMES.values(), agent_settings.KEY):
        monkeypatch.setenv(name, "")  # its value before the test kept, to be put back after it
        monkeypatch.delenv(name)
    return agent_settings.SETTINGS_FILE


def test_the_settings_are_saved_applied_and_the_key_never_shown(fresh_settings: Path) -> None:
    import os

    # Nothing set: nothing shown, no provider made up.
    assert client.get("/agent/settings").json() == {
        "provider": None,
        "model": "",
        "base_url": "",
        "context_token_count": None,
        "key_set": False,
    }

    sent = {"provider": "anthropic", "model": "claude-opus-5-5", "api_key": "sk-ant-secret"}
    saved = client.put("/agent/settings", json=sent)
    assert saved.status_code == 200
    body = saved.json()
    assert (body["provider"], body["model"], body["key_set"]) == (
        "anthropic",
        "claude-opus-5-5",
        True,
    )
    assert "sk-ant-secret" not in saved.text
    # Kept for the next start, its owner's alone on every system (pac.io.private); in force now.
    assert is_private(fresh_settings)
    assert "PACO_LLM_API_KEY=sk-ant-secret" in fresh_settings.read_text(encoding="utf-8")
    assert os.environ["PACO_LLM_PROVIDER"] == "anthropic"
    # Saved again without a key: the key kept.
    again = client.put(
        "/agent/settings", json={**sent, "api_key": None, "model": "claude-sonnet-5-5"}
    )
    assert again.json()["key_set"] is True and os.environ["PACO_LLM_API_KEY"] == "sk-ant-secret"


def test_a_key_paco_reads_as_none_is_shown_not_set(
    fresh_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paco.llm.settings import NO_KEY

    del fresh_settings  # nothing saved, nothing in force
    monkeypatch.setenv("PACO_LLM_API_KEY", NO_KEY)

    assert client.get("/agent/settings").json()["key_set"] is False


def test_an_old_settings_file_holding_the_mode_still_reads(fresh_settings: Path) -> None:
    from pac import agent_settings

    # Saved by a PAC that had the workflow and autonomous modes.
    fresh_settings.parent.mkdir(parents=True, exist_ok=True)
    write_private(
        fresh_settings,
        "PACO_AGENT_MODE=autonomous\nPACO_AGENT_BUDGET=0.8\nPACO_LLM_PROVIDER=server\n"
        "PACO_LLM_MODEL=Qwen/Qwen3-14B-FP8\nPACO_LLM_BASE_URL=http://gpu.test:8001/v1\n",
    )

    assert agent_settings.kept() == {
        "PACO_LLM_PROVIDER": "server",
        "PACO_LLM_MODEL": "Qwen/Qwen3-14B-FP8",
        "PACO_LLM_BASE_URL": "http://gpu.test:8001/v1",
    }
    agent_settings.load()
    shown = client.get("/agent/settings").json()
    assert shown["model"] == "Qwen/Qwen3-14B-FP8" and "mode" not in shown
    # Saved again: its old lines gone.
    assert client.put("/agent/settings", json=SERVED).status_code == 200
    assert "PACO_AGENT" not in fresh_settings.read_text(encoding="utf-8")


def test_settings_others_may_read_are_made_their_owners_alone(fresh_settings: Path) -> None:
    from pac import agent_settings

    # As a copy keeps them, or a file left to its folder's rights.
    fresh_settings.parent.mkdir(parents=True, exist_ok=True)
    fresh_settings.write_text("PACO_LLM_MODEL=claude-opus-5-5\n", encoding="utf-8")
    fresh_settings.chmod(0o644)
    assert not is_private(fresh_settings)

    assert agent_settings.kept() == {"PACO_LLM_MODEL": "claude-opus-5-5"}
    assert is_private(fresh_settings)


def test_settings_paco_refuses_are_not_saved(fresh_settings: Path) -> None:
    # A vLLM server without its address.
    refused = client.put(
        "/agent/settings", json={"provider": "server", "model": "Qwen/Qwen3-14B-FP8"}
    )

    assert refused.status_code == 422
    assert refused.json()["detail"].startswith("Set PACO_LLM_BASE_URL (")
    assert not fresh_settings.exists()


@pytest.mark.usefixtures("fresh_settings")
def test_a_connection_test_says_why_it_failed() -> None:
    tried = client.post(
        "/agent/settings/test",
        json={
            "provider": "server",
            "model": "Qwen/Qwen3-14B-FP8",
            "base_url": "http://127.0.0.1:9/v1",
        },
    )

    assert tried.status_code == 200
    assert tried.json() == {"ok": False, "duration_s": None, "error": tried.json()["error"]}
    assert tried.json()["error"].startswith("APIConnectionError")


# The settings a save applies, then others.
SERVED = {
    "provider": "server",
    "model": "Qwen/Qwen3-14B-FP8",
    "base_url": "http://gpu.test:8001/v1",
}
OTHER = {**SERVED, "model": "Qwen/Qwen3-32B-FP8"}


@pytest.mark.usefixtures("fresh_settings")
def test_new_settings_clear_the_conversations_unchanged_ones_keep_them() -> None:
    assert client.put("/agent/settings", json=SERVED).status_code == 200
    session = agent.sessions.create(Says()).id
    client.post(f"/agent/sessions/{session}/messages", json={"text": "What is there?"})
    _events(session)

    # Saved unchanged: the conversation goes on.
    assert client.put("/agent/settings", json=SERVED).status_code == 200
    assert session in {one["id"] for one in client.get("/agent/sessions").json()}
    # Changed: the conversations are cleared.
    assert client.put("/agent/settings", json=OTHER).status_code == 200

    assert session not in {one["id"] for one in client.get("/agent/sessions").json()}
    assert client.get(f"/agent/sessions/{session}/events").status_code == 404


def test_the_settings_cannot_change_while_an_answer_runs() -> None:
    model = Thinking()
    session = agent.sessions.create(model).id
    client.post(f"/agent/sessions/{session}/messages", json={"text": "Think it over."})
    assert model.thinking.wait(20)

    refused = client.put("/agent/settings", json=OTHER)

    assert (refused.status_code, refused.json()["detail"]) == (409, agent.ANSWERING)
    # Nothing saved, the answer goes on.
    model.done.set()
    assert _events(session)["events"][-1]["kind"] == "answer"
    agent.sessions.close(session)


def test_a_conversation_made_while_the_settings_change_is_made_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: list[agent.Session] = []

    class SavedMeanwhile(agent.Session):
        """A conversation the settings change under, while it is made."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
            super().__init__(*args, **kwargs)
            made.append(self)
            changes = agent._changes  # pyright: ignore[reportPrivateUsage]
            monkeypatch.setattr(agent, "_changes", changes + 1)

    monkeypatch.setattr(agent, "Session", SavedMeanwhile)

    session = agent.sessions.create(Says())

    # The first, made with the settings before, deleted; the second kept.
    listed = {one["id"] for one in client.get("/agent/sessions").json()}
    assert [one.id for one in made] == [made[0].id, session.id]
    assert made[0].id not in listed and session.id in listed
    agent.sessions.close(session.id)


@pytest.mark.usefixtures("fresh_settings")
def test_the_popups_settings_win_over_a_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paco.llm.settings import ModelSettings

    # PAC run from a folder whose .env sets a small model's context.
    (tmp_path / ".env").write_text(
        "PACO_LLM_MODEL=Qwen/Qwen3-14B-FP8\nPACO_LLM_CONTEXT=16384\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(ModelSettings.model_config, "env_file", ".env")
    assert client.get("/agent/settings").json()["model"] == "Qwen/Qwen3-14B-FP8"

    sent = {"provider": "anthropic", "model": "claude-opus-5-5", "context_token_count": None}
    assert client.put("/agent/settings", json=sent).status_code == 200

    # The popup left the context empty: the provider's own, not .env's.
    assert ModelSettings().context() == 131_072  # pyright: ignore[reportCallIssue]
