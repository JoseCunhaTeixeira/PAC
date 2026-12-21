"""The chat page's backend with a scripted model standing in for the user's: each conversation an
agent in this process whose tools are PACo's server's, on PAC's folders; the page reads the
conversation as events."""

import contextlib
import http.server
import json
import re
import shutil
import threading
import time
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Any

import anyio
import paco.server as paco_server
import pytest
from fastapi.testclient import TestClient
from openai.types.chat import (
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageParam,
)
from paco import folders as paco_folders
from paco.agent.loop import STOPPED as NOTED
from paco.agent.record import ToolStep
from paco.assistant import asking
from paco.assistant.questions import Asked, Question, ask
from paco.assistant.session import SESSIONS_FOLDER, AssistantSession
from paco.assistant.session import load as load_session
from paco.assistant.session import start as start_session
from paco.assistant.sets import Picture, SetRow
from paco.folders import RunSummary, SoilsSummary
from paco.jobs import JOBS, Job
from paco.llm.protocol import Reply, ToolCall
from paco.llm.settings import Provider
from sigpipe.applications.profile.processing import ProcessingMode
from sigpipe.running.tasks import Stopped

from pac import agent, assistant_choices
from pac.api.main import app
from pac.io.paths import PROCESSING_DIR, SETTINGS_DIR
from pac.io.private import is_private, write_private
from pac.models.agent import InvertedRun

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


@pytest.fixture(autouse=True)
def _conversations_closed() -> Iterator[None]:
    """Each conversation a test leaves open closed after it, its asserts failed or not."""
    yield
    agent.sessions.clear()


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
    # The settings popup's fields by its names, no variable of the environment.
    assert (
        found["reason"]
        == "The agent has no model yet. Choose one in its settings (Address, Model)."
    )
    refused = client.post("/agent/sessions")
    assert refused.status_code == 503 and refused.json()["detail"] == found["reason"]


def test_an_empty_model_is_one_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    # As compose passes it when .env names none: the model is the user's choice, no default.
    monkeypatch.setenv("PACO_LLM_BASE_URL", "http://model:8000/v1")
    monkeypatch.setenv("PACO_LLM_MODEL", "")

    found = client.get("/agent/status").json()

    assert not found["available"] and found["reason"] == (
        "The agent has no model yet. Choose one in its settings (Model)."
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

    assert {tool.name for tool in anyio.run(paco_server.server.list_tools)} == worded == TOOLS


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


class Closed(Says):
    """Says, its client closed by `aclose`: whether that ran in a loop still running."""

    def __init__(self) -> None:
        super().__init__()
        self.closed_in_its_loop: bool | None = None

    async def aclose(self) -> None:
        import asyncio

        self.closed_in_its_loop = not asyncio.get_running_loop().is_closed()


def test_a_conversation_closes_its_model_s_client_in_its_own_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import paco.llm.chat
    from paco.llm.settings import ModelSettings

    # The model the settings name, its client PAC's own: closed as the conversation ends, not
    # after its loop is gone (an error in the log then).
    model = Closed()
    monkeypatch.setattr(paco.llm.chat, "chat_model", lambda _settings: model)  # pyright: ignore[reportUnknownLambdaType]
    session = agent.Session(
        settings=ModelSettings(llm_model="any", llm_base_url="http://localhost:1")
    )

    session.close()

    assert session.wait(20)
    assert model.closed_in_its_loop is True


def test_a_poll_reads_the_events_and_where_the_answer_stands_at_once() -> None:
    model = Thinking()
    session = agent.sessions.create(model)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Think"})
    assert model.thinking.wait(10)

    class EndingWhenAsked(agent.Session):
        """The conversation, its answer ending as a poll asks whether it is busy: as an end can
        fall between a poll's reads."""

        @property
        def busy(self) -> bool:
            model.done.set()
            for _ in range(40):  # its end, unless the poll holds the conversation meanwhile
                if self.answer_count:
                    break
                time.sleep(0.05)
            return self.__dict__["busy"]

        @busy.setter
        def busy(self, value: bool) -> None:
            self.__dict__["busy"] = value

    session.__class__ = EndingWhenAsked

    body = client.get(f"/agent/sessions/{session.id}/events").json()

    # The answer's last event with its end: still running, or ended with its answer shown.
    assert body["busy"] or "answered" in [event["kind"] for event in body["events"]]
    _events(session.id)


def test_a_stop_never_lands_on_the_message_queued_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Thinking()
    session = agent.sessions.create(model)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "First"})
    assert model.thinking.wait(10)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Second"})
    model.thinking.clear()
    cancel = anyio.from_thread.run_sync

    def cancelled_then_next_begun(do: Callable[[], object], *, token: object) -> object:
        # The first answer stopped, and the message queued behind it begun, before the stop
        # reaches PACo's tools.
        done = cancel(do, token=token)  # pyright: ignore[reportArgumentType]
        assert model.thinking.wait(10)
        return done

    monkeypatch.setattr(anyio.from_thread, "run_sync", cancelled_then_next_begun)

    assert session.stop()

    # The second answer's tools free to run: its stop its own.
    assert not session._signal.event.is_set()  # pyright: ignore[reportPrivateUsage, reportOptionalMemberAccess]
    monkeypatch.undo()
    model.done.set()
    assert [event["kind"] for event in _events(session.id)["events"]][-1] == "answer"


def test_a_job_s_progress_shows_while_pacos_job_goes_alone() -> None:
    model = Thinking()
    session = agent.sessions.create(model)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Think"})
    assert model.thinking.wait(10)
    # A tool's progress, as PACo's loop reports it, while its job goes; then the job ended, the
    # model writing on.
    session._on_event("   keep: 2 of 4 windows")  # pyright: ignore[reportPrivateUsage]
    job = Job("the next step of profile p", session.conversation or "", "p", "profile")
    JOBS.start(job, job.stop.wait)
    going = client.get(f"/agent/sessions/{session.id}/events").json()["progress"]
    job.stop.set()
    assert job.done.wait(5)

    ended = client.get(f"/agent/sessions/{session.id}/events").json()["progress"]

    assert going == "keep: 2 of 4 windows" and ended is None
    model.done.set()
    _events(session.id)


def test_a_job_s_progress_shows_while_the_conversation_s_own_job_goes() -> None:
    # Its job ended, the model writing on; another conversation's job starts: none of its
    # progress shown again.
    model = Thinking()
    session = agent.sessions.create(model)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Think"})
    assert model.thinking.wait(10)
    session._on_event("   keep: 2 of 4 windows")  # pyright: ignore[reportPrivateUsage]
    other = Job("the next step of profile q", "another conversation", "q", "profile")
    JOBS.start(other, other.stop.wait)

    progress = client.get(f"/agent/sessions/{session.id}/events").json()["progress"]

    other.stop.set()
    assert other.done.wait(5)
    assert progress is None
    model.done.set()
    _events(session.id)


def test_a_stop_says_what_the_pacos_job_it_stopped_kept() -> None:
    model = Thinking()
    session = agent.sessions.create(model)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Compute the profile."})
    assert model.thinking.wait(10)
    # PACo's job this answer started, its tool passing the answer's stop on (paco.jobs.wait).
    job = Job("the next step of profile p", session.conversation or "", "p", "profile")
    signal = session._signal  # pyright: ignore[reportPrivateUsage]
    assert signal is not None

    def work() -> None:
        assert signal.event.wait(10)
        time.sleep(0.3)  # its tool passing the stop on a moment after the answer stopped
        job.stop.set()
        raise Stopped

    session._on_event("-> keep({})")  # pyright: ignore[reportPrivateUsage]
    JOBS.start(job, work)

    assert client.post(f"/agent/sessions/{session.id}/stop").status_code == 204
    said = [event["text"] for event in _events(session.id)["events"] if event["kind"] == "stopped"]

    assert said == [
        "Stopped. The next step of profile p stopped before any window finished: none "
        "kept; the profile is as it was before, computed anew when asked again."
    ]
    model.done.set()


def test_a_stop_landing_as_pacos_job_ends_shows_the_question_it_asked() -> None:
    model = Thinking()
    session = agent.sessions.create(model)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Pick 0 to 20 m again."})
    assert model.thinking.wait(10)
    job = Job("the next step of profile p", session.conversation or "", "p", "profile")
    signal = session._signal  # pyright: ignore[reportPrivateUsage]
    assert signal is not None

    def work() -> Asked:
        # Its tool passing the stop on (paco.jobs.wait), its work taking none (the picks asked
        # again): it ends with its question.
        assert signal.event.wait(10)
        job.stop.set()
        return Asked(question="p/assistant/question.json", said="Which windows look right?")

    session._on_event("-> fix_picks({})")  # pyright: ignore[reportPrivateUsage]
    JOBS.start(job, work)

    assert client.post(f"/agent/sessions/{session.id}/stop").status_code == 204
    events = _events(session.id)["events"]

    assert [(event["kind"], event["text"]) for event in events[-2:]] == [
        ("question", "p/assistant/question.json"),
        (
            "stopped",
            "Stopped. The next step of profile p had already finished. Which windows look right?",
        ),
    ]
    model.done.set()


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
    job = Job("the workflow's run of profile p", "ended-long-ago", "p", "profile")
    JOBS.start(job, job.stop.wait)

    assert agent.sessions.shut(20) == []
    assert job.stop.is_set() and job.done.is_set()


def test_a_message_to_no_conversation_is_refused() -> None:
    assert client.post("/agent/sessions/nope/messages", json={"text": "hi"}).status_code == 404


# What PACo's stand-in for a set says, its question asked.
SAID = "Window length, step 1 of 5: 3 rows at 3 places."


class Calls(Says):
    """Calls `tool` with `arguments` first, then says `text`; counts the calls made to it."""

    def __init__(self, tool: str, arguments: dict[str, Any], text: str = "Not asked.") -> None:
        super().__init__(text)
        self.call = ToolCall(id="call_0", name=tool, arguments=json.dumps(arguments))
        self.calls = 0

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
        *,
        thinking: bool | None = None,  # noqa: ARG002
    ) -> Reply:
        self.calls += 1
        said = await super().__call__(messages, tools)
        return Reply(content="", tool_calls=(self.call,)) if self.calls == 1 else said


class NextQuestion:
    """PACo's next question (paco.assistant.asking.next_question) stood in for, no set made: the
    session's first question's file and SAID, once `released` (at once, unless a test holds it);
    `entered` set as it starts."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.released = threading.Event()
        self.released.set()

    def __call__(
        self,
        session: AssistantSession,
        *args: object,  # noqa: ARG002
        **kwargs: object,  # noqa: ARG002
    ) -> tuple[AssistantSession, Asked]:
        self.entered.set()
        assert self.released.wait(30)
        file = f"{session.profile}/{SESSIONS_FOLDER}/{session.id}/questions/1.json"
        return session, Asked(question=file, said=SAID)


@pytest.fixture
def next_question(monkeypatch: pytest.MonkeyPatch) -> Iterator[NextQuestion]:
    """The asking tools' sets stood in for; after the test, PACo's job ended, its conversations'
    profiles forgotten and the profiles' sessions gone."""
    stand_in = NextQuestion()
    monkeypatch.setattr(asking, "next_question", stand_in)
    yield stand_in
    stand_in.released.set()
    if JOBS.last is not None:
        assert JOBS.last.done.wait(30)
    JOBS.last = None
    paco_server.PROFILES.clear()
    for profile in ("shots", "noise"):
        shutil.rmtree(PROCESSING_DIR / profile / SESSIONS_FOLDER, ignore_errors=True)


def test_a_question_event_follows_an_asking_tool(next_question: NextQuestion) -> None:
    model = Calls("start", {"profile": "shots", "mode": "active"})
    session = agent.sessions.create(model)

    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Take shots, active."})
    body = _events(session.id)

    # The tool's step, its question (its file in the processing folder), then its line as the
    # answer: the turn ended there, the model called once.
    events = [(event["kind"], event["text"]) for event in body["events"]]
    assert [kind for kind, _ in events] == ["user", "step", "question", "answer"]
    assert events[1][1].startswith("-> start(")
    assert re.fullmatch(rf"shots/{SESSIONS_FOLDER}/\d+/questions/1\.json", events[2][1])
    assert events[3] == ("answer", SAID)
    assert model.calls == 1
    assert next_question.entered.is_set()


def test_a_message_while_busy_is_queued_and_no_question_shows(
    next_question: NextQuestion,
) -> None:
    # A set being made (held), the user writes again: the message is taken, said waiting, and
    # answered once the set's question is asked; no question shows before it is.
    next_question.released.clear()
    model = Calls("start", {"profile": "shots", "mode": "active"}, text="Three places, then.")
    session = agent.sessions.create(model)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Take shots, active."})
    # Sent to an idle conversation, a message's turn begins at once.
    begun = client.get(f"/agent/sessions/{session.id}/events").json()
    assert (begun["events"][0]["text"], begun["queued"]) == ("Take shots, active.", [])
    assert next_question.entered.wait(30)

    queued = client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Only 3 places."})

    # Taken and said waiting, its turn not begun; no question yet.
    assert queued.status_code == 202
    meanwhile = client.get(f"/agent/sessions/{session.id}/events").json()
    assert (meanwhile["busy"], meanwhile["queued"]) == (True, ["Only 3 places."])
    assert [event["kind"] for event in meanwhile["events"]] == ["user", "step"]
    next_question.released.set()
    body = _events(session.id)
    said = [(event["kind"], event["text"]) for event in body["events"] if event["kind"] != "step"]
    assert said == [
        ("user", "Take shots, active."),
        ("question", f"shots/{SESSIONS_FOLDER}/1/questions/1.json"),
        ("answer", SAID),
        ("user", "Only 3 places."),
        ("answer", "Three places, then."),
    ]
    assert body["queued"] == []
    assert model.calls == 2
    assert session.info().answer_count == 2


class Keeps(Says):
    """Starts the profile on "Take shots, active.", keeps the row "Row <n>: …" names (each held
    until `released`), and says "Done." after a tool's result."""

    def __init__(self) -> None:
        super().__init__("Done.")
        self.released = threading.Event()
        self.call_count = 0

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],
        *,
        thinking: bool | None = None,  # noqa: ARG002
    ) -> Reply:
        last = messages[-1]
        if last["role"] != "user":
            return await super().__call__(messages, tools)
        text = str(last.get("content", ""))
        if text == "Take shots, active.":
            return self._calling("start", {"profile": "shots", "mode": "active"})
        while not self.released.is_set():
            await anyio.sleep(0.05)
        row = re.match(r"Row (\d+): ", text)
        assert row is not None
        return self._calling("keep", {"row": int(row[1])})

    def _calling(self, tool: str, arguments: dict[str, Any]) -> Reply:
        self.call_count += 1
        call = ToolCall(id=f"call_{self.call_count}", name=tool, arguments=json.dumps(arguments))
        return Reply(content="", tool_calls=(call,))


def test_a_choice_s_answer_goes_with_its_turn_s_calls(next_question: NextQuestion) -> None:  # noqa: ARG001
    # The assistant waits on its first question, a set of one row.
    assistant = start_session("shots", ProcessingMode.ACTIVE, PROCESSING_DIR)
    _, path = ask(assistant, _question(assistant), PROCESSING_DIR)
    question = path.relative_to(PROCESSING_DIR).as_posix()
    model = Keeps()
    session = agent.sessions.create(model)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Take shots, active."})
    _events(session.id)

    # A row the model keeps though the user chose another, then the user's own, queued behind it.
    for chosen in (2, 1):
        sent = client.post(
            f"/agent/sessions/{session.id}/messages",
            json={"text": "Row 1: 6 receivers", "answering": {"question": question, "row": chosen}},
        )
        assert sent.status_code == 202
    assert client.get(f"/agent/sessions/{session.id}/events").json()["queued"] == [
        "Row 1: 6 receivers"
    ]
    model.released.set()
    body = _events(session.id)

    # Each turn's calls carry its own answer: the first refused, the queued one kept.
    steps = [event["text"] for event in body["events"] if event["kind"] == "step"]
    assert steps[1:] == [
        '-> keep({"row": 1})',
        "failed: Row 1 is not the user's choice: row 2.",
        '-> keep({"row": 1})',
    ]
    assert body["events"][-2]["kind"] == "question"
    kept = load_session("shots", assistant.id, PROCESSING_DIR).kept
    assert [one.row.label for one in kept] == ["6 receivers"]


def _question(assistant: AssistantSession) -> Question:
    """A question of `assistant`'s: a set of one row, pictured at two places, the second empty."""
    picture = Picture(
        file="pictures/0a1b.png",
        xmid_m=2.5,
        min_frequency_hz=5.0,
        max_frequency_hz=60.0,
        min_velocity_m_per_s=50.0,
        max_velocity_m_per_s=600.0,
    )
    row = SetRow(
        label="6 receivers",
        detail="5 m",
        settings={"windowing.receiver_count": 6},
        pictures=(picture, None),
    )
    return Question(
        number=1,
        kind="set",
        session=f"{assistant.profile}/{SESSIONS_FOLDER}/{assistant.id}",
        step="window_length",
        step_number=1,
        step_count=5,
        title="Window length",
        kept=(),
        given={"band.max_frequency_hz": 40.0},
        places_m=(2.5, 8.5),
        rows=(row,),
        run=None,
    )


def test_the_question_route_reads_paco_s_file(next_question: NextQuestion) -> None:  # noqa: ARG001
    assistant = start_session("shots", ProcessingMode.ACTIVE, PROCESSING_DIR)
    question = _question(assistant)
    _, path = ask(assistant, question, PROCESSING_DIR)

    read = client.get(f"/agent/questions/{path.relative_to(PROCESSING_DIR).as_posix()}")

    assert read.status_code == 200
    assert Question.model_validate(read.json()) == question
    # A question of an assistant's folder alone: not its session's file, nor one not asked, nor
    # anything outside.
    for elsewhere in (
        f"shots/{SESSIONS_FOLDER}/{assistant.id}/session.json",
        f"shots/{SESSIONS_FOLDER}/{assistant.id}/questions/2.json",
        "../settings/agent.json",
        "shots/questions/1.json",
    ):
        assert client.get(f"/agent/questions/{elsewhere}").status_code == 404, elsewhere


def test_pictures_are_served_from_the_assistant_folder_only(
    next_question: NextQuestion,  # noqa: ARG001
) -> None:
    assistant = start_session("shots", ProcessingMode.ACTIVE, PROCESSING_DIR)
    folder = PROCESSING_DIR / "shots" / SESSIONS_FOLDER / assistant.id / "pictures"
    folder.mkdir(parents=True)
    drawn = b"\x89PNG\r\n\x1a\n a picture"
    (folder / "0a1b.png").write_bytes(drawn)
    # A window's of the profile's run, as the picks' question draws them: by run, then window.
    (folder / "20261216_000000").mkdir()
    (folder / "20261216_000000" / "xmid_2.50.png").write_bytes(drawn)
    (PROCESSING_DIR / "shots" / "elsewhere.png").write_bytes(drawn)

    for picture in ("0a1b.png", "20261216_000000/xmid_2.50.png"):
        served = client.get(
            f"/agent/pictures/shots/{SESSIONS_FOLDER}/{assistant.id}/pictures/{picture}"
        )

        assert (served.status_code, served.content) == (200, drawn), picture
        assert served.headers["content-type"] == "image/png"
    for elsewhere in (
        "shots/elsewhere.png",
        f"shots/{SESSIONS_FOLDER}/{assistant.id}/session.json",
        f"shots/{SESSIONS_FOLDER}/{assistant.id}/pictures/none.png",
        f"shots/{SESSIONS_FOLDER}/..%2Felsewhere.png",
    ):
        assert client.get(f"/agent/pictures/{elsewhere}").status_code == 404, elsewhere
    (PROCESSING_DIR / "shots" / "elsewhere.png").unlink()


def test_run_lists_ignore_the_assistant_folder(next_question: NextQuestion) -> None:  # noqa: ARG001
    # A profile's session in its profile's folder, beside its runs, with a window of a set's: no run
    # of it, nor a folder of an earlier PAC's to convert.
    listed = client.get("/runs").json()
    assistant = start_session("noise", ProcessingMode.PASSIVE, PROCESSING_DIR)
    (PROCESSING_DIR / "noise" / SESSIONS_FOLDER / assistant.id / "windows" / "xmid_2.50").mkdir(
        parents=True
    )

    assert client.get("/runs").json() == listed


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


# A run of shots PACo's tools read: three windows, those inverted asked.
RUN_ID = "20261216-120000-abcd"


def _run_summary(inverted_window_count: int) -> RunSummary:
    return RunSummary(
        run_id=RUN_ID,
        profile="shots",
        mode=ProcessingMode.ACTIVE,
        state="completed",
        error=None,
        made_by="paco",
        window_receiver_count=6,
        window_length_m=15.0,
        window_count=3,
        mode_0_window_count=3,
        inverted_window_count=inverted_window_count,
        failure_count=0,
        failures=(),
        informed_depth_range_m=None,
        shear_velocity_range_m_per_s=None,
        shown_in=f"Processing's Visualization: profile shots, run {RUN_ID}",
    )


def _tool_step(name: str, result: str, *, is_error: bool = False) -> ToolStep:
    return ToolStep(
        name=name, arguments="{}", called=True, is_error=is_error, duration_s=0.1, result=result
    )


def test_an_answer_links_each_run_its_tools_read_inverted_once_by_what_was_inverted() -> None:
    soils = SoilsSummary(
        run_id=RUN_ID,
        profile="shots",
        silex_model="bundled",
        chosen="named by the user",
        state="completed",
        mode_0_window_count=3,
        covered_window_count=3,
        inverted_window_count=3,
        failure_count=0,
        failures=(),
        shown_in=f"Processing's Visualization: profile shots, run {RUN_ID}",
    )
    steps = [
        _tool_step("run_status", _run_summary(0).model_dump_json()),  # nothing inverted yet
        _tool_step("invert", _run_summary(3).model_dump_json()),
        _tool_step("run_status", _run_summary(3).model_dump_json()),  # the same run again
        _tool_step("invert_petro", soils.model_dump_json()),
        _tool_step("invert", "The run is busy.", is_error=True),
        _tool_step("guide", "PAC's guide."),
    ]

    # Its Vs and its soils, each where PAC's pages link them: Visualization's stage.
    assert agent.inverted_runs(steps) == [
        InvertedRun(folder=f"shots/{RUN_ID}", stage="inversion"),
        InvertedRun(folder=f"shots/{RUN_ID}", stage="petro"),
    ]


def test_an_answer_whose_tool_read_a_run_inverted_links_it(monkeypatch: pytest.MonkeyPatch) -> None:
    # PACo's run_status on the run, its summary stood in for: no such run on disk.
    def find_run(run_id: str, folder: Path) -> Path:
        return folder / "shots" / run_id

    def run_summary(run_folder: Path) -> RunSummary:  # noqa: ARG001
        return _run_summary(3)

    monkeypatch.setattr(paco_server, "find_run", find_run)
    monkeypatch.setattr(paco_folders, "run_summary", run_summary)
    session = agent.sessions.create(Calls("run_status", {"run_id": RUN_ID}, "Inverted.")).id
    client.post(f"/agent/sessions/{session}/messages", json={"text": "Is it inverted?"})
    answer = next(one for one in _events(session)["events"] if one["kind"] == "answer")
    agent.sessions.close(session)

    assert answer["text"] == "Inverted."
    assert answer["runs"] == [{"folder": f"shots/{RUN_ID}", "stage": "inversion"}]


def test_an_answer_stopped_midway_leaves_a_conversation_that_goes_on() -> None:
    model = Thinking()
    session = agent.sessions.create(model).id
    client.post(f"/agent/sessions/{session}/messages", json={"text": "Think it over."})
    assert model.thinking.wait(20)

    assert client.post(f"/agent/sessions/{session}/stop").status_code == 204
    body = _events(session)

    # Stopped before any step: nothing changed.
    assert [(event["kind"], event["text"]) for event in body["events"]] == [
        ("user", "Think it over."),
        ("stopped", agent.STOPPED_EARLY),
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


def test_a_conversation_deleted_while_answering_is_stopped_first() -> None:
    model = Thinking()
    session = agent.sessions.create(model)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Think it over."})
    assert model.thinking.wait(20)

    assert client.delete(f"/agent/sessions/{session.id}").status_code == 204

    assert session.id not in {one["id"] for one in client.get("/agent/sessions").json()}
    assert session.wait(20)  # its answer stopped, the conversation ended
    assert session.events[-1].kind == "stopped" and not session.busy


def test_a_conversation_deleted_answers_none_of_its_queued_messages() -> None:
    model = Thinking()
    session = agent.sessions.create(model)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "Think it over."})
    assert model.thinking.wait(20)
    client.post(f"/agent/sessions/{session.id}/messages", json={"text": "And then?"})

    assert client.delete(f"/agent/sessions/{session.id}").status_code == 204

    # Its answer stopped, the message queued behind it never answered: the conversation ended.
    assert session.wait(20)
    assert [event.kind for event in session.events] == ["user", "stopped"]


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


# ------------------------------------------------------------------- the agent's settings popup


@pytest.fixture
def fresh_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """No settings saved, none in the environment or in a .env: as a new install. Whatever a
    save puts in the environment is taken away when the test ends, PACo's settings read again."""
    from paco.settings import get_settings

    from pac import agent_settings

    monkeypatch.chdir(tmp_path)  # away from a developer's own .env
    agent_settings.SETTINGS_FILE.unlink(missing_ok=True)
    for name in (*agent_settings.NAMES.values(), agent_settings.KEY, agent_settings.WORKERS):
        monkeypatch.setenv(name, "")  # its value before the test kept, to be put back after it
        monkeypatch.delenv(name)
    get_settings.cache_clear()
    yield agent_settings.SETTINGS_FILE
    agent_settings.SETTINGS_FILE.unlink(missing_ok=True)
    get_settings.cache_clear()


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
    body = saved.json()["settings"]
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
    assert again.json()["settings"]["key_set"] is True
    assert os.environ["PACO_LLM_API_KEY"] == "sk-ant-secret"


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
    def cleared(settings: dict[str, str]) -> object:
        saved = client.put("/agent/settings", json=settings)
        assert saved.status_code == 200, saved.text
        assert saved.json()["settings"]["model"] == settings["model"]
        return saved.json()["cleared"]

    # Set for the first time: no conversation to clear, none said cleared.
    assert cleared(SERVED) is False
    session = agent.sessions.create(Says()).id
    client.post(f"/agent/sessions/{session}/messages", json={"text": "What is there?"})
    _events(session)

    # Saved unchanged: the conversation goes on.
    assert cleared(SERVED) is False
    assert session in {one["id"] for one in client.get("/agent/sessions").json()}
    # Changed: the conversations are cleared, and said so.
    assert cleared(OTHER) is True

    assert session not in {one["id"] for one in client.get("/agent/sessions").json()}
    assert client.get(f"/agent/sessions/{session}/events").status_code == 404
    # Changed again, none open: none said cleared.
    assert cleared(SERVED) is False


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


GIGABYTE = 1_000_000_000


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A machine of 12 cores and 8 GB, as PACo's rule reads it: 4 workers in half its memory."""
    import paco.settings

    monkeypatch.setattr(paco.settings, "core_count", lambda: 12)
    monkeypatch.setattr(paco.settings, "memory_bytes", lambda: 8 * GIGABYTE)


@pytest.mark.usefixtures("machine")
def test_the_workers_follow_paco_s_rule_until_set_and_keep_the_conversations(
    fresh_settings: Path,
) -> None:
    from paco.settings import get_settings

    session = agent.sessions.create(Says("Noted.")).id
    # PACo's rule in force: the cores less one, no more than half the memory holds at 1 GB each.
    assert client.get("/agent/workers").json() == {
        "worker_count": 4,
        "default_worker_count": 4,
        "memory_worker_count": 4,
    }

    saved = client.put("/agent/workers", json={"worker_count": 2})

    assert saved.status_code == 200 and saved.json()["worker_count"] == 2
    # Kept beside the model's settings, PACo's next job taking them; the conversations kept.
    assert "PACO_WORKERS=2" in fresh_settings.read_text(encoding="utf-8")
    assert get_settings().workers == 2
    assert session in [one["id"] for one in client.get("/agent/sessions").json()]
    # PACo's rule's count: kept empty, the rule in force again (it follows the machine).
    assert client.put("/agent/workers", json={"worker_count": 4}).json()["worker_count"] == 4
    assert "PACO_WORKERS=\n" in fresh_settings.read_text(encoding="utf-8")
    assert get_settings().workers == 4
    assert client.put("/agent/workers", json={"worker_count": 0}).status_code == 422


@pytest.mark.usefixtures("machine")
def test_the_model_and_the_workers_each_keep_the_other(fresh_settings: Path) -> None:
    sent = {"provider": "anthropic", "model": "claude-opus-5-5", "api_key": "sk-ant-secret"}
    assert client.put("/agent/settings", json=sent).status_code == 200

    assert client.put("/agent/workers", json={"worker_count": 2}).status_code == 200
    assert client.put("/agent/settings", json={**sent, "api_key": None}).status_code == 200

    kept = fresh_settings.read_text(encoding="utf-8")
    assert "PACO_WORKERS=2" in kept and "PACO_LLM_API_KEY=sk-ant-secret" in kept


@pytest.mark.usefixtures("machine")
def test_the_popups_workers_win_over_a_dotenv(
    fresh_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paco.settings import Settings, get_settings

    del fresh_settings  # nothing saved
    # PAC run from a folder whose .env names 3 workers: in force, PACo's rule apart.
    (tmp_path / ".env").write_text("PACO_WORKERS=3\n", encoding="utf-8")
    monkeypatch.setitem(Settings.model_config, "env_file", ".env")
    assert client.get("/agent/workers").json()["worker_count"] == 3

    # PACo's rule's count saved: kept, over the .env's.
    assert client.put("/agent/workers", json={"worker_count": 4}).json()["worker_count"] == 4
    assert get_settings().workers == 4


@pytest.mark.usefixtures("machine")
def test_paco_s_rule_saved_wins_over_a_shell_s_workers_at_every_start(
    fresh_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paco.settings import get_settings

    from pac import agent_settings

    # PACo's rule's count saved while PAC runs with none named (compose): kept empty, the rule.
    assert client.put("/agent/workers", json={"worker_count": 4}).json()["worker_count"] == 4
    assert "PACO_WORKERS=\n" in fresh_settings.read_text(encoding="utf-8")

    # PAC started again from a shell naming 3 workers, or with none: the rule still, 4.
    for named in ("3", None):
        if named is None:
            monkeypatch.delenv("PACO_WORKERS", raising=False)
        else:
            monkeypatch.setenv("PACO_WORKERS", named)
        agent_settings.load()
        get_settings.cache_clear()
        assert get_settings().workers == 4


@pytest.fixture
def own_choices() -> Iterator[None]:
    """PAC's file of what the sets try taken away after the test, its asserts failed or not."""
    yield
    assistant_choices.FILE.unlink(missing_ok=True)


@pytest.mark.usefixtures("own_choices")
def test_choices_saved_keep_the_conversations() -> None:
    session = agent.sessions.create(Says("Noted.")).id
    dumped = client.get("/agent/choices").json()["defaults"]

    saved = client.put("/agent/choices", json=dumped | {"mute_cone_widening": 2.0})

    assert saved.status_code == 200
    assert session in [one["id"] for one in client.get("/agent/sessions").json()]
