"""PACo's agent in PAC: the chat page's conversations, each an agent in this process whose tools
are PACo's server's (paco.server: its assistant's), called in-process on PAC's own folders, so that
its runs are PAC's runs, its questions ending a turn as events of the conversation. Its model is
a provider's API or the user's server (PACO_LLM_*: PACo's paco.llm), as the agent's settings say
(pac.agent_settings).

Without a model, with a model server that does not answer, or with a key or a model the
provider's API refuses, `status` says what is wrong and the rest of PAC is unaffected: PACo's chat
(its model, its server) is imported once a conversation starts or its model is checked."""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import threading
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import anyio.from_thread
import anyio.lowlevel
import anyio.to_thread
from paco.jobs import JOBS, Job
from pydantic import ValidationError

from pac import agent_settings, assistant_choices
from pac.io.paths import (
    MODELING_DIR,
    PROCESSING_DIR,
    RECORDS_DIR,
    SETTINGS_DIR,
    SILEX_MODELS_DIR,
)
from pac.models.agent import (
    AgentSettingsRequest,
    AgentStatus,
    ChatEvent,
    EventKind,
    InvertedRun,
    InvertedStage,
    SavedSettings,
    SessionEvents,
    SessionInfo,
    Tokens,
)

if TYPE_CHECKING:
    from paco.agent.loop import Agent
    from paco.assistant.questions import Answering
    from paco.llm.protocol import ChatModel
    from paco.llm.settings import ModelSettings
    from paco.stopping import Signal

logger = logging.getLogger(__name__)

# Where the conversations are saved, one JSON file each, when they end: beside the chat's
# settings, its owner's alone.
CONVERSATIONS_DIR = SETTINGS_DIR / "conversations"
# PAC's user guide, a `## ` section a page, which the chat reads (PACo's guide tool).
GUIDE_FILE = Path(__file__).with_name("guide.md")
# Why the settings cannot change now.
ANSWERING = "An answer is running. Let it finish or stop it to change settings."
# Conversations kept at once: a new one past this closes the oldest idle one.
MAX_SESSIONS = 8
# What a stopped answer says, in the conversation: a step of it begun, or none (PACo's job it
# stopped says how it ended: _stopped).
STOPPED = "Stopped. What had finished is kept. Nothing else changed."
STOPPED_EARLY = "Stopped before any step: nothing changed."
# How long a stopped answer waits for PACo's job it stopped to end, to say what it kept, s.
STOP_WAIT_S = 30.0


# How long the check of the model's API waits (a server's, or a provider's), in seconds, as the
# popup's connection test (TEST_S): half for the connection, half for the answer. The chat page
# counts it down.
CHECK_S = 60.0


class AgentUnavailable(RuntimeError):
    """The agent cannot run: the message says why and what to do."""


class SessionBusy(RuntimeError):
    """A conversation is still answering the last message."""


def status() -> AgentStatus:
    """Whether the chat can run: its model set, and the model's API taking it: a model server of
    the user's answering, a provider's taking the key and knowing the model. Asked each time the
    chat page opens: a key revoked since it was saved is found there, before any message."""
    try:
        _, settings = snapshot()
    except AgentUnavailable as error:
        return AgentStatus(available=False, reason=str(error))
    return _checked(settings)


def _checked(settings: ModelSettings) -> AgentStatus:
    """Whether a conversation can run with the model `settings` name: a model server of the
    user's answering, as an address the settings give a provider's API (a proxy in front of it);
    a provider's own API taking the key and knowing the model."""
    found = AgentStatus(available=False, model=settings.llm_model, provider=settings.llm_provider)
    from paco.llm.chat import unanswered

    # Reached as the popup's connection test reaches it (a company's gateway: its certificates,
    # which may take seconds to answer, and answer anything).
    if (reason := unanswered(settings, CHECK_S)) is not None:
        return found.model_copy(update={"reason": reason})
    return found.model_copy(update={"available": True})


# How many times the settings PACo runs with changed since PAC started, counted while
# pac.agent_settings.LOCK is held: a conversation made with older settings ends.
_changes: int = 0


def snapshot() -> tuple[int, ModelSettings]:
    """The settings a new conversation runs with, read at once, never half of a save: the changes
    they follow, and the model's (AgentUnavailable while the model is not set)."""
    with agent_settings.LOCK:
        return _changes, _settings()


def save_settings(given: AgentSettingsRequest) -> SavedSettings:
    """`given` saved and applied (pac.agent_settings), while no conversation answers (SessionBusy
    otherwise, nothing saved). When they change what PACo runs with (the model, its address, its
    key, its context), the conversations are cleared: each deleted, its transcript saved, an
    answer that started meanwhile stopped first; the next message starts a new conversation with
    them. Saved unchanged, the conversations go on. The answer says whether any was cleared."""
    global _changes
    with agent_settings.LOCK:
        if sessions.answering():
            raise SessionBusy(ANSWERING)
        before = _in_force()
        saved = agent_settings.save(given)
        changed = _in_force() != before
        if changed:
            _changes += 1
    cleared = sessions.clear() > 0 if changed else False
    return SavedSettings(settings=saved, cleared=cleared)


def _in_force() -> ModelSettings | None:
    """The model's settings PACo runs with now; None while not set."""
    try:
        return _settings()
    except AgentUnavailable:
        return None


# The model's settings by the names the AI agent's settings popup gives their fields.
_SETTING_NAMES = {
    "llm_api": "Provider",
    "llm_base_url": "Address",
    "llm_model": "Model",
    "llm_api_key": "API key",
    "llm_context": "Context",
}


def _settings() -> ModelSettings:
    from paco.llm.settings import ModelSettings

    try:
        return ModelSettings()  # pyright: ignore[reportCallIssue]  # from the environment
    except ValidationError as error:
        named = ", ".join(
            _SETTING_NAMES.get(str(problem["loc"][0]), str(problem["loc"][0]))
            for problem in error.errors()
        )
        raise AgentUnavailable(
            f"The agent has no model yet. Choose one in its settings ({named})."
        ) from error


def _use_pacs_folders() -> None:
    """PACo's tools read PAC's profiles (its field profiles and its drawings' profiles), write PAC's
    runs and its assistant's sessions, invert with PAC's Silex models, read PAC's guide
    (GUIDE_FILE) and try PAC's choices (pac.assistant_choices); its worker processes the popup's
    (pac.agent_settings), else PACo's rule's, sized from the machine."""
    from paco.settings import get_settings

    assistant_choices.write_where_needed()
    os.environ["PACO_RECORDS_DIR"] = str(RECORDS_DIR)
    os.environ["PACO_MODELING_DIR"] = str(MODELING_DIR)
    os.environ["PACO_PROCESSING_DIR"] = str(PROCESSING_DIR)
    os.environ["PACO_SILEX_MODELS_DIR"] = str(SILEX_MODELS_DIR)
    os.environ["PACO_GUIDE_FILE"] = str(GUIDE_FILE)
    os.environ["PACO_ASSISTANT_CHOICES_FILE"] = str(assistant_choices.FILE)
    get_settings.cache_clear()


class Session:
    """One conversation: its agent answers in a thread of its own, one message at a time, a
    message sent while it answers queued behind; the page polls the events. An answer can be
    stopped: at once, and everything it started (see paco.stopping), what had finished kept,
    nothing half-written; the messages queued behind it are answered after."""

    def __init__(
        self, model: ChatModel | None = None, settings: ModelSettings | None = None
    ) -> None:
        self.id = uuid.uuid4().hex
        # The model it runs with, for its whole life: the settings when it was made
        # (pac.agent.snapshot), a change of them clearing it (save_settings); none for a
        # scripted `model`.
        self._settings = settings
        self.events: list[ChatEvent] = []
        self.busy = False  # answering, or a message waits to be
        self._queued: list[str] = []  # the messages sent behind the answer running, in order
        self.stopping = False  # a stop was asked, and the answer has not ended yet
        self.progress: str | None = None  # the running tool's latest progress, while busy
        self.closed = False
        self._ending = False  # closed: what waits is dropped as the conversation ends
        self.answer_count = 0  # the answers ended so far
        self.tokens: Tokens | None = None  # the model's, for those answers
        self.started_at = self.updated_at = datetime.now(UTC)
        self._model = model
        # The messages to answer, each with what a choosing page's answer names and said sent
        # behind an answer or not; None ends the conversation.
        self._questions: queue.Queue[tuple[str, Answering | None, bool] | None] = queue.Queue()
        self._lock = threading.Lock()
        # Once the conversation runs: the name PACo's tools know it by (their jobs carry it),
        # PACo's stop, the running answer's scope, and its loop.
        self.conversation: str | None = None
        self._signal: Signal | None = None
        self._scope: anyio.CancelScope | None = None
        self._loop: anyio.lowlevel.EventLoopToken | None = None
        self._thread = threading.Thread(target=self._run, name=f"agent-{self.id[:8]}", daemon=True)
        self._thread.start()

    def ask(self, text: str, answering: Answering | None = None) -> None:
        """`text` answered after the messages sent before it: its turn begun at once, or, sent
        behind an answer, queued until its own begins; each tool call of its turn carrying
        `answering`, what a choosing page's answer names (PACo checks it)."""
        with self._lock:
            if self.closed:
                raise AgentUnavailable("This conversation has ended. Start a new one.")
            behind = self.busy
            if behind:
                self._queued.append(text)
            else:
                self._add("user", text)
            self.busy = True
        self._questions.put((text, answering, behind))

    def events_after(self, after: int) -> SessionEvents:
        """The events after the first `after` and where the conversation stands, read together:
        an answer's last event never apart from its end, a queued message in the events or the
        queue; a tool's progress while PACo's job goes alone (the model writing on after it, a
        message is taken)."""
        with self._lock:
            return SessionEvents(
                events=self.events[after:],
                busy=self.busy,
                queued=list(self._queued),
                stopping=self.stopping,
                progress=self.progress if _pacos_job(self.conversation) is not None else None,
                closed=self.closed,
            )

    def info(self) -> SessionInfo:
        with self._lock:
            title = next((event.text for event in self.events if event.kind == "user"), "")
            return SessionInfo(
                id=self.id,
                title=title,
                busy=self.busy,
                closed=self.closed,
                started_at=self.started_at,
                updated_at=self.updated_at,
                answer_count=self.answer_count,
                tokens=self.tokens,
            )

    def stop(self) -> bool:
        """Stop the answer running, and everything it started: at once, what had finished kept,
        nothing half-written. False when no answer runs."""
        with self._lock:
            if not self.busy:
                return False
            self.stopping = True
            # The answer running's own stop: the one a message queued behind begins with is
            # another, never stopped by this.
            event = self._signal.event if self._signal is not None else None
            scope, loop = self._scope, self._loop
        # The answer first (this waits until its loop has it), then its tools: a tool that ended
        # first would have its answer go on without it.
        if scope is not None and loop is not None:
            with contextlib.suppress(RuntimeError):  # the conversation's loop has just ended
                anyio.from_thread.run_sync(scope.cancel, token=loop)
        if event is not None:
            event.set()
        return True

    def close(self) -> None:
        """End the conversation: the messages queued behind its answer dropped, never answered."""
        with self._lock:
            self._ending = True
            self._queued.clear()
        self._questions.put(None)

    def wait(self, duration_s: float) -> bool:
        """Whether the conversation ended (its transcript saved) within `duration_s` s."""
        self._thread.join(duration_s)
        return not self._thread.is_alive()

    def _add(
        self,
        kind: EventKind,
        text: str,
        tokens: Tokens | None = None,
        runs: Sequence[InvertedRun] = (),
    ) -> None:
        index = len(self.events)
        self.events.append(
            ChatEvent(index=index, kind=kind, text=text, tokens=tokens, runs=list(runs))
        )
        self.updated_at = datetime.now(UTC)

    def _on_event(self, line: str) -> None:
        """PACo's loop reports tool calls and failures (steps), and a running tool's progress
        (indented lines): the latter is shown live, not kept."""
        text = line.strip()
        with self._lock:
            if line.startswith("   ") and not text.startswith(("failed:", "(")):
                self.progress = text
            else:
                self._add("step", text)

    def _on_question(self, file: str) -> None:
        """A question of PACo's assistant, which ends the answer: its file in the processing
        folder, the page's to open."""
        with self._lock:
            self._add("question", file)

    def _finish(
        self,
        kind: EventKind,
        text: str,
        tokens: Tokens | None = None,
        runs: Sequence[InvertedRun] = (),
    ) -> None:
        """The answer ended (`kind`: answered, failed or stopped); `tokens`, the model's for
        it; `runs`, those its tools read inverted. Busy still while a message waits."""
        with self._lock:
            self._add(kind, text, tokens, runs)
            if tokens is not None:
                self.tokens = tokens if self.tokens is None else self.tokens + tokens
            self.answer_count += 1
            self.busy = bool(self._queued)
            self.stopping = False
            self.progress = None

    def _run(self) -> None:
        anyio.run(self._converse)

    async def _converse(self) -> None:
        from mcp import Client
        from paco.agent.loop import Agent, Limits
        from paco.agent.record import save_transcript
        from paco.llm.chat import chat_model
        from paco.server import ASKING_TOOLS, server
        from paco.stopping import SIGNAL, Signal

        agent: Agent | None = None
        name = "scripted"
        # The model's client made here, from the settings: closed in this loop as it ends.
        made = None
        try:
            settings = (self._settings or _settings()) if self._model is None else None
            model: ChatModel
            if settings is not None:
                name = settings.llm_model
                model = made = chat_model(settings)
            else:
                assert self._model is not None
                model = self._model
            _use_pacs_folders()
            # PACo's stop for this conversation, set before its server starts: the calls its
            # tasks run inherit it.
            signal = Signal()
            SIGNAL.set(signal)
            with self._lock:
                self._signal = signal
                self._loop = anyio.lowlevel.current_token()
            async with Client(server) as tools:
                limits = Limits.of(settings) if settings is not None else None
                agent = await Agent.start(
                    tools,
                    model,
                    on_event=self._on_event,
                    limits=limits,
                    asking_tools=ASKING_TOOLS,
                    on_question=self._on_question,
                )
                self.conversation = str(agent.meta["conversation"])
                while (sent := await anyio.to_thread.run_sync(self._questions.get)) is not None:
                    question, answering, behind = sent
                    with self._lock:
                        if self._ending:  # closed: dropped
                            continue
                        if behind:  # queued: its turn begins
                            self._queued.pop(0)
                            self._add("user", question)
                        signal.renew()  # its own stop, a stop of the answer before never its
                    answer: str | None = None
                    failed: Exception | None = None
                    first = len(agent.steps)
                    # What ended before this answer, to tell the job it stops from them.
                    before = _ended_job()
                    with self._lock:
                        first_event = len(self.events)
                    with anyio.CancelScope() as scope:
                        with self._lock:
                            self._scope = scope
                            if self.stopping:  # stopped before the answer began
                                signal.stop()
                                scope.cancel()
                        try:
                            answer = await agent.answer(question, answering)
                        except Exception as error:
                            logger.exception("The agent failed to answer in session %s", self.id)
                            failed = error
                    with self._lock:
                        self._scope = None
                    spent = _tokens(agent.steps[first:])
                    inverted = inverted_runs(agent.steps[first:])
                    if failed is not None:
                        error = f"{type(failed).__name__}: {failed}"
                        self._finish("error", error, spent, inverted)
                    elif answer is None:
                        with self._lock:
                            stepped = any(
                                event.kind == "step" for event in self.events[first_event:]
                            )
                        note, asked = await anyio.to_thread.run_sync(
                            _stopped, self.conversation, before, stepped
                        )
                        if asked is not None:  # the job ended with its question: shown
                            self._on_question(asked)
                        self._finish("stopped", note, spent, inverted)
                    else:
                        self._finish("answer", answer, spent, inverted)
        except AgentUnavailable as error:
            self._finish("error", str(error))
        except Exception as error:
            logger.exception("The agent's session %s stopped", self.id)
            self._finish("error", f"{type(error).__name__}: {error}")
        finally:
            with self._lock:
                # Ended: nothing answers, nor will a message left waiting by a failure.
                self.closed = True
                self.busy = False
                self._queued.clear()
            if made is not None:
                with anyio.CancelScope(shield=True):
                    await made.aclose()
            if agent is not None and agent.steps:
                try:
                    save_transcript(agent.transcript(name), CONVERSATIONS_DIR)
                except Exception:
                    logger.exception("Could not save the conversation of session %s", self.id)


def inverted_runs(steps: Sequence[object]) -> list[InvertedRun]:
    """The runs PACo's tools read inverted among `steps`: a run's summary with windows inverted,
    its Vs or its soils, each once, as first read."""
    from paco.agent.record import ToolStep
    from paco.folders import RunSummary, SoilsSummary

    summaries: dict[InvertedStage, type[RunSummary] | type[SoilsSummary]] = {
        "inversion": RunSummary,
        "petro": SoilsSummary,
    }
    found: list[InvertedRun] = []
    for step in steps:
        if not isinstance(step, ToolStep) or step.is_error:
            continue
        for stage, kind in summaries.items():
            try:
                summary = kind.model_validate_json(step.result)
            except ValidationError:
                continue
            run = InvertedRun(folder=f"{summary.profile}/{summary.run_id}", stage=stage)
            if summary.inverted_window_count > 0 and run not in found:
                found.append(run)
    return found


def _tokens(steps: Sequence[object]) -> Tokens | None:
    """The model's tokens over its calls among `steps`; none when it told none (a server that
    reports no usage, a scripted model)."""
    from paco.agent.record import ModelStep

    calls = [s for s in steps if isinstance(s, ModelStep) and s.prompt_tokens is not None]
    if not calls:
        return None
    return Tokens(
        prompt_token_count=sum(call.prompt_tokens or 0 for call in calls),
        cached_token_count=sum(call.cached_tokens or 0 for call in calls),
        completion_token_count=sum(call.completion_tokens or 0 for call in calls),
    )


class Sessions:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self, model: ChatModel | None = None) -> Session:
        """A new conversation, with the settings read at once; raises AgentUnavailable, with the
        reason, when the chat cannot run (a scripted `model` needs no model server). Made while
        the settings changed, it is made again, with them."""
        session, changes = self._made(model)
        if changes != _changes:
            self.close(session.id)
            session, _ = self._made(model)
        return session

    def _made(self, model: ChatModel | None) -> tuple[Session, int]:
        """A new conversation, kept, and the changes of the settings it follows."""
        changes, settings = _changes, None
        if model is None:
            changes, settings = snapshot()
            if not (found := _checked(settings)).available:
                raise AgentUnavailable(found.reason or "The agent is not available.")
        session = Session(model, settings)
        with self._lock:
            idle = [one for one in self._sessions.values() if not one.busy]
            while len(self._sessions) >= MAX_SESSIONS and idle:
                oldest = idle.pop(0)
                oldest.close()
                del self._sessions[oldest.id]
            self._sessions[session.id] = session
        return session, changes

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def listed(self) -> list[SessionInfo]:
        """The conversations kept, the latest first."""
        with self._lock:
            found = list(self._sessions.values())
        return sorted((one.info() for one in found), key=lambda info: info.updated_at, reverse=True)

    def answering(self) -> bool:
        """Whether a conversation is answering."""
        with self._lock:
            return any(one.busy for one in self._sessions.values())

    def clear(self) -> int:
        """Every conversation deleted, as close deletes one; how many there were."""
        with self._lock:
            found = list(self._sessions)
        for session_id in found:
            self.close(session_id)
        return len(found)

    def shut(self, duration_s: float) -> list[str]:
        """Every conversation closed as PAC stops, each one's end waited for, `duration_s` s at
        most in all: its transcript saved; PACo's job going, which outlives its conversation,
        stopped and waited for too: its run says it stopped, what finished kept. Those that did
        not end in time: each conversation by its id, PACo's job by what it is."""
        with self._lock:
            found = list(self._sessions.values())
            self._sessions.clear()
        for session in found:
            session.stop()
            session.close()
        job = _pacos_job(None)
        if job is not None:
            job.stop.set()
        deadline_s = time.monotonic() + duration_s
        left = [one.id for one in found if not one.wait(max(0.0, deadline_s - time.monotonic()))]
        if job is not None and not job.done.wait(max(0.0, deadline_s - time.monotonic())):
            left.append(f"PACo's job ({job.what})")
        return left

    def close(self, session_id: str) -> bool:
        """Delete conversation `session_id`: its answer stopped first if one runs (its work kept
        or undone as a stop does); its transcript is saved as it ends."""
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        session.stop()
        session.close()
        return True


sessions = Sessions()


def _ended_job() -> Job | None:
    """PACo's last job where it has ended: none while one goes, or where none ran."""
    job = JOBS.last
    return job if job is not None and job.done.is_set() else None


def _stopped(conversation: str | None, before: Job | None, stepped: bool) -> tuple[str, str | None]:
    """What a stopped answer of `conversation` says, and the question PACo's job asked as it
    ended (its file), where it did. PACo's job of its conversation, one it started or followed,
    not the one ended `before` it: waited for to its end (STOP_WAIT_S), its tool passing the stop
    on meanwhile, said as it ended in PACo's words (stopped, finished, refused or failed); else
    that what had finished is kept where a step of it began (`stepped`), that nothing changed
    where none did."""
    from paco.assistant.questions import Asked
    from paco.server import stop_said

    job = JOBS.last
    if (
        job is not None
        and job is not before
        and job.conversation == conversation
        and job.done.wait(STOP_WAIT_S)
        and job.stop.is_set()
    ):
        asked = job.result.question if isinstance(job.result, Asked) else None
        return f"Stopped. {stop_said(job)}", asked
    return STOPPED if stepped else STOPPED_EARLY, None


def _pacos_job(conversation: str | None) -> Job | None:
    """PACo's job going, of `conversation` (None: any conversation's)."""
    job = JOBS.last
    if job is None or job.done.is_set():
        return None
    return job if conversation is None or job.conversation == conversation else None
