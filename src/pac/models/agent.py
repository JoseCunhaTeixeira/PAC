"""The AI agent page's data: its conversations (SessionInfo, NewSession), their events
(ChatEvent, SessionEvents), the model's tokens (Tokens) and the runs an answer links
(InvertedRun), a message sent (MessageRequest), and whether the chat can run (AgentStatus); its
settings popup's: the settings (AgentSettings, AgentSettingsRequest), their connection test
(ConnectionTest), what the assistant tries (AssistantChoices) and the workers its jobs take
(AssistantWorkers, AssistantWorkersRequest)."""

from datetime import datetime
from typing import Literal

from paco.assistant.choices import Choices
from paco.assistant.questions import Answering
from pydantic import Field
from sigpipe.objects.model import Model

from pac.models.request import Request, WorkerCount

type EventKind = Literal["user", "step", "question", "answer", "error", "stopped"]


class Tokens(Model):
    """The model's tokens: those it read (`prompt_token_count`, `cached_token_count` of them
    from the provider's cache) and those it wrote (`completion_token_count`)."""

    prompt_token_count: int = 0
    cached_token_count: int = 0
    completion_token_count: int = 0

    def __add__(self, other: Tokens) -> Tokens:
        return Tokens(
            prompt_token_count=self.prompt_token_count + other.prompt_token_count,
            cached_token_count=self.cached_token_count + other.cached_token_count,
            completion_token_count=self.completion_token_count + other.completion_token_count,
        )


# What a run was inverted for, as Visualization's stage showing it: its Vs, its soils.
type InvertedStage = Literal["inversion", "petro"]


class InvertedRun(Model):
    """A run an answer's tools read inverted: its folder (<profile>/<run_id>) and what was
    inverted (`stage`)."""

    folder: str
    stage: InvertedStage


class ChatEvent(Model):
    """A conversation's event, as the chat page shows it."""

    index: int
    # The user's message, a tool call (or its failure), a question of the assistant's (its file
    # in the processing folder), the answer, an error, a stop.
    kind: EventKind
    text: str
    # An answer's (or a failed or stopped one's): the model's tokens for it, when it told them,
    # and the runs its tools read inverted, each linked to Visualization.
    tokens: Tokens | None = None
    runs: list[InvertedRun] = Field(default_factory=list)


class SessionInfo(Model):
    """A conversation as the chat page lists them."""

    id: str
    title: str  # its first question; empty before any
    busy: bool
    closed: bool
    started_at: datetime
    updated_at: datetime
    # The answers ended so far (failed or stopped ones too), for the menu to show a new one.
    answer_count: int = 0
    # The model's tokens for its answers so far, when it told them.
    tokens: Tokens | None = None


class AgentStatus(Model):
    """Whether the chat can run, and with which model."""

    available: bool
    reason: str | None = None  # what is missing, and how to fix it
    model: str | None = None
    provider: str | None = None  # the model's


class NewSession(Model):
    """A conversation started: its id."""

    id: str


class MessageRequest(Request):
    """A message to the agent; sent from the choosing page, what its answer names (`answering`:
    its question, the row kept or the windows left out), which PACo's tools check."""

    text: str = Field(min_length=1)
    answering: Answering | None = None


class SessionEvents(Model):
    """A conversation's events after the index asked for, and its state."""

    events: list[ChatEvent]
    busy: bool  # the agent is answering
    queued: list[str]  # the messages sent behind the answer running, in order
    stopping: bool = False  # a stop was asked, and the answer has not ended yet
    progress: str | None  # the running tool's latest progress
    closed: bool  # the conversation ended (an error stopped it): start a new one


class AgentSettings(Model):
    """The settings in force, as the popup shows them: those set (saved by the popup, in the
    environment or in .env), none made up; the key never, only whether one is set."""

    provider: str | None = None
    model: str = ""
    base_url: str = ""
    context_token_count: int | None = None  # the model's context, in tokens
    key_set: bool = False


class SavedSettings(Model):
    """The agent's settings as a save left them, and whether it cleared conversations: the
    settings PACo runs with changed while some were open."""

    settings: AgentSettings
    cleared: bool


class AssistantChoices(Model):
    """What the assistant's sets try (`values`: PAC's file over PACo's) and PACo's own
    (`defaults`), as the popup shows them."""

    values: Choices
    defaults: Choices


class AssistantWorkers(Model):
    """The worker processes the assistant's jobs take, as the popup shows them: those in force
    (`worker_count`: the popup's, else PACo's rule's), PACo's rule's (`default_worker_count`: the
    cores less one, no more than the memory holds) and as many as half the memory holds at 1 GB
    each (`memory_worker_count`; None where the memory is not known), over which it cautions."""

    worker_count: int
    default_worker_count: int
    memory_worker_count: int | None


class AssistantWorkersRequest(Request):
    """The worker processes the assistant's jobs take, as the popup sends them."""

    worker_count: WorkerCount


class AgentSettingsRequest(Request):
    """The settings as the popup sends them: `api_key` None keeps the key set, empty removes
    it."""

    provider: str = Field(min_length=1)
    model: str = ""
    base_url: str = ""
    context_token_count: int | None = Field(default=None, ge=1)
    api_key: str | None = None


class ConnectionTest(Model):
    """A connection test: whether the model answered and how long it took, or the error."""

    ok: bool
    duration_s: float | None = None
    error: str | None = None
