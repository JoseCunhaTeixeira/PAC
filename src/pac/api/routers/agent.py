"""The chat page: conversations with PACo's agent (pac.agent), polled like PAC's jobs, and its
assistant's questions with their sets' pictures (pac.io.assistant); and the agent's settings
popup: its model and the model's test, the assistant's workers (pac.agent_settings) and what it
tries (pac.assistant_choices)."""

import logging
import time
from typing import TYPE_CHECKING

import anyio
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse
from paco.assistant.choices import Choices
from paco.assistant.questions import Question
from pydantic import ValidationError

from pac import agent_settings, assistant_choices
from pac.agent import AgentUnavailable, SessionBusy, save_settings, sessions, status
from pac.api.answers import answered
from pac.io import assistant
from pac.models.agent import (
    AgentSettings,
    AgentSettingsRequest,
    AgentStatus,
    AssistantChoices,
    AssistantWorkers,
    AssistantWorkersRequest,
    ConnectionTest,
    MessageRequest,
    NewSession,
    SavedSettings,
    SessionEvents,
    SessionInfo,
)

if TYPE_CHECKING:
    from paco.llm.settings import ModelSettings

# How long a connection test waits for the model, in seconds.
TEST_S = 60.0

logger = logging.getLogger(__name__)

router = APIRouter(tags=["agent"])


@router.get("/agent/status")
def get_status() -> AgentStatus:
    return status()


@router.get("/agent/sessions")
def list_sessions() -> list[SessionInfo]:
    """The conversations this server keeps, the latest first: the page finds the one it left."""
    return sessions.listed()


@router.post("/agent/sessions", status_code=201)
def create_session() -> NewSession:
    try:
        return NewSession(id=sessions.create().id)
    except AgentUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/agent/sessions/{session_id}/messages", status_code=202)
def send_message(session_id: str, message: MessageRequest) -> Response:
    """The message answered after those before it: at once, or once the answer running ends;
    its turn's tool calls carry what a choosing page's answer names."""
    session = sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Unknown conversation: {session_id}")
    try:
        session.ask(message.text, message.answering)
    except AgentUnavailable as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc
    return Response(status_code=202)


@router.get("/agent/sessions/{session_id}/events")
def get_events(session_id: str, after: int = 0) -> SessionEvents:
    session = sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Unknown conversation: {session_id}")
    return session.events_after(after)


@router.post("/agent/sessions/{session_id}/stop", status_code=204)
def stop_session(session_id: str) -> Response:
    """Stop the answer running and everything it started: at once, what had finished kept,
    nothing half-written. Nothing to stop is no error."""
    session = sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Unknown conversation: {session_id}")
    session.stop()
    return Response(status_code=204)


@router.delete("/agent/sessions/{session_id}", status_code=204)
def close_session(session_id: str) -> Response:
    if not sessions.close(session_id):
        raise HTTPException(status_code=404, detail=f"Unknown conversation: {session_id}")
    return Response(status_code=204)


@router.get("/agent/questions/{file:path}")
def get_question(file: str) -> Question:
    """A question of PACo's assistant, as it wrote it: by its file in the processing folder, a
    question event's text."""
    return answered(lambda: assistant.question(file))


@router.get("/agent/pictures/{file:path}")
def get_picture(file: str) -> FileResponse:
    """A picture of a question's set: by its question's session and its own file
    (<question.session>/<picture.file>)."""
    return FileResponse(answered(lambda: assistant.picture_path(file)), media_type="image/png")


@router.get("/agent/settings")
def get_settings() -> AgentSettings:
    """The agent's settings in force, the API key left out (whether one is set)."""
    return agent_settings.current()


@router.put("/agent/settings")
def put_settings(given: AgentSettingsRequest) -> SavedSettings:
    """The agent's settings saved and applied, once PACo takes them: refused, saying what is
    missing or wrong, otherwise; refused while an answer runs (409). Changed, they clear the
    conversations (pac.agent.save_settings), the answer saying whether any was; the next ones
    take them."""
    _model_settings(given)
    try:
        return save_settings(given)
    except SessionBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/agent/choices")
def get_choices() -> AssistantChoices:
    """What the assistant's sets try and PACo's own, as the popup shows them: refused (422),
    naming the file and the key, while PAC's file of them cannot be read."""
    try:
        return assistant_choices.current()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.put("/agent/choices")
def put_choices(given: Choices) -> AssistantChoices:
    """What the assistant's sets try, saved in PAC's file once PACo's model takes them (a 422
    naming each value it refuses): from each line's next set on, the conversations kept."""
    return assistant_choices.save(given)


@router.delete("/agent/choices")
def delete_choices() -> AssistantChoices:
    """PAC's file of what the sets try written anew, every value PACo's: one broken by hand too."""
    return assistant_choices.reset()


@router.get("/agent/workers")
def get_workers() -> AssistantWorkers:
    """The worker processes the assistant's jobs take, PACo's rule's and the memory's."""
    return agent_settings.workers()


@router.put("/agent/workers")
def put_workers(given: AssistantWorkersRequest) -> AssistantWorkers:
    """The worker processes the assistant's jobs take, kept: from PACo's next job on, the
    conversations kept."""
    return agent_settings.save_workers(given.worker_count)


@router.post("/agent/settings/test")
async def test_settings(given: AgentSettingsRequest) -> ConnectionTest:
    """One short call to the model the popup's settings name (saved or not): what the popup says
    of the connection. A few tokens."""
    from paco.llm.chat import chat_model, tried

    settings = _model_settings(given)
    started_s = time.monotonic()
    try:
        # Asked once, within a minute: the popup counts it down.
        with anyio.fail_after(TEST_S):
            await tried(chat_model(settings, reconnect_s=0))
    except TimeoutError:
        return ConnectionTest(ok=False, error=f"No answer within {TEST_S:g} s.")
    except Exception as exc:  # a key refused, a model not there, a server down: said as such
        return ConnectionTest(ok=False, error=f"{type(exc).__name__}: {exc}")
    return ConnectionTest(ok=True, duration_s=round(time.monotonic() - started_s, 2))


def _model_settings(given: AgentSettingsRequest) -> ModelSettings:
    """PACo's settings of the model `given` names (the key set when the popup sent none); 422,
    saying what is missing or wrong, when PACo refuses them."""
    from paco.llm.settings import NO_KEY, ModelSettings

    values = agent_settings.values_of(given)
    try:
        return ModelSettings(
            _env_file=None,  # pyright: ignore[reportCallIssue]
            llm_provider=values[agent_settings.NAMES["provider"]],  # pyright: ignore[reportArgumentType]
            llm_model=values[agent_settings.NAMES["model"]],
            llm_base_url=values[agent_settings.NAMES["base_url"]] or None,
            llm_api_key=values[agent_settings.KEY] or NO_KEY,  # pyright: ignore[reportArgumentType]
            llm_context=given.context_token_count,
        )
    except ValidationError as exc:
        problems = "; ".join(
            f"PACO_{problem['loc'][0]}".upper() + f" ({problem['msg']})" for problem in exc.errors()
        )
        raise HTTPException(status_code=422, detail=f"Set {problems}.") from exc
