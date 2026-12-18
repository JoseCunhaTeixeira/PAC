"""The agent's settings, as its settings popup sets them: its model, on a provider's API (its
name and the key) or on a server speaking OpenAI's chat API, the user's or any other (its address,
its name, its key, its context), and the worker processes the assistant's jobs take. Kept in PAC's
settings folder (SETTINGS_FILE, its owner's alone on every system: it holds the API key) and
applied over the environment's (compose's .env), where PACo reads them as PACO_LLM_* and
PACO_WORKERS."""

import logging
import os
import threading
from collections.abc import Collection
from pathlib import Path

from paco.llm.settings import NO_KEY
from paco.settings import default_workers, get_settings, memory_workers
from sigpipe.io.text import read_hand_written

from pac.io.paths import SETTINGS_DIR
from pac.io.private import is_private, make_private, write_private
from pac.models.agent import AgentSettings, AgentSettingsRequest, AssistantWorkers

logger = logging.getLogger(__name__)

# The agent's settings file, named as PAC named its chat before (its assistant): the user's
# file, kept under its name.
SETTINGS_FILE = SETTINGS_DIR / "assistant.env"
# Held while the settings are saved and applied, and while a conversation takes its copy of them
# (pac.agent): a conversation never runs with half of a save.
LOCK = threading.RLock()

# The popup's settings, by the names PACo reads them under; the key apart, never shown. A file an
# older PAC saved may hold others (its modes' PACO_AGENT_*): never read, gone at the next save.
NAMES = {
    "provider": "PACO_LLM_PROVIDER",
    "model": "PACO_LLM_MODEL",
    "base_url": "PACO_LLM_BASE_URL",
    "context_token_count": "PACO_LLM_CONTEXT",
}
KEY = "PACO_LLM_API_KEY"
# The worker processes the assistant's jobs take, kept only where not PACo's rule's.
WORKERS = "PACO_WORKERS"
# The workers the environment PAC started with names (compose, a shell), read before any save
# changes it; empty, none: the popup's are then kept whatever they are, to win over them.
STARTING_WORKERS = os.environ.get(WORKERS) or None


def load() -> None:
    """The kept settings applied over the environment's, and over a .env file's, which PACo reads
    after the environment: an empty one is one not set, as PACo reads it. When PAC starts, and
    after each save."""
    os.environ.update(kept())


def kept() -> dict[str, str]:
    """The settings the popup saved, by PACo's names; none before the first save. A file others
    may read (copied in, or kept by a PAC that left that to its folder) is made its owner's alone
    first."""
    if not SETTINGS_FILE.is_file():
        return {}
    try:
        if not is_private(SETTINGS_FILE):
            make_private(SETTINGS_FILE)
    except OSError as error:
        logger.warning("%s could not be made its owner's alone: %s", SETTINGS_FILE, error)
    found: dict[str, str] = {}
    for line in SETTINGS_FILE.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() in (*NAMES.values(), KEY, WORKERS):
            found[name.strip()] = value.strip()
    return found


def current() -> AgentSettings:
    """The settings in force, as PACo reads them: the environment's (the kept ones applied over
    them), else the .env file's of the folder PAC runs from."""
    file = _dotenv()

    def setting(name: str) -> str:
        return os.environ[name] if name in os.environ else file.get(name, "")

    context = setting(NAMES["context_token_count"])
    return AgentSettings(
        provider=setting(NAMES["provider"]) or None,
        model=setting(NAMES["model"]),
        base_url=setting(NAMES["base_url"]),
        context_token_count=int(context) if context.isdigit() and int(context) > 0 else None,
        key_set=setting(KEY) not in ("", NO_KEY),
    )


def _dotenv() -> dict[str, str]:
    """The popup's settings in the .env file of the folder PAC runs from (dotenv)."""
    return dotenv((*NAMES.values(), KEY))


def dotenv(names: Collection[str]) -> dict[str, str]:
    """Settings `names` in the .env file of the folder PAC runs from, which PACo reads after the
    environment (compose's .env, when PAC runs outside its container)."""
    path = Path(".env")
    if not path.is_file():
        return {}
    found: dict[str, str] = {}
    for line in read_hand_written(path).splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and name.strip() in names:
            found[name.strip()] = value.strip().strip("'\"")
    return found


def values_of(given: AgentSettingsRequest) -> dict[str, str]:
    """`given` by PACo's names, the key the one in force when the popup sent none."""
    values = {
        NAMES["provider"]: given.provider.strip(),
        NAMES["model"]: given.model.strip(),
        NAMES["base_url"]: given.base_url.strip(),
        NAMES["context_token_count"]: (
            str(given.context_token_count) if given.context_token_count is not None else ""
        ),
    }
    key = (
        os.environ.get(KEY, _dotenv().get(KEY, ""))
        if given.api_key is None
        else given.api_key.strip()
    )
    values[KEY] = "" if key == NO_KEY else key
    if any("\n" in value for value in values.values()):
        raise ValueError("A setting has a line break. Remove it.")
    return values


def save(given: AgentSettingsRequest) -> AgentSettings:
    """`given` kept, the workers kept as they were (_write), and applied."""
    values = values_of(given)
    with LOCK:
        workers = kept().get(WORKERS)
        _write(values if workers is None else values | {WORKERS: workers})
        load()
        return current()


def workers() -> AssistantWorkers:
    """The worker processes the assistant's jobs take, as PACo reads them (the kept ones applied
    over the environment's, else the .env file's, else its rule's), its rule's and the memory's."""
    return AssistantWorkers(
        worker_count=get_settings().workers,
        default_worker_count=default_workers(),
        memory_worker_count=memory_workers(),
    )


def save_workers(worker_count: int) -> AssistantWorkers:
    """`worker_count` the workers of PACo's next job on (one running keeps its own), kept with the
    model's settings (_write): none kept where PACo's rule gives it (it then follows the machine),
    unless the environment PAC started with (STARTING_WORKERS) or the .env file of the folder PAC
    runs from names others (the popup's win over them)."""
    with LOCK:
        values = {name: value for name, value in kept().items() if name != WORKERS}
        if worker_count != default_workers() or STARTING_WORKERS or dotenv((WORKERS,)):
            values[WORKERS] = str(worker_count)
        _write(values)
        os.environ.pop(WORKERS, None)
        load()
        get_settings.cache_clear()
        return workers()


def _write(values: dict[str, str]) -> None:
    """`values` kept, by PACo's names, in a file its owner alone may read or write
    (pac.io.private: private from its creation, before the key is written in it). Written whole
    beside, then put in place: never read half-written."""
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    write_private(SETTINGS_FILE, "".join(f"{name}={value}\n" for name, value in values.items()))
