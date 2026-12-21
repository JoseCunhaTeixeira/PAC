"""PAC's backend as the end-to-end tests serve it (playwright.config.ts): pac.api.main's app on the
port given, SPECFEM2D's runs stood in for as PAC's own tests stand in for them (tests/modeling.py's
stub_simulate: the stub's seismograms, and its dumps for the runs' waves; its stub_time_runs: a
Check's trials), and the AI agent's model by a scripted one (ScriptedAssistant), the chat set up and
ready with it; all else PAC's own: a profile modeled with its waves, and a shot's run modeled again
for its waves, by PAC's jobs, into PAC's files, read by PAC's routes, and the assistant's sets and
questions PACo's own, but PACo's checks of a profile's curves, stood in for (judged: the last window
refused, the one before marked), and each set held a moment once made (held). Its records folder
holds PAC's tests' two small profiles (tests/synthetic.py: shots and noise), which Processing's
pages compute, pick and invert, and the assistant asks."""

import itertools
import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

import uvicorn
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam
from paco.assistant import asking, finishing
from paco.assistant.record import Mark, WindowCheck
from paco.llm.protocol import Reply, ToolCall

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # PAC's folder: its tests' stand-ins

from sigpipe.algorithms.forward.waveform.fullwave import checks, shots
from sigpipe.applications.profile.manifest import MANIFEST_FILE, RunManifest
from tests.modeling import stub_simulate, stub_time_runs
from tests.synthetic import write_profiles

shots.simulate = stub_simulate
checks.time_runs = stub_time_runs


def judged(run_folder: Path, checks: dict[str, WindowCheck], *_: object) -> dict[str, WindowCheck]:
    """PACo's checks of a profile's curves (check_profile_curves) as the picks' tests read them,
    each window's re-picks kept: the last window checked refused (the air wave), the one before
    marked (a faint ridge), every other passed."""
    windows = sorted(
        RunManifest.load(run_folder / MANIFEST_FILE).windows, key=lambda one: one.xmid_m
    )
    *passed, marked, refused = [window.folder for window in windows if window.folder in checks]
    faint = Mark(check="faint_ridge", said="Prominence 1.2, under 1.5: a faint ridge.")
    air = Mark(
        check="air_wave",
        said="40 % of its wavelength range at 330-345 m/s: the air wave.",
        refuses=True,
    )
    return {
        **{folder: checks[folder].replace(verdict="passed", marks=()) for folder in passed},
        marked: checks[marked].replace(verdict="marked", marks=(faint,)),
        refused: checks[refused].replace(verdict="refused", marks=(air,)),
    }


finishing.check_profile_curves = judged

# How long an assistant's set stays computing once made, s: the small profiles' sets are made in
# under the chat's poll (a second) on an idle machine, its page then never seeing PACo compute.
SET_HOLD_S = 2.0


def held[**P, T](make: Callable[P, T]) -> Callable[P, T]:
    """`make` (PACo's make_set), its set held SET_HOLD_S once made, its progress still shown."""

    def making(*args: P.args, **kwargs: P.kwargs) -> T:
        made = make(*args, **kwargs)
        time.sleep(SET_HOLD_S)
        return made

    return making


asking.make_set = held(asking.make_set)

# What the scripted model reads in a message: a profile to start, "Take <profile>, <mode>.", and a
# row kept, as the choosing page says it ("Row <n>: <label>").
START = re.compile(r"Take (\w+), ([\w-]+)\.")
ROW = re.compile(r"Row (\d+): ")


class ScriptedAssistant:
    """The AI agent's model, scripted for the assistant's tests: a profile started afresh, a row
    kept, anything else noted in a line; a tool's result followed by "Done."."""

    name = "Scripted"
    context = None

    def __init__(self) -> None:
        self._call_ids = itertools.count(1)

    async def __call__(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionFunctionToolParam],  # noqa: ARG002
        *,
        thinking: bool | None = None,  # noqa: ARG002
    ) -> Reply:
        last = messages[-1]
        if last["role"] != "user":
            return Reply(content="Done.", tool_calls=())
        text = str(last.get("content", ""))
        if started := START.fullmatch(text):
            return self._calling("start", profile=started[1], mode=started[2], afresh=True)
        if kept := ROW.match(text):
            return self._calling("keep", row=int(kept[1]))
        return Reply(content=f"Noted: {text}", tool_calls=())

    def _calling(self, tool: str, **arguments: object) -> Reply:
        call = ToolCall(
            id=f"call_{next(self._call_ids)}", name=tool, arguments=json.dumps(arguments)
        )
        return Reply(content="", tool_calls=(call,))


def _chat_ready() -> None:
    """The chat set up (its page opens no settings by itself), ready, its conversations
    ScriptedAssistant's."""
    from pac import agent, agent_settings
    from pac.api.routers import agent as agent_routes
    from pac.models.agent import AgentSettingsRequest, AgentStatus

    agent_settings.save(
        AgentSettingsRequest(
            provider="server", model=ScriptedAssistant.name, base_url="http://127.0.0.1:9"
        )
    )
    create = agent.sessions.create
    agent.sessions.create = lambda model=None: create(model or ScriptedAssistant())
    agent_routes.status = lambda: AgentStatus(available=True, model=ScriptedAssistant.name)


# Not in the processes a processing job starts, which import this module again.
if __name__ == "__main__":
    write_profiles(Path(os.environ["PAC_RECORDS_DIR"]))
    _chat_ready()
    uvicorn.run("pac.api.main:app", host="127.0.0.1", port=int(sys.argv[1]))
