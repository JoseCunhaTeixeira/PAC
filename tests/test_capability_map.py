"""PACo's role sends the user to PAC's pages by their names, by app: they are the pages of PAC's
menu, each named, but the agent's own (the home page, which the logo leads to, is not in it). PAC's
guide, which the chat reads, has a section for each page of the menu and one on the user's data,
ships with PAC, and fits a local model's context beside the prompts and the tools."""

import json
import re
import tomllib
from pathlib import Path

import anyio
from paco import prompts
from paco.agent.conversion import tools_for_model
from paco.guide import sections
from paco.llm.settings import LOCAL_CONTEXT
from paco.server import server

from pac.agent import GUIDE_FILE

APP = Path(__file__).parents[1] / "frontend" / "src" / "App.tsx"
PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"
# A token is at least this many characters, for a local model's tokenizer.
CHARACTERS_PER_TOKEN = 3
# The page of the menu PACo's role does not send the user to: the agent's own (the user is there).
LEFT_OUT = {("Processing", "AI agent")}


def _menu() -> set[tuple[str, str]]:
    """Each page of PAC's menu (App.tsx's NAV, each app's pages), by its app's label (APPS)."""
    text = APP.read_text(encoding="utf-8")
    apps = dict(re.findall(r'app: "(\w+)",\s*label: "([^"]+)"', text))
    nav = text[text.index("const NAV") : text.index("\n};", text.index("const NAV"))]
    return {
        (apps[app], page)
        for app, pages in re.findall(r"^  (\w+): \[(.*?)^  \],", nav, re.MULTILINE | re.DOTALL)
        for page in re.findall(r'\{ to: "[^"]+", label: "([^"]+)"', pages)
    }


def test_the_pages_the_agent_names_are_pacs_menu() -> None:
    named = {(app, page) for app, pages in prompts.PAC_PAGES.items() for page in pages}
    menu = _menu()

    assert {"Processing", "Modeling"} == {app for app, _ in menu}  # the menu read
    unnamed = menu - LEFT_OUT - named
    assert named == menu - LEFT_OUT, {"not in the menu": named - menu, "unnamed": unnamed}


def test_the_guide_has_a_section_for_each_page_of_the_menu() -> None:
    menu = _menu()
    # A name two apps' pages carry, said with its app's.
    shared = {page for _, page in menu if sum(page == other for _, other in menu) > 1}
    titles = {f"{app}'s {page}" if page in shared else page for app, page in menu}

    assert set(sections(GUIDE_FILE)) == titles | {"Your data"}


def test_the_guide_ships_with_pac() -> None:
    package_data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["setuptools"]

    assert GUIDE_FILE.is_relative_to(Path(__file__).parents[1] / "src" / "pac")
    assert GUIDE_FILE.name in package_data["package-data"]["pac"]


def test_the_prompts_the_tools_and_a_guide_page_fit_a_local_model() -> None:
    # Half of a local model's context, the rest for the conversation and its tools' results.
    cards = tools_for_model(anyio.run(server.list_tools))
    longest = max(len(text) for text in sections(GUIDE_FILE).values())
    characters = sum(len(prompts.prompt(name)) for name in prompts.NAMES)
    characters += len(json.dumps(cards)) + longest

    assert characters / CHARACTERS_PER_TOKEN <= LOCAL_CONTEXT / 2
