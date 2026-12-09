"""PACo's role sends the user to PAC's pages by their names, by app: they are the pages of PAC's
menu, each named, but the home page and the agent's own."""

import re
from pathlib import Path

from paco import prompts

APP = Path(__file__).parents[1] / "frontend" / "src" / "App.tsx"
# The pages of the menu PACo's role does not send the user to, by app: the home page, and the
# agent's own (the user is there).
LEFT_OUT = {("Processing", "Home"), ("Processing", "AI agent")}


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


def test_the_pages_the_assistant_names_are_pacs_menu() -> None:
    named = {(app, page) for app, pages in prompts.PAC_PAGES.items() for page in pages}
    menu = _menu()

    assert {"Processing", "Modeling"} == {app for app, _ in menu}  # the menu read
    unnamed = menu - LEFT_OUT - named
    assert named == menu - LEFT_OUT, {"not in the menu": named - menu, "unnamed": unnamed}
