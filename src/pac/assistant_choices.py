"""PAC's file of what the assistant's sets try (FILE): PACo's choices.yaml under PAC's header, each
value commented out but those given in PACo's place. PACo reads it at each set (pac.agent names it
to PACo); the AI agent's settings popup reads and saves it (/agent/choices)."""

import yaml
from paco.assistant.choices import CHOICES_FILE as PACOS_FILE
from paco.assistant.choices import Choices
from sigpipe.objects.model import load_yaml, write_atomic

from pac.io.paths import SETTINGS_DIR
from pac.models.agent import AssistantChoices

FILE = SETTINGS_DIR / "assistant_choices.yaml"
HEADER = """\
# What PAC's assistant tries, a row each value of a list, and what every set takes: each line
# below PACo's own (its choices.yaml), commented out. Remove a line's # to change its value, from
# the next set on; a line left commented follows PACo's. Saving the AI agent's settings writes this
# file anew.

"""
# What load_yaml names the files.
WHAT = "assistant choices"


def write_where_missing() -> None:
    """FILE written where missing, PACo's values all commented out: when PAC starts, as a
    conversation does and as the popup reads it."""
    if not FILE.exists():
        _write({})


def current() -> AssistantChoices:
    """What the sets try (FILE's values over PACo's) and PACo's own. ValueError, naming the file and
    the key, for a FILE PACo cannot read."""
    write_where_missing()
    pacos = load_yaml(PACOS_FILE, Choices, WHAT)
    return AssistantChoices(values=load_yaml(FILE, Choices, WHAT, defaults=pacos), defaults=pacos)


def save(values: Choices) -> AssistantChoices:
    """`values` written to FILE, those written otherwise than PACo's uncommented alone: what the
    sets try from the next set on, as read back."""
    pacos = load_yaml(PACOS_FILE, Choices, WHAT).model_dump(mode="json")
    given = values.model_dump(mode="json")
    _write({key: value for key, value in given.items() if _written(value) != _written(pacos[key])})
    return current()


def _write(own: dict[str, object]) -> None:
    """FILE written: PACo's file past its first paragraph under HEADER, each value's line commented
    out but those of `own`'s keys, which give `own`'s value."""
    lines = PACOS_FILE.read_text(encoding="utf-8").partition("\n\n")[2].splitlines()
    written: list[str] = []
    for line in lines:
        key = line.partition(":")[0]
        if not line or line.startswith("#"):
            written.append(line)
        elif key in own:
            written.append(f"{key}: {_written(own[key])}")
        else:
            written.append(f"#{line}")
    FILE.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(FILE, HEADER + "\n".join(written) + "\n")


def _written(value: object) -> str:
    """`value` as YAML writes it on one line, flow style: read back the same, a number a number."""
    return (
        yaml.safe_dump(value, default_flow_style=True, width=float("inf"))
        .removesuffix("...\n")
        .strip()
    )
