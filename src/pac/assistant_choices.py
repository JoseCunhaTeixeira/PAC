"""PAC's file of what the assistant's sets try (FILE): PACo's choices.yaml under PAC's header, each
value commented out but those given in PACo's place. PACo reads it at each set (pac.agent names it
to PACo); the AI agent's settings popup reads and saves it (/agent/choices)."""

import yaml
from paco.assistant.choices import CHOICES_FILE as PACOS_FILE
from paco.assistant.choices import Choices, read_choices
from sigpipe.objects.model import write_atomic

from pac.io.paths import SETTINGS_DIR
from pac.models.agent import AssistantChoices

FILE = SETTINGS_DIR / "assistant_choices.yaml"
HEADER = """\
# What PAC's assistant tries, a row each value of a list, and what every set takes: each line
# below PACo's own (its choices.yaml), commented out. Remove a line's # to change its value, from
# the next set on; a line left commented follows PACo's. PAC keeps this file in these lines: it
# writes it anew, your values kept, when the AI agent's settings are saved or a line here is not
# its own (a comment you add goes).

"""


def write_where_needed() -> None:
    """FILE written where missing, PACo's values all commented out; written anew where its lines
    are not today's (an earlier PAC's: a key's line missing, its header of the time), its own
    values kept. One PACo cannot read is left as it is, for the popup to say why. When PAC starts,
    as a conversation does and as the popup reads it."""
    if not FILE.exists():
        _write({})
        return
    try:
        read_choices(FILE)
    except ValueError:
        return
    text = FILE.read_text(encoding="utf-8")
    own = yaml.safe_load(text) or {}
    if _text(own) != text:
        _write(own)


def current() -> AssistantChoices:
    """What the sets try (FILE's values over PACo's) and PACo's own. ValueError, naming the file and
    the key, for a FILE PACo cannot read."""
    write_where_needed()
    return AssistantChoices(values=read_choices(FILE), defaults=read_choices(None))


def save(values: Choices) -> AssistantChoices:
    """`values` written to FILE, those written otherwise than PACo's uncommented alone: what the
    sets try from the next set on, as read back."""
    pacos = read_choices(None).model_dump(mode="json")
    given = values.model_dump(mode="json")
    _write({key: value for key, value in given.items() if _written(value) != _written(pacos[key])})
    return current()


def reset() -> AssistantChoices:
    """FILE written anew, every value PACo's (commented out), whatever it held: one PACo cannot
    read too. What the sets try then, as read back."""
    _write({})
    return current()


def _write(own: dict[str, object]) -> None:
    """FILE written as _text gives it."""
    FILE.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(FILE, _text(own))


def _text(own: dict[str, object]) -> str:
    """PACo's file past its first paragraph under HEADER, each value's line commented out but those
    of `own`'s keys, which give `own`'s value."""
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
    return HEADER + "\n".join(written) + "\n"


def _written(value: object) -> str:
    """`value` as YAML writes it on one line, flow style: read back the same, a number a number."""
    return (
        yaml.safe_dump(value, default_flow_style=True, width=float("inf"))
        .removesuffix("...\n")
        .strip()
    )
