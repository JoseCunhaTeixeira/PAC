"""Numbers in the code are grouped by thousands (1_000), the user's rule: a decimal number whose
integer part has four digits or more groups them with `_`. Years given to dates, fractional
parts and exponents stay as written."""

import ast
import io
import re
import tokenize
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = (ROOT / "src", ROOT / "tests", ROOT / "scripts")
_DECIMAL = re.compile(r"^([0-9][0-9_]*)?(\.[0-9_]*)?([eE][-+]?[0-9_]+)?[jJ]?$")


def grouped(number: str) -> str:
    """`number` as the rule writes it: its integer part grouped by thousands, the rest as
    written; hexadecimal, octal and binary numbers as written."""
    match = _DECIMAL.match(number)
    if number[:2].lower() in ("0x", "0o", "0b") or match is None or not match.group(1):
        return number
    digits = match.group(1).replace("_", "")
    if len(digits) < 4:
        return number
    head = digits[: len(digits) % 3 or 3]
    groups = [digits[i : i + 3] for i in range(len(head), len(digits), 3)]
    return "_".join([head, *groups]) + number[match.end(1) :]


def years(tree: ast.AST) -> set[tuple[int, int]]:
    """Where a module writes the years it gives to dates (a `date` or `datetime` call's first
    argument, or any `year=`): (line, column in UTF-8 bytes)."""
    found: set[tuple[int, int]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else None
        name = node.func.id if isinstance(node.func, ast.Name) else name
        values = [k.value for k in node.keywords if k.arg == "year"]
        if name in ("date", "datetime") and node.args:
            values.append(node.args[0])
        found |= {(v.lineno, v.col_offset) for v in values if isinstance(v, ast.Constant)}
    return found


def ungrouped_numbers(source: str) -> list[tuple[tokenize.TokenInfo, str]]:
    """Each number token of `source` the rule writes otherwise, with the rule's writing."""
    exempt = years(ast.parse(source))
    lines = source.splitlines(keepends=True)
    found: list[tuple[tokenize.TokenInfo, str]] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.NUMBER or grouped(token.string) == token.string:
            continue
        row, column = token.start
        if (row, len(lines[row - 1][:column].encode("utf-8"))) not in exempt:
            found.append((token, grouped(token.string)))
    return found


def ungrouped(folders: Sequence[Path]) -> list[str]:
    """Each number in the Python files under `folders` the rule writes otherwise:
    "<file>:<line> <number>"."""
    return [
        f"{path}:{token.start[0]} {token.string}"
        for folder in folders
        for path in sorted(folder.rglob("*.py"))
        for token, _ in ungrouped_numbers(path.read_text(encoding="utf-8"))
    ]


def test_the_rule_groups_integer_parts_only() -> None:
    assert [grouped(n) for n in ("1000", "20000", "7200.0", "1e10000", "0.00001", "999")] == [
        "1_000",
        "20_000",
        "7_200.0",
        "1e10000",
        "0.00001",
        "999",
    ]
    assert [grouped(n) for n in ("10_00", "12345.678_9", "0xFFFF", "1000j", ".5e3")] == [
        "1_000",
        "12_345.678_9",
        "0xFFFF",
        "1_000j",
        ".5e3",
    ]


def test_years_given_to_dates_stay_as_written() -> None:
    source = "a = date(2026, 12, 4)\nb = datetime.datetime(year=2026, month=1, day=1)\nc = 2026\n"
    assert [token.string for token, _ in ungrouped_numbers(source)] == ["2026"]
    assert ungrouped_numbers(source)[0][0].start == (3, 4)


def test_numbers_are_grouped_by_thousands() -> None:
    assert ungrouped(FOLDERS) == []
