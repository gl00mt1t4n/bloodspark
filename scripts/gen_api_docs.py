#!/usr/bin/env python3
"""Generate and verify docs/api-reference.md from lib.blood.

Parses top-level section banners and `pub fn` signatures from lib.blood
(reusing `extract_pub_fn_signature` from `check_api_golden.py`), shortens
verbose `bloodspark.<submod>.Type` / `std.<mod>.Type` prefixes, and renders
clean Markdown tables to docs/api-reference.md.

Usage:
    python3 scripts/gen_api_docs.py          # Verify docs/api-reference.md matches lib.blood
    python3 scripts/gen_api_docs.py --update # Regenerate docs/api-reference.md
"""

from __future__ import annotations

import difflib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_api_golden  # noqa: E402

ROOT = SCRIPTS_DIR.parent
LIB_PATH = ROOT / "lib.blood"
DOC_PATH = ROOT / "docs" / "api-reference.md"

BANNER_RULE_RE = re.compile(r"^// -{10,}\s*$")
FN_HEADER_RE = re.compile(r"^pub fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\(.*)$")
NEEDS_BEFORE_BRACE_RE = re.compile(r"\bneeds\s*$")
QUALIFIED_TYPE_RE = re.compile(
    r"\b(?:bloodspark|std)(?:\.[A-Za-z_][A-Za-z0-9_]*)*\.([A-Za-z_][A-Za-z0-9_]*)"
)
EFFECT_CLAUSE_RE = re.compile(r"\s+\b(needs|fails)\s*\{([^{}]*)\}")
LIB_VERSION_RE = re.compile(
    r'pub\s+fn\s+version\s*\(\s*\)\s*->\s*str\s*\{[^}]*"([^"]+)"[^}]*\}',
    re.DOTALL,
)
BACKTICK_RE = re.compile(r"`([^`]*)`")
SLUG_NON_WORD_RE = re.compile(r"[^\w\s-]")


@dataclass(frozen=True)
class ApiFunction:
    name: str
    signature: str
    effects: str


@dataclass(frozen=True)
class ApiSection:
    title: str
    functions: list[ApiFunction]


def shorten_types(text: str) -> str:
    """Shorten `bloodspark.<submod>.Type` and `std.<mod>.Type` to `Type`."""
    return QUALIFIED_TYPE_RE.sub(r"\1", text)


def _normalize_clause_items(raw: str) -> str:
    items = [shorten_types(" ".join(part.split())) for part in raw.split(",")]
    return ", ".join(item for item in items if item)


def _escape_md_cell(text: str) -> str:
    return text.replace("|", r"\|")


def _slugify(title: str) -> str:
    cleaned = title.replace("`", "")
    cleaned = SLUG_NON_WORD_RE.sub("", cleaned.lower())
    return re.sub(r"\s+", "-", cleaned.strip())


def _extract_full_signature(text: str, start: int) -> tuple[str, int] | None:
    """Extract a `pub fn` signature including any `needs { ... }` and `fails { ... }`."""
    parsed = check_api_golden.extract_pub_fn_signature(text, start)
    if parsed is None:
        return None
    sig, next_pos = parsed
    if not NEEDS_BEFORE_BRACE_RE.search(sig):
        return sig, next_pos

    # check_api_golden.extract_pub_fn_signature stops at the `{` of `needs { ... }`.
    # Continue consuming the `needs` block and any subsequent `fails { ... }` block.
    n = len(text)
    i = next_pos
    parts: list[str] = [sig, " {"]
    brace_depth = 1

    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i)
            if nl == -1:
                break
            parts.append(" ")
            i = nl + 1
            continue

        if brace_depth > 0:
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
            parts.append(ch)
            i += 1
            continue

        if ch == "{":
            so_far = "".join(parts)
            if check_api_golden.FAILS_BEFORE_BRACE_RE.search(so_far) or NEEDS_BEFORE_BRACE_RE.search(so_far):
                brace_depth = 1
                parts.append(ch)
                i += 1
                continue
            full_sig = " ".join("".join(parts).split())
            return full_sig, i + 1

        parts.append(ch)
        i += 1

    return None


def parse_signature(raw_sig: str) -> ApiFunction:
    """Split a normalized `pub fn` signature into name, readable signature, and effects."""
    m = FN_HEADER_RE.match(raw_sig)
    if not m:
        raise ValueError(f"Could not parse pub fn signature: {raw_sig!r}")
    name = m.group(1)
    rest = m.group(2)

    effects_parts: list[str] = []
    match_end = len(rest)
    clause_spans: list[tuple[int, int]] = []
    for em in EFFECT_CLAUSE_RE.finditer(rest):
        kind = em.group(1)
        items = _normalize_clause_items(em.group(2))
        effects_parts.append(f"`{kind} {{ {items} }}`")
        clause_spans.append((em.start(), em.end()))

    if clause_spans:
        head = rest[: clause_spans[0][0]].strip()
        tail = rest[clause_spans[-1][1] :].strip()
        sig_body = f"{head} {tail}".strip() if tail else head
        match_end = len(sig_body)
    else:
        sig_body = rest.strip()

    sig_body = sig_body[:match_end]
    sig_body = shorten_types(sig_body)
    # Remove trailing commas before closing parens (from multi-line parameter lists).
    sig_body = re.sub(r",\s*\)", ")", sig_body)
    sig_body = re.sub(r"\(\s+", "(", sig_body)
    sig_body = " ".join(sig_body.split())

    effects = "<br>".join(effects_parts) if effects_parts else "—"
    return ApiFunction(name=name, signature=sig_body, effects=effects)


def parse_sections(lib_text: str) -> list[ApiSection]:
    """Parse `lib.blood` into ordered sections from 3-line banner comments."""
    lines = lib_text.splitlines(keepends=True)
    line_offsets: list[int] = []
    offset = 0
    for line in lines:
        line_offsets.append(offset)
        offset += len(line)

    # Locate 3-line section banners:
    #   // ---...---
    #   // <Title>
    #   // ---...---
    banners: list[tuple[int, int, str]] = []
    i = 0
    while i + 2 < len(lines):
        if (
            BANNER_RULE_RE.match(lines[i].rstrip("\r\n"))
            and lines[i + 1].startswith("// ")
            and BANNER_RULE_RE.match(lines[i + 2].rstrip("\r\n"))
        ):
            title = lines[i + 1][3:].strip()
            end_offset = line_offsets[i + 2] + len(lines[i + 2])
            banners.append((line_offsets[i], end_offset, title))
            i += 3
            continue
        i += 1

    # Collect top-level `pub fn` declarations with their byte offset.
    functions_with_pos: list[tuple[int, ApiFunction]] = []
    pos = 0
    while True:
        if pos == 0:
            if lib_text.startswith("pub fn "):
                idx = 0
            else:
                idx = lib_text.find("\npub fn ", pos)
                if idx != -1:
                    idx += 1
        else:
            idx = lib_text.find("\npub fn ", pos)
            if idx != -1:
                idx += 1
        if idx == -1:
            break
        parsed = _extract_full_signature(lib_text, idx)
        if parsed is None:
            pos = idx + 7
            continue
        raw_sig, next_pos = parsed
        functions_with_pos.append((idx, parse_signature(raw_sig)))
        pos = next_pos

    if not banners:
        return [ApiSection(title="Library", functions=[fn for _, fn in functions_with_pos])]

    sections: list[ApiSection] = []
    preamble_fns = [fn for fn_pos, fn in functions_with_pos if fn_pos < banners[0][0]]
    if preamble_fns:
        sections.append(ApiSection(title="Library", functions=preamble_fns))

    for idx_b, (_start_off, end_off, title) in enumerate(banners):
        next_start = banners[idx_b + 1][0] if idx_b + 1 < len(banners) else len(lib_text)
        sec_fns = [fn for fn_pos, fn in functions_with_pos if end_off <= fn_pos < next_start]
        if sec_fns:
            sections.append(ApiSection(title=title, functions=sec_fns))

    return sections


def _extract_version(lib_text: str) -> str | None:
    m = LIB_VERSION_RE.search(lib_text)
    return m.group(1) if m else None


def render_markdown(sections: list[ApiSection], version: str | None = None) -> str:
    """Render parsed sections into docs/api-reference.md Markdown."""
    total_fns = sum(len(sec.functions) for sec in sections)
    ver_note = f" for `v{version}`" if version else ""
    release_marker = " <!-- x-release-please-version -->" if version else ""

    lines: list[str] = [
        "# API Reference (`bloodspark.*`)\n",
        "\n",
        "> [!NOTE]\n",
        "> Auto-generated from [`lib.blood`](../lib.blood) by `python3 scripts/gen_api_docs.py --update`. Do not edit by hand.\n",
        "\n",
        f"Flat root public API reference{ver_note} ({total_fns} functions across {len(sections)} sections). For PyTorch parity status and missing kwargs, see [`COVERAGE.md`](./COVERAGE.md).{release_marker}\n",
        "\n",
        "## Table of Contents\n",
        "\n",
    ]

    for sec in sections:
        slug = _slugify(sec.title)
        display_title = BACKTICK_RE.sub(r"`\1`", sec.title)
        lines.append(f"- [{display_title}](#{slug}) ({len(sec.functions)})\n")

    for sec in sections:
        lines.append("\n---\n\n")
        lines.append(f"## {sec.title}\n\n")
        lines.append("| Function | Signature | Effects |\n")
        lines.append("| :--- | :--- | :--- |\n")
        for fn in sec.functions:
            name_cell = f"`{_escape_md_cell(fn.name)}`"
            sig_cell = f"`{_escape_md_cell(fn.signature)}`"
            eff_cell = _escape_md_cell(fn.effects)
            lines.append(f"| {name_cell} | {sig_cell} | {eff_cell} |\n")

    return "".join(lines)


def main(argv: list[str]) -> int:
    update = "--update" in argv
    if len(argv) > 1 or (argv and argv[0] != "--update"):
        print("Usage: python3 scripts/gen_api_docs.py [--update]", file=sys.stderr)
        return 2

    lib_text = LIB_PATH.read_text(encoding="utf-8")
    sections = parse_sections(lib_text)
    version = _extract_version(lib_text)
    expected = render_markdown(sections, version=version)
    total_fns = sum(len(sec.functions) for sec in sections)

    if update:
        DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
        DOC_PATH.write_text(expected, encoding="utf-8")
        print(f"ok: wrote {DOC_PATH.relative_to(ROOT)} ({total_fns} pub fns, {len(sections)} sections)")
        return 0

    if not DOC_PATH.is_file():
        print(f"ERROR: missing API reference: {DOC_PATH.relative_to(ROOT)}", file=sys.stderr)
        print("Run: python3 scripts/gen_api_docs.py --update", file=sys.stderr)
        return 1

    actual = DOC_PATH.read_text(encoding="utf-8")
    if actual == expected:
        print(f"PASS: docs/api-reference.md matches lib.blood ({total_fns} pub fns, {len(sections)} sections)")
        return 0

    diff = difflib.unified_diff(
        actual.splitlines(keepends=True),
        expected.splitlines(keepends=True),
        fromfile="docs/api-reference.md (recorded)",
        tofile="docs/api-reference.md (generated from lib.blood)",
    )
    sys.stderr.writelines(diff)
    print("\nERROR: docs/api-reference.md is out of date with lib.blood.", file=sys.stderr)
    print("Run: python3 scripts/gen_api_docs.py --update", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
