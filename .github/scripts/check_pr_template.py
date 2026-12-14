#!/usr/bin/env python3
"""Validate a GitHub pull request description against the repository Markdown template using AST tokens."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from markdown_it import MarkdownIt

CHOICE_HEADING_MARKERS = ("type of change",)


@dataclass
class TaskItem:
    checked: bool
    text: str


@dataclass
class Section:
    heading: str
    norm_heading: str
    prose_lines: list[str] = field(default_factory=list)
    fenced_blocks: list[str] = field(default_factory=list)
    task_items: list[TaskItem] = field(default_factory=list)


def strip_html_comments(text: str) -> str:
    out: list[str] = []
    pos = 0
    while True:
        start = text.find("<!--", pos)
        if start < 0:
            out.append(text[pos:])
            break
        out.append(text[pos:start])
        end = text.find("-->", start + 4)
        if end < 0:
            break
        pos = end + 3
    return "".join(out)


def normalize_text(text: str) -> str:
    cleaned = strip_html_comments(text)
    for ch in ("`", "*", "_", "~"):
        cleaned = cleaned.replace(ch, "")
    return " ".join(cleaned.split()).strip().lower()


def item_fingerprint(text: str) -> str:
    cleaned = normalize_text(text)
    out: list[str] = []
    depth = 0
    for ch in cleaned:
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth > 0:
                depth -= 1
        elif depth == 0 and ch not in "[]":
            out.append(ch)
    return "".join("".join(out).split())[:20]


def parse_task_prefix(raw: str) -> tuple[bool, str] | None:
    stripped = raw.lstrip()
    if stripped.startswith("[ ]"):
        return False, stripped[3:].strip()
    if stripped.startswith("[x]") or stripped.startswith("[X]"):
        return True, stripped[3:].strip()
    return None


def parse_sections(md_text: str) -> list[Section]:
    md = MarkdownIt("commonmark").enable("table")
    tokens = md.parse(md_text)
    sections: list[Section] = []
    current: Section | None = None
    in_list_item = 0
    expect_first_item_inline = False

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == "heading_open" and tok.tag == "h2":
            title = tokens[i + 1].content if i + 1 < len(tokens) else ""
            current = Section(heading=title.strip(), norm_heading=normalize_text(title))
            sections.append(current)
            i += 3
            continue

        if current is None:
            i += 1
            continue

        if tok.type == "list_item_open":
            in_list_item += 1
            expect_first_item_inline = True
        elif tok.type == "list_item_close":
            in_list_item = max(0, in_list_item - 1)
            expect_first_item_inline = False
        elif tok.type in ("fence", "code_block"):
            content = tok.content.strip()
            if content:
                current.fenced_blocks.append(content)
        elif tok.type == "inline":
            raw = strip_html_comments(tok.content).strip()
            if in_list_item > 0 and expect_first_item_inline:
                expect_first_item_inline = False
                parsed = parse_task_prefix(raw)
                if parsed is not None:
                    checked, label = parsed
                    current.task_items.append(TaskItem(checked=checked, text=label))
                    i += 1
                    continue
            for line in raw.splitlines():
                norm = normalize_text(line)
                if norm:
                    current.prose_lines.append(norm)
        i += 1
    return sections


def is_choice_section(section: Section) -> bool:
    return any(marker in section.norm_heading for marker in CHOICE_HEADING_MARKERS)


def validate_body(
    template_text: str,
    body_text: str,
    *,
    require_checklist_checked: bool = True,
) -> list[str]:
    if not body_text.strip():
        return ["Pull request description is empty."]

    errors: list[str] = []
    tpl_sections = parse_sections(template_text)
    body_sections = parse_sections(body_text)
    body_by_norm = {s.norm_heading: s for s in body_sections}

    for tpl_sec in tpl_sections:
        body_sec = body_by_norm.get(tpl_sec.norm_heading)
        if body_sec is None:
            errors.append(f"Missing required section: '## {tpl_sec.heading}'")
            continue

        if is_choice_section(tpl_sec):
            if sum(1 for item in body_sec.task_items if item.checked) < 1:
                errors.append(
                    f"Section '## {tpl_sec.heading}' must have at least one option checked ('- [x]')."
                )
            continue

        tpl_prose = set(tpl_sec.prose_lines)
        tpl_fences = set(tpl_sec.fenced_blocks)
        if tpl_prose or not tpl_sec.task_items:
            added_prose = [line for line in body_sec.prose_lines if line not in tpl_prose]
            added_fences = [blk for blk in body_sec.fenced_blocks if blk not in tpl_fences]
            if not added_prose and not added_fences:
                errors.append(
                    f"Section '## {tpl_sec.heading}' has no filled content beyond unmodified template boilerplate."
                )

        if tpl_sec.task_items:
            body_fps = {item_fingerprint(item.text) for item in body_sec.task_items}
            missing_items = [
                item.text[:60]
                for item in tpl_sec.task_items
                if item_fingerprint(item.text) not in body_fps
            ]
            if missing_items:
                errors.append(
                    f"Section '## {tpl_sec.heading}' is missing {len(missing_items)} required checklist item(s), "
                    f"starting with: {missing_items[0]!r}"
                )
            if require_checklist_checked:
                unchecked = [item.text[:60] for item in body_sec.task_items if not item.checked]
                if unchecked:
                    errors.append(
                        f"Section '## {tpl_sec.heading}' has {len(unchecked)} unchecked checklist item(s), "
                        f"starting with: {unchecked[0]!r}"
                    )

    return errors


def load_body(args: argparse.Namespace) -> str:
    if args.github_event:
        event = json.loads(Path(args.github_event).read_text(encoding="utf-8"))
        pr = event.get("pull_request") or {}
        return str(pr.get("body") or "")
    if args.body_file:
        return Path(args.body_file).read_text(encoding="utf-8")
    if args.body_env:
        return os.environ.get(args.body_env, "")
    return sys.stdin.read()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate PR Markdown description against repository template via CommonMark AST."
    )
    parser.add_argument("--template", required=True, type=Path, help="Path to pull request template.")
    parser.add_argument("--body-file", type=Path, help="Read PR description from a Markdown file.")
    parser.add_argument("--body-env", help="Read PR description from an environment variable.")
    parser.add_argument("--github-event", type=Path, help="Read pull_request.body from GitHub event JSON.")
    parser.add_argument("--allow-unchecked-checklist", action="store_true")
    args = parser.parse_args(argv)

    errors = validate_body(
        args.template.read_text(encoding="utf-8"),
        load_body(args),
        require_checklist_checked=not args.allow_unchecked_checklist,
    )
    if errors:
        print(f"FAIL: PR description does not satisfy {args.template}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"PASS: PR description satisfies {args.template}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
