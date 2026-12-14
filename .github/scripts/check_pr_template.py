#!/usr/bin/env python3
"""Validate a PR description against the repository Markdown template via CommonMark AST."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from markdown_it import MarkdownIt


def strip_html_comments(text: str) -> str:
    out: list[str] = []
    pos = 0
    while (start := text.find("<!--", pos)) >= 0:
        out.append(text[pos:start])
        end = text.find("-->", start + 4)
        if end < 0:
            return "".join(out)
        pos = end + 3
    return "".join(out) + text[pos:]


def norm(text: str) -> str:
    s = strip_html_comments(text)
    for ch in "`*_~":
        s = s.replace(ch, "")
    return " ".join(s.split()).lower()


def fingerprint(text: str) -> str:
    out: list[str] = []
    depth = 0
    for ch in norm(text):
        if ch in "(（":
            depth += 1
        elif ch in ")）":
            depth = max(0, depth - 1)
        elif depth == 0 and ch not in "[]":
            out.append(ch)
    return "".join("".join(out).split())[:20]


def is_conditional_item(text: str) -> bool:
    n = norm(text)
    return n.startswith("if ") or "where applicable" in n


def parse_sections(md_text: str) -> list[dict]:
    tokens = MarkdownIt("commonmark").enable("table").parse(md_text)
    sections: list[dict] = []
    cur: dict | None = None
    in_item, first_inline = 0, False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == "heading_open" and tok.tag == "h2":
            title = tokens[i + 1].content.strip() if i + 1 < len(tokens) else ""
            cur = {"heading": title, "norm": norm(title), "prose": [], "code": [], "tasks": []}
            sections.append(cur)
            i += 3
            continue
        if cur is not None:
            if tok.type == "list_item_open":
                in_item += 1
                first_inline = True
            elif tok.type == "list_item_close":
                in_item = max(0, in_item - 1)
                first_inline = False
            elif tok.type in ("fence", "code_block") and tok.content.strip():
                cur["code"].append(tok.content.strip())
            elif tok.type == "inline":
                raw = strip_html_comments(tok.content).strip()
                if in_item > 0 and first_inline:
                    first_inline = False
                    s = raw.lstrip()
                    if s.startswith(("[ ]", "[x]", "[X]")):
                        cur["tasks"].append((s[1] in "xX", s[3:].strip()))
                        i += 1
                        continue
                cur["prose"].extend(n for line in raw.splitlines() if (n := norm(line)))
        i += 1
    return sections


def validate_body(template_text: str, body_text: str) -> list[str]:
    if not body_text.strip():
        return ["PR description is empty."]
    tpl_secs = parse_sections(template_text)
    if not tpl_secs:
        return ["Repository PR template defines no H2 sections."]
    body_map = {s["norm"]: s for s in parse_sections(body_text)}
    errors: list[str] = []

    for tpl in tpl_secs:
        sec = body_map.get(tpl["norm"])
        if sec is None:
            errors.append(f"Missing required section: '## {tpl['heading']}'")
            continue
        if "type of change" in tpl["norm"]:
            if not any(checked for checked, _ in sec["tasks"]):
                errors.append(f"Section '## {tpl['heading']}' must have at least one option checked ('- [x]').")
            continue
        if "checklist" not in tpl["norm"] and (tpl["prose"] or not tpl["tasks"]):
            if not any(x not in set(tpl["prose"]) for x in sec["prose"]) and not any(
                x not in set(tpl["code"]) for x in sec["code"]
            ):
                errors.append(f"Section '## {tpl['heading']}' has no filled content beyond unmodified template boilerplate.")
        if tpl["tasks"]:
            body_fps = [fingerprint(t) for _, t in sec["tasks"]]
            missing = [
                t[:60] for _, t in tpl["tasks"]
                if not any(b == (f := fingerprint(t)) or b.startswith(f) for b in body_fps)
            ]
            if missing:
                errors.append(f"Section '## {tpl['heading']}' is missing {len(missing)} required checklist item(s), starting with: {missing[0]!r}")
            unchecked = [t[:60] for checked, t in sec["tasks"] if not checked and not is_conditional_item(t)]
            if unchecked:
                errors.append(f"Section '## {tpl['heading']}' has {len(unchecked)} unchecked mandatory checklist item(s), starting with: {unchecked[0]!r}")
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate PR Markdown description against template via CommonMark AST.")
    ap.add_argument("--template", required=True, type=Path)
    ap.add_argument("--body-file", type=Path)
    ap.add_argument("--github-event", type=Path)
    args = ap.parse_args(argv)
    if args.github_event:
        body = str((json.loads(args.github_event.read_text(encoding="utf-8")).get("pull_request") or {}).get("body") or "")
    elif args.body_file:
        body = args.body_file.read_text(encoding="utf-8")
    else:
        body = sys.stdin.read()
    errors = validate_body(args.template.read_text(encoding="utf-8"), body)
    if errors:
        print(f"FAIL: PR description does not satisfy {args.template}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        print("Hint: edit the PR description to trigger a fresh check (re-running a failed job reuses the old event payload).", file=sys.stderr)
        return 1
    print(f"PASS: PR description satisfies {args.template}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
