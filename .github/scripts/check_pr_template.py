#!/usr/bin/env python3
"""Validate a PR description against the repository Markdown template via CommonMark AST."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from markdown_it import MarkdownIt


CLOSING_BOILERPLATE = "closing per maintainer decision"
AUTONOMOUS_MARKERS = ("autonomous bug fix", "自主缺陷修复")
TITLE_PUNCTUATION = ".:：。;； "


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


def parse_sections(md_text: str) -> list[dict]:
    tokens = MarkdownIt("commonmark").enable("table").parse(md_text)
    sections: list[dict] = []
    cur: dict | None = None
    in_item, first_inline, quote_depth = 0, False, 0
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == "heading_open" and tok.tag == "h2":
            title = tokens[i + 1].content.strip() if i + 1 < len(tokens) else ""
            cur = {
                "heading": title,
                "norm": norm(title),
                "prose": [],
                "code": [],
                "tasks": [],
                "quotes": [],
            }
            sections.append(cur)
            i += 3
            continue
        if cur is not None:
            if tok.type == "blockquote_open":
                quote_depth += 1
            elif tok.type == "blockquote_close":
                quote_depth = max(0, quote_depth - 1)
            elif tok.type == "list_item_open":
                in_item += 1
                first_inline = True
            elif tok.type == "list_item_close":
                in_item = max(0, in_item - 1)
                first_inline = False
            elif tok.type in ("fence", "code_block") and tok.content.strip():
                cur["code"].append(tok.content.strip())
            elif tok.type == "inline":
                raw = strip_html_comments(tok.content).strip()
                if quote_depth > 0:
                    if raw:
                        cur["quotes"].append(raw)
                elif in_item > 0 and first_inline:
                    first_inline = False
                    s = raw.lstrip()
                    if s.startswith(("[ ]", "[x]", "[X]")):
                        cur["tasks"].append((s[1] in "xX", s[3:].strip()))
                        i += 1
                        continue
                    cur["prose"].extend(n for line in raw.splitlines() if (n := norm(line)))
                else:
                    cur["prose"].extend(n for line in raw.splitlines() if (n := norm(line)))
        i += 1
    return sections


def validate_body(template_text: str, body_text: str) -> list[str]:
    if not body_text.strip():
        return ["PR description is empty."]
    tpl_secs = parse_sections(template_text)
    if not tpl_secs:
        return ["Repository PR template defines no H2 sections."]
    body_secs = parse_sections(body_text)
    body_map = {s["norm"]: s for s in body_secs}
    errors: list[str] = []

    first = tpl_secs[0]
    if not body_secs or body_secs[0]["norm"] != first["norm"]:
        errors.append(
            f"The first H2 section of the pull request must be '## {first['heading']}', "
            "placed above every other section."
        )

    for tpl in tpl_secs:
        sec = body_map.get(tpl["norm"])
        if sec is None:
            errors.append(f"Missing required section: '## {tpl['heading']}'")
            continue
        if "type of change" in tpl["norm"]:
            if not any(checked for checked, _ in sec["tasks"]):
                errors.append(f"Section '## {tpl['heading']}' must have at least one option checked ('- [x]').")
            continue
        if "requirement source" in tpl["norm"]:
            good_quotes = [
                q for q in sec["quotes"] if q.strip() and not q.lower().startswith(CLOSING_BOILERPLATE)
            ]
            if not good_quotes:
                joined = " ".join(sec["prose"])
                autonomous = any(marker in joined for marker in AUTONOMOUS_MARKERS)
                tpl_prose = set(tpl["prose"])
                evidence = [
                    line for line in sec["prose"]
                    if line not in tpl_prose and not any(marker in line for marker in AUTONOMOUS_MARKERS)
                ]
                if not (autonomous and (evidence or sec["code"])):
                    errors.append(
                        f"Section '## {tpl['heading']}' must quote the human author/maintainer verbatim "
                        "in a '>' blockquote (AI summaries, paraphrases and 'Closing per maintainer "
                        "decision' text are not valid quotes), or state 'Autonomous bug fix (no new "
                        "requirement)' together with the concrete failing command, test, or error log."
                    )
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
            unchecked = [t[:60] for checked, t in sec["tasks"] if not checked]
            if unchecked:
                errors.append(f"Section '## {tpl['heading']}' has {len(unchecked)} unchecked checklist item(s) (check every box and state the reason inline if not applicable), starting with: {unchecked[0]!r}")
    return errors


def title_residual(inline_content: str) -> str:
    """Text left on the title paragraph after the bold title, ignoring balanced parenthetical refs."""
    close = inline_content.find("**", 2)
    suffix = inline_content[close + 2:] if close >= 0 else inline_content
    depth = 0
    kept: list[str] = []
    for ch in suffix:
        if ch in "(（":
            depth += 1
        elif ch in ")）":
            depth = max(0, depth - 1)
        elif depth == 0:
            kept.append(ch)
    return "".join(kept).strip().strip(TITLE_PUNCTUATION)


def validate_decisions(text: str) -> list[str]:
    tokens = MarkdownIt("commonmark").parse(text)
    errors: list[str] = []
    count = 0
    i = 0
    while i < len(tokens):
        if tokens[i].type != "list_item_open":
            i += 1
            continue
        count += 1
        item_depth = 0
        block_depth = 0
        child_blocks: list[str] = []
        quote_parts: list[str] = []
        quote_depth = 0
        title_inline = ""
        j = i
        while j < len(tokens):
            tok = tokens[j]
            if tok.type == "list_item_open":
                item_depth += 1
            elif tok.type == "list_item_close":
                item_depth -= 1
                if item_depth == 0:
                    break
            elif item_depth == 1:
                if tok.nesting == 1:
                    if block_depth == 0:
                        child_blocks.append(tok.type)
                    block_depth += 1
                elif tok.nesting == -1:
                    block_depth = max(0, block_depth - 1)
                if tok.type == "blockquote_open":
                    quote_depth += 1
                elif tok.type == "blockquote_close":
                    quote_depth = max(0, quote_depth - 1)
                elif tok.type == "inline":
                    if quote_depth > 0:
                        if tok.content.strip():
                            quote_parts.append(tok.content.strip())
                    elif not title_inline:
                        title_inline = tok.content
            j += 1

        label = title_inline.strip()[:60] or f"entry #{count}"
        if not child_blocks or child_blocks[0] != "paragraph_open":
            errors.append(f"DECISIONS entry {count} ({label!r}) must open with its bold title paragraph.")
        elif residual := title_residual(title_inline):
            errors.append(
                f"DECISIONS entry {count} ({label!r}) has explanatory prose on the title line "
                f"before the verbatim quote: {residual[:60]!r}"
            )
        if len(child_blocks) < 2 or child_blocks[1] != "blockquote_open":
            errors.append(
                f"DECISIONS entry {count} ({label!r}) must place the verbatim human '>' blockquote "
                "immediately after the title line, before any explanation paragraph or sub-list."
            )
        quote_text = "\n".join(quote_parts).strip()
        if child_blocks[:2] == ["paragraph_open", "blockquote_open"]:
            if not quote_text:
                errors.append(f"DECISIONS entry {count} ({label!r}) blockquote must contain non-empty verbatim text.")
            elif quote_text.lower().startswith(CLOSING_BOILERPLATE):
                errors.append(
                    f"DECISIONS entry {count} ({label!r}) quote starts with automated closing "
                    "boilerplate; record the human author/maintainer's verbatim words instead."
                )
        i = j + 1
    if count == 0:
        errors.append("DECISIONS.md contains no list entries.")
    return errors


TEST_PATCH_RE = re.compile(
    r"(?:-fpatchable-function-entry\b"
    r"|sed\s+-i\b[^\n]*(?:\bexample/|selftests/bpf|\$KS/)"
    r"|\b(?:patch|git\s+apply)\b[^\n]*(?:\bexample/|selftests/bpf|\$KS/)"
    r"|progs/pyperf180\.c)"
)
BG_THREAD_RE = re.compile(
    r"\b(?:std::thread::spawn|thread::spawn|std::thread::Builder|thread::Builder|pthread_create)\s*[(<:]"
)
RUSTFMT_SKIP_RE = re.compile(r"#!?\[\s*(?:core::)?rustfmt::skip\s*\]")
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
CFG_TEST_RE = re.compile(r"#\[\s*cfg\s*\(.*\btest\b.*\)\s*\]")
DIFF_EXEMPT = {
    ".github/scripts/check_pr_template.py",
    ".github/pull_request_template.md",
    "DECISIONS.md",
}


def _is_test_file(path: str) -> bool:
    parts = path.split("/")
    return (
        "tests" in parts
        or "unit-test" in parts
        or path.endswith("_test.rs")
        or path.endswith("/tests.rs")
        or path.endswith("_test.cpp")
        or path.endswith("_test.c")
    )


def _rust_cfg_test_lines(path: Path) -> set[int]:
    """Return 1-based line numbers belonging to #[cfg(...test...)] items/blocks."""
    if not path.is_file():
        return set()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    test_lines: set[int] = set()
    pending_attr = False
    in_item = False
    brace_depth = 0
    seen_brace = False
    for lineno, raw in enumerate(lines, 1):
        code = raw.split("//", 1)[0]
        stripped = code.strip()
        if not in_item:
            if CFG_TEST_RE.search(code):
                pending_attr = True
                test_lines.add(lineno)
                continue
            if pending_attr:
                test_lines.add(lineno)
                if not stripped or stripped.startswith("#["):
                    continue
                opens = code.count("{")
                closes = code.count("}")
                if opens > 0:
                    brace_depth = opens - closes
                    seen_brace = True
                    pending_attr = False
                    if brace_depth > 0:
                        in_item = True
                elif ";" in code:
                    pending_attr = False
                else:
                    in_item = True
                    seen_brace = False
                    brace_depth = 0
        else:
            test_lines.add(lineno)
            opens = code.count("{")
            closes = code.count("}")
            if opens > 0:
                seen_brace = True
            brace_depth += opens - closes
            if seen_brace and brace_depth <= 0:
                in_item = False
                seen_brace = False
                brace_depth = 0
            elif not seen_brace and ";" in code:
                in_item = False
    return test_lines


def _git_diff_cmd(base_rev: str, extra: list[str]) -> tuple[str | None, str | None]:
    try:
        out = subprocess.check_output(
            ["git", "diff", *extra, f"{base_rev}...HEAD"],
            text=True,
            errors="replace",
            stderr=subprocess.PIPE,
        )
        return out, None
    except subprocess.CalledProcessError as exc:
        msg = (exc.stderr or str(exc)).strip()
        return None, f"Failed to run git diff against base {base_rev!r}: {msg}"


def validate_diff(base_rev: str) -> list[str]:
    """Enforce hard repository policy rules from DECISIONS.md on the git diff."""
    errors: list[str] = []
    status_out, err = _git_diff_cmd(base_rev, ["--name-status", "--no-renames"])
    if err:
        return [err]
    assert status_out is not None
    for raw in status_out.splitlines():
        if not raw.strip():
            continue
        parts = raw.split("\t")
        st = parts[0]
        for path in parts[1:]:
            if Path(path).name in ("rustfmt.toml", ".rustfmt.toml"):
                errors.append(
                    f"Forbidden rustfmt configuration change: {path} "
                    "(DECISIONS.md forbids modifying fmt rules)."
                )
        if st == "D" and parts[1].startswith("attach/rocm_attach_impl/"):
            errors.append(
                f"Forbidden deletion under attach/rocm_attach_impl/: {parts[1]} "
                "(DECISIONS.md: ROCm must not be removed)."
            )

    diff_out, err = _git_diff_cmd(base_rev, ["-U0", "--no-renames"])
    if err:
        return [err]
    assert diff_out is not None
    cur_file = ""
    new_lineno = 0
    cfg_test_cache: dict[str, set[int]] = {}
    for line in diff_out.splitlines():
        if line.startswith("diff --git "):
            cur_file = ""
            new_lineno = 0
            continue
        if line.startswith("+++ b/"):
            cur_file = line[6:]
            continue
        if line.startswith("+++ /dev/null"):
            cur_file = ""
            continue
        if m := HUNK_RE.match(line):
            new_lineno = int(m.group(1))
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        lineno = new_lineno
        new_lineno += 1
        if not cur_file or cur_file in DIFF_EXEMPT:
            continue
        added = line[1:]
        stripped = added.lstrip()
        code = added.split("//", 1)[0]
        is_comment = stripped.startswith(("//", "/*", "*"))
        if cur_file.endswith(".rs"):
            if not is_comment and RUSTFMT_SKIP_RE.search(code):
                errors.append(
                    f"Forbidden rustfmt::skip attribute added in {cur_file}:{lineno}: {stripped[:80]!r}"
                )
        in_prod_rt_or_attach = (
            cur_file.startswith("runtime/src/")
            or (cur_file.startswith("attach/") and "/src/" in cur_file)
        )
        is_src_lang = cur_file.endswith((".rs", ".c", ".cc", ".cpp", ".h", ".hpp"))
        if in_prod_rt_or_attach and is_src_lang and not _is_test_file(cur_file) and not is_comment:
            if cur_file.endswith(".rs"):
                if cur_file not in cfg_test_cache:
                    cfg_test_cache[cur_file] = _rust_cfg_test_lines(Path(cur_file))
                in_cfg_test = lineno in cfg_test_cache[cur_file]
            else:
                in_cfg_test = False
            if not in_cfg_test and BG_THREAD_RE.search(code):
                errors.append(
                    f"Forbidden background thread spawn added in production code {cur_file}:{lineno}: {stripped[:80]!r}"
                )
        if (cur_file.startswith(".github/") or cur_file.startswith("scripts/")) and not cur_file.endswith(".md"):
            if not stripped.startswith("#") and TEST_PATCH_RE.search(added):
                errors.append(
                    f"Forbidden kernel-selftest or example patch pattern added in {cur_file}:{lineno}: {stripped[:80]!r}"
                )
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate PR Markdown description against template via CommonMark AST.")
    ap.add_argument("--template", type=Path, help="repository pull request template (required for PR body validation)")
    ap.add_argument("--body-file", type=Path)
    ap.add_argument("--github-event", type=Path)
    ap.add_argument("--decisions", type=Path, help="DECISIONS.md to validate for verbatim human quotes first")
    ap.add_argument("--diff-base", help="Git base commit/ref to validate PR diff against hard DECISIONS.md rules")
    args = ap.parse_args(argv)

    errors: list[str] = []
    if args.decisions:
        errors.extend(validate_decisions(args.decisions.read_text(encoding="utf-8")))
    if args.diff_base:
        errors.extend(validate_diff(args.diff_base))

    body_mode = args.body_file is not None or args.github_event is not None or (not args.decisions and not args.diff_base)
    if body_mode:
        if args.template is None:
            ap.error("--template is required when validating a PR body")
        if args.github_event:
            body = str((json.loads(args.github_event.read_text(encoding="utf-8")).get("pull_request") or {}).get("body") or "")
        elif args.body_file:
            body = args.body_file.read_text(encoding="utf-8")
        else:
            body = sys.stdin.read()
        errors.extend(validate_body(args.template.read_text(encoding="utf-8"), body))

    if errors:
        print("FAIL: Markdown policy check did not pass:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        if body_mode:
            print(
                "Hint: edit the PR description to trigger a fresh check (re-running a failed job reuses the old event payload).",
                file=sys.stderr,
            )
        return 1
    target = args.template if body_mode else (args.decisions or args.diff_base)
    print(f"PASS: Markdown policy check satisfied for {target}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
