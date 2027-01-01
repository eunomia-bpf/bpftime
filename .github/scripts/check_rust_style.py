#!/usr/bin/env python3
"""Check Rust source files for obfuscated line-golf constructs via tree-sitter-rust AST."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tree_sitter_rust as tsrust
from tree_sitter import Language, Node, Parser

RUST = Language(tsrust.language())
DEFAULT_DIRS = (
    "runtime",
    "syscall-server",
    "agent",
    "attach",
    "vm/vm-core",
    "tools",
    "bpftime-verifier",
)
SKIP_PARTS = ("rocm_attach_impl", "ebpf-verifier", "target", "third_party")
DISCARDED_METHODS = frozenset(
    ("map", "map_or", "map_or_else", "and_then", "inspect", "or_else")
)
FORBIDDEN_UNBOUNDED_LOCK_TOKENS = frozenset({
    "pthread_mutex_lock", "pthread_mutex_timedlock", "pthread_rwlock_rdlock",
    "pthread_rwlock_wrlock", "pthread_rwlock_tryrdlock", "pthread_rwlock_trywrlock",
    "pthread_spin_lock", "pthread_spin_trylock", "pthread_cond_wait",
    "pthread_cond_timedwait", "Condvar", "Barrier", "Once", "OnceLock", "LazyLock",
})
OS_LOCK_BOUNDARY_TOKENS = frozenset({
    "pthread_mutex_trylock", "pthread_mutex_init", "pthread_mutex_destroy",
    "pthread_mutex_unlock", "pthread_mutexattr_init", "pthread_mutexattr_setpshared",
    "pthread_mutexattr_setrobust", "pthread_mutex_consistent", "SYS_FUTEX",
    "FUTEX_WAIT_PRIVATE", "FUTEX_WAKE_PRIVATE", "__ulock_wait", "__ulock_wake",
})
STD_SYNC_LOCK_TYPES = frozenset(("Mutex", "RwLock"))
SPIN_LOOP_ALLOWED = frozenset(("runtime/src/shm/lock.rs", "runtime/src/shm/ring.rs", "tools/cli/bootstrap/lib.rs"))


def node_text(node: Node, src: bytes) -> str:
    return src[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def unwrap_parens(node: Node | None) -> Node | None:
    while node is not None and node.type == "parenthesized_expression":
        named = [child for child in node.children if child.is_named]
        node = named[0] if named else None
    return node


def method_call_name(node: Node | None, src: bytes) -> str | None:
    expr = unwrap_parens(node)
    if expr is None or expr.type != "call_expression":
        return None
    callee = expr.child_by_field_name("function")
    if callee is None or callee.type != "field_expression":
        return None
    field = callee.child_by_field_name("field")
    return node_text(field, src) if field is not None else None


def check_discarded_expr(
    expr: Node | None, stmt: Node, rel: str, src: bytes, findings: list[tuple[str, int, str, str]]
) -> None:
    method = method_call_name(expr, src)
    if method in ("then", "then_some"):
        snippet = " ".join(node_text(stmt, src).split())[:100]
        findings.append(
            (
                rel,
                stmt.start_point[0] + 1,
                "bool-then-statement",
                f"use `if cond {{ ... }}` instead of statement-level `.{method}(...)`: {snippet}",
            )
        )
    elif method in DISCARDED_METHODS:
        snippet = " ".join(node_text(stmt, src).split())[:100]
        findings.append(
            (
                rel,
                stmt.start_point[0] + 1,
                "discarded-combinator-statement",
                f"use `if let` / `for` instead of discarding `.{method}(...)`: {snippet}",
            )
        )

def is_test_file(rel: str) -> bool:
    return (
        "tests" in Path(rel).parts
        or rel.endswith(("_test.rs", "/tests.rs", "build.rs"))
        or rel.startswith("tools/build/")
        or rel == "attach/nv_attach_impl/src/native.rs"
    )


def item_has_test_attr(node: Node, src: bytes) -> bool:
    prev = node.prev_named_sibling
    while prev is not None and prev.type in ("attribute_item", "line_comment", "block_comment"):
        if prev.type == "attribute_item":
            text = "".join(node_text(prev, src).split())
            if text in ("#[test]", "#[cfg(test)]") or text.startswith("#[cfg(all(test,") or ",test)]" in text or ",test," in text:
                return True
        prev = prev.prev_named_sibling
    return False


def is_stdio_receiver(recv: Node | None, src: bytes) -> bool:
    recv = unwrap_parens(recv)
    fn = recv.child_by_field_name("function") if recv is not None and recv.type == "call_expression" else None
    return fn is not None and node_text(fn, src).endswith(("stdout", "stderr", "stdin"))


def check_source(rel: str, src: bytes, parser: Parser) -> list[tuple[str, int, str, str]]:
    tree = parser.parse(src)
    findings: list[tuple[str, int, str, str]] = []
    file_is_test = is_test_file(rel)
    file_uses_rwlock = b"RwLock" in src

    def add(node: Node, rule: str, msg: str) -> None:
        findings.append((rel, node.start_point[0] + 1, rule, msg))

    def walk(node: Node, in_test: bool) -> None:
        kind = node.type
        if not in_test and item_has_test_attr(node, src):
            in_test = True
        if kind == "expression_statement":
            expr = next((child for child in node.children if child.is_named), None)
            if expr is not None and expr.type != "assignment_expression":
                check_discarded_expr(expr, node, rel, src, findings)
        elif kind == "assignment_expression":
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            if left is not None and node_text(left, src) == "_":
                check_discarded_expr(right, node, rel, src, findings)
        elif kind == "let_declaration":
            pat = node.child_by_field_name("pattern")
            val = node.child_by_field_name("value")
            if pat is not None and node_text(pat, src) == "_":
                check_discarded_expr(val, node, rel, src, findings)
        elif kind == "field_expression":
            val = unwrap_parens(node.child_by_field_name("value"))
            field = node.child_by_field_name("field")
            if (
                val is not None
                and val.type == "tuple_expression"
                and field is not None
                and field.type == "integer_literal"
            ):
                snippet = " ".join(node_text(node, src).split())[:100]
                findings.append(
                    (
                        rel,
                        node.start_point[0] + 1,
                        "tuple-index-side-effect",
                        f"use separate statements instead of inline tuple indexing: {snippet}",
                    )
                )
        elif kind == "index_expression":
            named = [child for child in node.children if child.is_named]
            if len(named) == 2:
                arr, idx = unwrap_parens(named[0]), unwrap_parens(named[1])
                if arr is not None and arr.type == "array_expression" and idx is not None:
                    elems = [child for child in arr.children if child.is_named]
                    if len(elems) == 2:
                        fn = idx.child_by_field_name("function") if idx.type == "call_expression" else None
                        ty = idx.child_by_field_name("type") if idx.type == "type_cast_expression" else None
                        is_bool_idx = (
                            fn is not None and node_text(fn, src) in ("usize::from", "core::convert::From::from")
                        ) or (ty is not None and node_text(ty, src) == "usize")
                        if is_bool_idx:
                            snippet = " ".join(node_text(node, src).split())[:100]
                            findings.append(
                                (
                                    rel,
                                    node.start_point[0] + 1,
                                    "array-index-bool-branch",
                                    f"use `if cond {{ ... }} else {{ ... }}` instead of 2-element array indexing: {snippet}",
                                )
                            )
        elif kind in ("attribute_item", "inner_attribute_item"):
            attr = next((child for child in node.children if child.type == "attribute"), None)
            if attr is not None and "".join(node_text(attr, src).split()) == "rustfmt::skip":
                findings.append(
                    (
                        rel,
                        node.start_point[0] + 1,
                        "rustfmt-skip",
                        "#[rustfmt::skip] is forbidden by repository formatting policy",
                    )
                )

        if not in_test:
            if kind in ("identifier", "type_identifier"):
                ident = node_text(node, src)
                if ident in FORBIDDEN_UNBOUNDED_LOCK_TOKENS:
                    add(node, "forbidden-unbounded-lock", f"unbounded lock primitive `{ident}` is forbidden in production code")
                elif ident in OS_LOCK_BOUNDARY_TOKENS and rel != "runtime/src/sys/lock.rs":
                    add(node, "unapproved-lock-primitive", f"OS lock primitive `{ident}` is only permitted inside runtime/src/sys/lock.rs")
                elif (
                    ident in STD_SYNC_LOCK_TYPES
                    and rel != "runtime/src/sys/lock.rs"
                    and not rel.startswith("runtime/src/sys/abi")
                ):
                    add(node, "unapproved-lock-primitive", f"`std::sync::{ident}` is forbidden in production code")
                elif ident == "spin_loop" and rel not in SPIN_LOOP_ALLOWED:
                    add(node, "unapproved-spin-loop", "`spin_loop` is only permitted inside approved bounded retry loops")
            elif kind == "call_expression":
                callee = node.child_by_field_name("function")
                args = node.child_by_field_name("arguments")
                if callee is not None and callee.type == "field_expression" and args is not None and not any(c.is_named for c in args.children):
                    field, recv = callee.child_by_field_name("field"), callee.child_by_field_name("value")
                    method = node_text(field, src) if field is not None else ""
                    if (method == "lock" and not is_stdio_receiver(recv, src)) or (method in ("read", "write") and file_uses_rwlock):
                        snippet = " ".join(node_text(node, src).split())[:100]
                        add(node, "forbidden-unbounded-lock", f"use bounded `try_{method}()` instead of unbounded `.{method}()`: {snippet}")
            elif kind == "function_item" and rel == "runtime/src/sys/lock.rs":
                name = node.child_by_field_name("name")
                if name is not None and node_text(name, src) == "lock":
                    add(node, "forbidden-unbounded-lock", "unbounded `sys::lock::lock` is forbidden in runtime/src/sys/lock.rs")
            elif kind == "loop_expression" and rel in ("runtime/src/sys/lock.rs", "runtime/src/shm/lock.rs"):
                add(node, "forbidden-unbounded-lock", "unbounded `loop { ... }` is forbidden in lock implementation; use a bounded loop")

        child_in_test = in_test
        for child in node.children:
            if not child_in_test and child.type == "mod_item" and item_has_test_attr(child, src) and child.has_error:
                # tree-sitter-rust splits `#[cfg(test)] mod tests` when encountering Rust 2024 `safe fn`.
                child_in_test = True
            walk(child, child_in_test)

    walk(tree.root_node, file_is_test)
    return findings


def iter_rust_files(root: Path, targets: list[str]) -> list[Path]:
    paths: list[Path] = []
    for entry in targets:
        target = (root / entry).resolve()
        if target.is_file() and target.suffix == ".rs":
            paths.append(target)
        elif target.is_dir():
            for path in sorted(target.rglob("*.rs")):
                rel_parts = path.relative_to(root.resolve()).parts
                if any(part in SKIP_PARTS for part in rel_parts):
                    continue
                if rel_parts[:2] == ("tools", "verification"):
                    continue
                paths.append(path)
    return paths


def run_self_test(parser: Parser) -> int:
    bad_cases = [
        ("bool-then-statement", b"fn f(c: bool) { c.then(|| work()); }\n"),
        ("bool-then-statement", b"fn f(c: bool) { _ = c.then(|| work()); }\n"),
        ("bool-then-statement", b"fn f(c: bool) { let _ = c.then(|| work()); }\n"),
        ("discarded-combinator-statement", b"fn f(x: Option<i32>) { let _ = x.map(|v| use_v(v)); }\n"),
        ("discarded-combinator-statement", b"fn f() { let _ = [1, 2].map(|v| use_v(v)); }\n"),
        ("discarded-combinator-statement", b"fn f(x: Option<i32>) { x.inspect(|v| use_v(*v)); }\n"),
        ("tuple-index-side-effect", b"fn f() -> i32 { (work(), 0).1 }\n"),
        ("array-index-bool-branch", b"fn f(c: bool) -> i32 { [1, 2][usize::from(c)] }\n"),
        ("array-index-bool-branch", b"fn f(c: bool) -> i32 { [1, 2][c as usize] }\n"),
        ("rustfmt-skip", b"#[rustfmt::skip]\nstatic X: [u8; 1] = [0];\n"),
        ("forbidden-unbounded-lock", b"fn f(m: &std::sync::Mutex<i32>) { let _ = m.lock(); }\n"),
        ("forbidden-unbounded-lock", b"fn f(r: &std::sync::RwLock<i32>) { let _ = r.read(); }\n"),
        ("forbidden-unbounded-lock", b"fn f(r: &std::sync::RwLock<i32>) { let _ = r.write(); }\n"),
        ("forbidden-unbounded-lock", b"extern \"C\" { fn pthread_mutex_lock(m: *mut u8) -> i32; }\n"),
        ("forbidden-unbounded-lock", b"static X: std::sync::Once = std::sync::Once::new();\n"),
        ("forbidden-unbounded-lock", b"static X: std::sync::OnceLock<i32> = std::sync::OnceLock::new();\n"),
        ("unapproved-lock-primitive", b"static X: std::sync::Mutex<i32> = std::sync::Mutex::new(0);\n"),
        ("unapproved-lock-primitive", b"static X: std::sync::RwLock<i32> = std::sync::RwLock::new(0);\n"),
        ("unapproved-lock-primitive", b"fn f() { let _ = SYS_FUTEX; }\n"),
        ("unapproved-spin-loop", b"fn f() { core::hint::spin_loop(); }\n"),
    ]
    good_cases = [
        b"fn f(c: bool) -> Option<i32> { c.then(|| compute()) }\n",
        b"fn f(p: (i32, i32)) -> i32 { p.1 + pair().0 }\n",
        b"fn f(i: usize) -> i32 { [4, 2, 1][i] }\n",
        b"fn f(i: usize) -> i32 { [1, 2][i] }\n",
        b"fn f(x: Option<i32>) -> Option<i32> { x.map(|v| v + 1) }\n",
        b"// #[rustfmt::skip] (work(), 0).1 [1, 2][usize::from(c)] c.then(|| work());\n",
        b"const S: &str = \"#[rustfmt::skip] (work(), 0).1\";\n",
        b"fn f() { let _ = std::io::stdout().lock(); }\n",
        b"fn f(m: &T) { let _ = m.try_lock(); }\n",
        b"#[test]\nfn t() { let m = std::sync::Mutex::new(1); let _ = m.lock(); }\n",
    ]
    for expected_rule, src in bad_cases:
        got = [rule for _, _, rule, _ in check_source("<test>", src, parser)]
        if expected_rule not in got:
            print(f"SELF-TEST FAIL: expected {expected_rule} for {src!r}, got {got}", file=sys.stderr)
            return 1
    for src in good_cases:
        got = check_source("<test>", src, parser)
        if got:
            print(f"SELF-TEST FAIL: unexpected finding for {src!r}: {got}", file=sys.stderr)
            return 1
    print(f"PASS: self-test verified {len(bad_cases)} negative and {len(good_cases)} positive cases.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check Rust sources for obfuscated line-golf patterns via AST.")
    ap.add_argument("--root", type=Path, default=Path("."), help="repository root directory")
    ap.add_argument("--self-test", action="store_true", help="run built-in AST rule self-tests")
    ap.add_argument("paths", nargs="*", help="relative paths to scan (default: workspace Rust dirs)")
    args = ap.parse_args(argv)

    parser = Parser(RUST)
    if args.self_test:
        return run_self_test(parser)

    root = args.root.resolve()
    files = iter_rust_files(root, args.paths or list(DEFAULT_DIRS))
    findings: list[tuple[str, int, str, str]] = []
    for path in files:
        rel = str(path.relative_to(root))
        findings.extend(check_source(rel, path.read_bytes(), parser))

    if findings:
        print(f"FAIL: {len(findings)} Rust anti-line-golf AST violation(s) found:", file=sys.stderr)
        for rel, line, rule, msg in findings:
            print(f"  {rel}:{line} [{rule}] {msg}", file=sys.stderr)
        return 1
    print(f"PASS: checked {len(files)} Rust files with 0 anti-line-golf AST violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
