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
# The NVIDIA backend is converted to no_std by the companion PR; remove this
# temporary exemption when that migration lands. `syscall-server/aot/Cargo.toml`
# is an excluded host LLVM compiler package whose optional `llvmbpf-compiler`
# feature links `libLLVM` and Rust `std`.
NO_STD_PATH_EXEMPTIONS = (
    "tools/cli",
    "tools/build",
    "bpftime-verifier",
    "syscall-server/aot/Cargo.toml",
    "attach/nv_attach_impl",
)
NO_STD_EXAMPLE_FILES = frozenset(("vm/vm-core/aot_conformance.rs",))
NO_STD_TEST_PATH_PARTS = frozenset({"test", "tests"})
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


def is_test_path(rel: str) -> bool:
    p = Path(rel)
    return (
        any(part in NO_STD_TEST_PATH_PARTS for part in p.parts[:-1])
        or p.name == "tests.rs"
        or p.name.endswith("_test.rs")
        or p.name.startswith("test_")
    )


def is_exempt_no_std_path(rel: str) -> bool:
    norm = rel.replace("\\", "/")
    return (
        Path(rel).name == "build.rs"
        or is_test_path(rel)
        or norm in NO_STD_EXAMPLE_FILES
        or any(norm == pre or norm.startswith(pre + "/") for pre in NO_STD_PATH_EXEMPTIONS)
    )


def cfg_expr_is_test_gated(expr: str) -> bool:
    """Return True only when a `#[cfg(...)]` predicate positively selects test/native-tests."""
    expr = expr.strip()
    if expr == "test" or (expr.startswith("feature") and "native-tests" in expr):
        return True
    for wrap in ("all(", "any("):
        if expr.startswith(wrap) and expr.endswith(")"):
            inner, parts, depth, start = expr[len(wrap) : -1], [], 0, 0
            for idx, ch in enumerate(inner):
                depth += (ch == "(") - (ch == ")")
                if ch == "," and depth == 0:
                    parts.append(inner[start:idx])
                    start = idx + 1
            parts.append(inner[start:])
            fn = any if wrap == "all(" else all
            return bool(parts) and fn(cfg_expr_is_test_gated(part) for part in parts)
    return False


def preceding_attributes(node: Node) -> list[Node]:
    attrs, prev = [], node.prev_named_sibling
    while prev is not None and prev.type in ("attribute_item", "line_comment", "block_comment"):
        if prev.type == "attribute_item":
            attrs.append(prev)
        prev = prev.prev_named_sibling
    return attrs


def attribute_is_test_gated(attr: Node, src: bytes) -> bool:
    text = node_text(attr, src).strip()
    inner = text[3:-1].strip() if text.startswith("#![") else text[2:-1].strip() if text.startswith("#[") else ""
    return inner == "test" or (inner.startswith("cfg(") and inner.endswith(")") and cfg_expr_is_test_gated(inner[4:-1]))


def is_std_feature_gated(node: Node, src: bytes) -> bool:
    for attr in preceding_attributes(node):
        text = node_text(attr, src).strip()
        if text.startswith("#[cfg(") and text.endswith(")]"):
            pred = text[6:-2]
            if 'feature = "std"' in pred and 'not(feature = "std")' not in pred:
                return True
    return False


def item_has_test_attr(node: Node, src: bytes) -> bool:
    return any(attribute_is_test_gated(attr, src) for attr in preceding_attributes(node))


def file_has_test_inner_attr(root: Node, src: bytes) -> bool:
    return any(c.type == "inner_attribute_item" and attribute_is_test_gated(c, src) for c in root.children)


def check_no_std(node: Node, rel: str, src: bytes, findings: list[tuple[str, int, str, str]]) -> None:
    if node.type == "identifier" and node_text(node, src) == "std":
        if node.parent is not None and node.parent.type in ("scoped_identifier", "scoped_use_list", "use_declaration"):
            findings.append((rel, node.start_point[0] + 1, "no-std-std-path", "non-test production code must use `core` or `alloc`, not `std`"))
    elif node.type == "extern_crate_declaration":
        if any(c.type == "identifier" and node_text(c, src) == "std" for c in node.children) and not is_std_feature_gated(node, src):
            findings.append((rel, node.start_point[0] + 1, "no-std-extern-std", "non-test production code must not declare `extern crate std`"))


def split_toml_assignment(stripped: str) -> tuple[str, str] | None:
    if "=" not in stripped or stripped.startswith("#"):
        return None
    key, rest = stripped.split("=", 1)
    key = key.strip()
    return (key, rest) if key and all(ch.isalnum() or ch in "_-" for ch in key) else None


def has_std_feature_list(value: str) -> bool:
    pos = 0
    while (idx := value.find("features", pos)) >= 0:
        after = value[idx + 8 :].lstrip()
        if after.startswith("="):
            rhs = after[1:].lstrip()
            if rhs.startswith("["):
                items = rhs[1 : rhs.find("]")] if "]" in rhs else rhs[1:]
                if '"std"' in items or "'std'" in items:
                    return True
        pos = idx + 8
    return False


def check_cargo_manifest(rel: str, text: str, findings: list[tuple[str, int, str, str]]) -> None:
    norm = rel.replace("\\", "/")
    check_verifier = norm not in ("tools/cli/Cargo.toml", "bpftime-verifier/Cargo.toml")
    check_std = not is_exempt_no_std_path(rel)
    lines, section, idx = text.splitlines(), "", 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped.startswith("["):
            section = stripped[1:-1].strip() if stripped.endswith("]") else stripped
            idx += 1
            continue
        parsed = split_toml_assignment(stripped)
        if check_std and section == "features":
            if (parsed[0] if parsed else "") not in ("std", "native-tests") and any(
                tok in stripped for tok in ('"bpftime_runtime/std"', "'bpftime_runtime/std'", '"bpftime_vm/std"', "'bpftime_vm/std'")
            ):
                findings.append((rel, idx + 1, "cargo-std-feature", "Cargo features must not enable bpftime_runtime/std or bpftime_vm/std outside exempt host tools"))
            idx += 1
            continue
        if "dev-dependencies" in section or "build-dependencies" in section:
            idx += 1
            continue
        is_generic = section == "dependencies" or section.endswith(".dependencies")
        table_dep = next((d for d in ("bpftime_runtime", "bpftime_vm", "bpftime-verifier") if section == f"dependencies.{d}" or section.endswith(f".dependencies.{d}")), None)
        if not is_generic and table_dep is None:
            idx += 1
            continue
        dep = table_dep if table_dep is not None else (parsed[0] if parsed else None)
        if check_verifier and dep == "bpftime-verifier" and (parsed is not None or table_dep == "bpftime-verifier"):
            findings.append((rel, idx + 1, "cargo-verifier-cli-only", "bpftime-verifier is host-CLI tooling and must run as `bpftime verify --framed`"))
        if check_std and dep in ("bpftime_runtime", "bpftime_vm") and (parsed is not None and (is_generic or parsed[0] == "features")):
            start, block = idx, [lines[idx]]
            idx += 1
            while idx < len(lines) and not lines[idx].strip().startswith("[") and split_toml_assignment(lines[idx].strip()) is None:
                block.append(lines[idx])
                idx += 1
            if has_std_feature_list("\n".join(block)):
                findings.append((rel, start + 1, "cargo-std-feature", f"{dep} must not enable its `std` feature from production dependencies"))
            continue
        idx += 1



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

def is_lock_exempt_file(rel: str) -> bool:
    return (
        is_test_path(rel)
        or Path(rel).name == "build.rs"
        or rel.startswith("tools/build/")
        or rel == "attach/nv_attach_impl/src/native.rs"
    )


def is_stdio_receiver(recv: Node | None, src: bytes) -> bool:
    recv = unwrap_parens(recv)
    fn = recv.child_by_field_name("function") if recv is not None and recv.type == "call_expression" else None
    return fn is not None and node_text(fn, src).endswith(("stdout", "stderr", "stdin"))


def check_source(rel: str, src: bytes, parser: Parser) -> list[tuple[str, int, str, str]]:
    tree = parser.parse(src)
    findings: list[tuple[str, int, str, str]] = []
    lock_exempt = is_lock_exempt_file(rel)
    no_std_exempt = is_exempt_no_std_path(rel)
    root_in_test = file_has_test_inner_attr(tree.root_node, src)
    file_uses_rwlock = b"RwLock" in src

    def add(node: Node, rule: str, msg: str) -> None:
        findings.append((rel, node.start_point[0] + 1, rule, msg))

    def walk(node: Node, in_test: bool) -> None:
        kind = node.type
        if not in_test and item_has_test_attr(node, src):
            in_test = True
        if not in_test and not no_std_exempt:
            check_no_std(node, rel, src, findings)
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

        if not in_test and not lock_exempt:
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

    walk(tree.root_node, root_in_test)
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
        ("no-std-std-path", b"use std::ffi::CStr;\n"),
        ("no-std-std-path", b"fn f() { std::process::id(); }\n"),
        ("no-std-extern-std", b"extern crate std;\n"),
    ]
    good_cases = [
        b"fn f(c: bool) -> Option<i32> { c.then(|| compute()) }\n",
        b"fn f(p: (i32, i32)) -> i32 { p.1 + pair().0 }\n",
        b"fn f(i: usize) -> i32 { [4, 2, 1][i] }\n",
        b"fn f(i: usize) -> i32 { [1, 2][i] }\n",
        b"fn f(x: Option<i32>) -> Option<i32> { x.map(|v| v + 1) }\n",
        b"// #[rustfmt::skip] (work(), 0).1 [1, 2][usize::from(c)] c.then(|| work());\n",
        b"const S: &str = \"#[rustfmt::skip] (work(), 0).1\";\n",
        b"fn f(m: &T) { let _ = m.try_lock(); }\n",
        b"#[test]\nfn t() { let m = std::sync::Mutex::new(1); let _ = m.lock(); }\n",
    ]
    exempt_cases = [
        ("bpftime-verifier/tests/json_test.rs", b"fn f() { std::process::id(); }\n"),
        ("agent/test/preload_test.rs", b"use std::ffi::CStr;\n"),
        ("agent/build.rs", b"use std::process::Command;\n"),
        ("tools/cli/src/lib.rs", b"fn f() { let _ = std::io::stdout().lock(); std::process::id(); }\n"),
        ("tools/build/lib.rs", b"use std::env;\n"),
        ("attach/nv_attach_impl/src/lib.rs", b"fn f() { std::process::id(); }\n"),
    ]
    bad_cases.extend([
        ("no-std-std-path", b"#![cfg_attr(not(test), deny(clippy::unwrap_used))]\nfn f() { std::process::id(); }\n"),
        ("no-std-std-path", b"#[cfg(test)]\nfn t() {}\nfn prod() { std::process::id(); }\n"),
    ])
    good_cases.extend([
        b"#[cfg(test)]\nextern crate std;\n",
        b"#[cfg(test)]\nmod tests { fn f() { std::process::id(); } }\n",
        b"#[test]\nfn f() { std::thread::spawn(|| {}); }\n",
        b'#[cfg(feature = "std")]\nextern crate std;\n',
        b'#![cfg(feature = "native-tests")]\nfn f() { std::process::id(); }\n',
    ])
    for expected_rule, src in bad_cases:
        if expected_rule not in [r for _, _, r, _ in check_source("<test>", src, parser)]:
            print(f"SELF-TEST FAIL: expected {expected_rule} for {src!r}", file=sys.stderr)
            return 1
    for rel, src in [("<test>", s) for s in good_cases] + exempt_cases:
        if got := check_source(rel, src, parser):
            print(f"SELF-TEST FAIL: unexpected finding for {rel}: {got}", file=sys.stderr)
            return 1
    cargo_bad = [
        ("cargo-std-feature", "agent/Cargo.toml", '[dependencies]\nbpftime_runtime = { path = "../runtime", features = ["std"] }\n'),
        ("cargo-std-feature", "syscall-server/Cargo.toml", '[target.\'cfg(target_os = "linux")\'.dependencies]\nbpftime_vm = { path = "../vm/vm-core", features = ["std"] }\n'),
        ("cargo-std-feature", "agent/Cargo.toml", '[dependencies.bpftime_runtime]\npath = "../runtime"\nfeatures = ["std"]\n'),
        ("cargo-std-feature", "syscall-server/Cargo.toml", '[target.\'cfg(target_os = "linux")\'.dependencies.bpftime_vm]\nfeatures = ["std"]\n'),
        ("cargo-std-feature", "agent/Cargo.toml", '[features]\ndefault = ["bpftime_runtime/std"]\n'),
        ("cargo-verifier-cli-only", "syscall-server/Cargo.toml", '[target.\'cfg(target_os = "linux")\'.dependencies]\nbpftime-verifier = { path = "../bpftime-verifier" }\n'),
    ]
    cargo_good = [
        ("agent/Cargo.toml", '[dev-dependencies]\nbpftime_runtime = { path = "../runtime", features = ["std"] }\n'),
        ("tools/cli/Cargo.toml", '[dependencies]\nbpftime_runtime = { path = "../runtime", features = ["std"] }\nbpftime-verifier = { path = "../bpftime-verifier" }\n'),
        ("syscall-server/aot/Cargo.toml", '[features]\nllvmbpf-compiler = ["dep:llvmbpf-compiler", "dep:bpftime_runtime", "bpftime_runtime/std"]\n'),
        ("attach/nv_attach_impl/Cargo.toml", '[dependencies]\nbpftime_runtime = { path = "../../runtime", features = ["std"] }\n'),
        ("bpftime-verifier/Cargo.toml", '[dependencies]\nbpftime_build = { path = "../tools/build" }\n'),
    ]
    for rule, rel, text in cargo_bad:
        findings: list[tuple[str, int, str, str]] = []
        check_cargo_manifest(rel, text, findings)
        if not any(r == rule for _, _, r, _ in findings):
            print(f"SELF-TEST FAIL: expected {rule} for {rel}", file=sys.stderr)
            return 1
    for rel, text in cargo_good:
        findings = []
        check_cargo_manifest(rel, text, findings)
        if findings:
            print(f"SELF-TEST FAIL: unexpected Cargo finding for {rel}: {findings}", file=sys.stderr)
            return 1
    print(f"PASS: self-test verified {len(bad_cases) + len(cargo_bad)} negative and {len(good_cases) + len(exempt_cases) + len(cargo_good)} positive cases.")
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

    if not args.paths:
        for manifest in sorted(root.rglob("Cargo.toml")):
            rel_path = manifest.relative_to(root)
            if any(part in SKIP_PARTS for part in rel_path.parts):
                continue
            rel = rel_path.as_posix()
            check_cargo_manifest(rel, manifest.read_text(), findings)

    if findings:
        print(f"FAIL: {len(findings)} Rust no_std/style violation(s) found:", file=sys.stderr)
        for rel, line, rule, msg in findings:
            print(f"  {rel}:{line} [{rule}] {msg}", file=sys.stderr)
        return 1
    print(f"PASS: checked {len(files)} Rust files and Cargo manifests with 0 violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
