// SPDX-License-Identifier: MIT
use super::*;
use std::ops::Range;

pub fn reads(words: &[u64], reg: u64) -> bool {
    // Stop each path at the first write. Both successors of a conditional
    // jump can still observe the incoming value.
    let mut seen = vec![false; words.len()];
    let mut todo = vec![0];
    while let Some(pc) = todo.pop() {
        let Some(&word) = words.get(pc) else { continue };
        if std::mem::replace(&mut seen[pc], true) {
            continue;
        }
        let op = word as u8;
        let dst = (word >> 8) & 15 == reg;
        let src = (word >> 12) & 15 == reg;
        let x = op & 8 != 0 && src;
        let next = pc + 1;
        let (read, stop) = match op & 7 {
            4 | 7 => (x || dst && op & 0xf0 != 0xb0, dst),
            0 if op == 0x18 => (false, dst),
            0 => (reg == 6 || src, reg == 0),
            1 => (src, dst),
            2 => (dst, false),
            3 => (dst || src || reg == 0 && matches!(op, 0xdb | 0xc3), false),
            _ if op & 0xf0 == 0x80 => ((1..=5).contains(&reg), reg <= 5),
            _ if op & 0xf0 == 0x90 => (reg == 0, true),
            class => {
                // Only an unconditional JMP32 stores the displacement in imm.
                let jump = op & 0xf0 == 0;
                let delta = match (class, jump) {
                    (6, true) => (word >> 32) as i32,
                    _ => (word >> 16) as i16 as i32,
                };
                todo.push(next.wrapping_add_signed(delta as isize));
                (!jump && (dst || x), jump)
            }
        };
        if read {
            return true;
        }
        if !stop {
            todo.push(next + usize::from(op == 0x18))
        }
    }
    false
}

fn in_comment(prefix: &str) -> bool {
    let line = prefix.rsplit('\n').next().unwrap_or_default();
    line.contains("//")
}

pub fn kernel(ptx: &str, name: &str) -> Option<Range<usize>> {
    if name.is_empty() {
        return None;
    }
    let (i, params) = ptx.match_indices(".entry").find_map(|(i, _)| {
        let tail = &ptx[i + 6..];
        let params = tail.trim_start().strip_prefix(name)?.trim_start();
        (tail.starts_with(char::is_whitespace) && params.starts_with('(') && !in_comment(&ptx[..i]))
            .then_some((i, params))
    })?;
    let visible = ptx[..i].trim_end().strip_suffix(".visible");
    let start = visible.map_or(i, str::len);
    let body = params.split_once(')')?.1;
    let end = body_end(body, 0)?;
    Some(start..ptx.len() - body.len() + end)
}

// Return the byte just past the matching brace, ignoring braces in comments.
// The register guard has already consumed the opening brace.
pub(super) fn body_end(body: &str, mut depth: usize) -> Option<usize> {
    for (pos, brace) in body.match_indices(['{', '}']) {
        if in_comment(&body[..pos]) {
            continue;
        }
        match brace {
            "{" => depth += 1,
            "}" if depth == 1 => return Some(pos + 1),
            _ => depth = depth.checked_sub(1)?,
        }
    }
    None
}

fn returns(body: &str, name: &str) -> String {
    let mut out = String::new();
    let ident = |c: char| c.is_ascii_alphanumeric() || "_$.".contains(c);
    let mut last = 0;
    for (end, _) in body.match_indices(';') {
        let inst = &body[..end];
        let op = inst
            .strip_suffix("ret")
            .or_else(|| inst.strip_suffix("exit"));
        let Some(prefix) = op else { continue };
        if prefix.ends_with(ident) || prefix.ends_with(['%', '@']) || in_comment(prefix) {
            continue;
        }
        // Keep the label on the new call, and repeat its indentation and
        // predicate on the original instruction.
        let trimmed = prefix.trim_end();
        let mut tokens = trimmed.rsplit([' ', '\t', '\n', '\r', ':']);
        let before = match tokens.next() {
            Some(pred) if pred.starts_with('@') => &trimmed[..trimmed.len() - pred.len()],
            _ => prefix,
        };
        let label = before.trim_end().strip_suffix(':');
        let indent = label.map_or(before, |l| l.trim_end_matches(ident));
        out.push_str(&body[last..prefix.len()]);
        let _ = writeln!(out, "call {name};");
        out.push_str(&indent[indent.trim_end().len()..]);
        last = before.len();
    }
    out.push_str(&body[last..]);
    out
}

fn memory(line: &str) -> Option<()> {
    let (op, args) = line.trim().strip_suffix(';')?.split_once(' ')?;
    let (op, rest) = op.split_once('.')?;
    let (space, ty) = rest.split_once('.')?;
    let (dest, source) = args.split_once(',')?;
    const TYPES: &[&str] = &[
        "s8", "s16", "s32", "s64", "u8", "u16", "u32", "u64", "b8", "b16", "b32", "b64", "b128",
        "f16", "f16x2", "f32", "f64",
    ];
    let valid_op = matches!(op, "ld" | "st") && TYPES.contains(&ty);
    let valid_space = matches!(space, "const" | "global" | "local" | "param" | "");
    (valid_op && valid_space && !dest.is_empty() && !source.is_empty()).then_some(())
}

pub fn compile(words: &[u64], sm: &CStr, name: &CStr, guard: bool, line: &str) -> Option<String> {
    use llvmbpf_compiler::{emit_llvm_ir_with_options, Options};

    // Device helpers take map fds. Other pseudo loads need device addresses.
    let unsupported = |word: &u64| word & 0xff == 0x18 && (word >> 12) & 15 > 1;
    if words.iter().any(unsupported) {
        return None;
    }
    extern "C" fn map_fd(_: u8, id: u32) -> u64 {
        id.into()
    }
    let options = Options {
        resolve_lddw: Some(map_fd),
        ..Default::default()
    };
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let ir = CString::new(emit_llvm_ir_with_options(&bytes, &options)?).ok()?;
    let ptx = abi::emit(&ir, sm, name, line);
    (!ptx.is_empty()).then(|| if guard { guard::guard(&ptx) } else { ptx })
}

fn probe(words: &[u64], name: &str, line: &str) -> Option<String> {
    compile(words, c"sm_61", &CString::new(name).ok()?, false, line)
}

pub fn process(id: usize, raw: &str) -> std::result::Result<String, i32> {
    let (mut ptx, target, words) = parse_request(raw).map_err(|_| 64)?;
    let config = Json::parse(CONFIGS.get(id).ok_or(64)?).map_err(|_| 64)?;
    let rules = config.field("validation").map_err(|_| 64)?;
    if !validate(&ptx, rules) {
        return Err(66);
    }

    if id == 2 {
        let text = reads(&words, 1);
        let mut functions = String::new();
        let mut body = String::new();
        let mut count = 0;
        for line in ptx.split_terminator('\n') {
            let _ = writeln!(body, "{line}");
            if memory(line).is_some() {
                count += 1;
                let name = format!("__memcapture__{count}");
                let func = probe(&words, &name, if text { line } else { "" }).ok_or(66)?;
                let _ = writeln!(functions, "{func}");
                let _ = writeln!(body, "call {name};");
            }
        }
        if count == 0 {
            return Ok(response(ptx, false));
        }
        return Ok(response(format!("{functions}\n{body}"), true));
    }

    let entry = id == 0;
    let prefix = ["__probe_func__", "__retprobe_func__"][id];
    let name = format!("{prefix}{target}");
    let mut patched = false;
    if entry {
        if words.is_empty() {
            return Ok(response(ptx, false));
        }
        let params = config.field("parameters").map_err(|_| 64)?;
        let stub = params.text("stub_name").map_err(|_| 64)?;
        for op in ["call", "call.uni"] {
            let pattern = format!("{op} {stub}");
            if ptx.contains(&pattern) {
                ptx = ptx.replace(&pattern, &format!("{op} {name}"));
                patched = true;
            }
        }
    }
    if !patched {
        let Some(range) = kernel(&ptx, &target) else {
            return Ok(response(ptx, false));
        };
        if entry {
            let i = range.start + ptx[range].find('{').ok_or(66)? + 1;
            let at = i + usize::from(ptx[i..].starts_with('\n'));
            ptx.insert_str(at, &format!("\n    call {name};\n"));
        } else {
            let body = returns(&ptx[range.clone()], &name);
            ptx.replace_range(range, &body);
        }
    }
    let func = probe(&words, &name, "").ok_or(66)?;
    Ok(response(format!("{func}\n{ptx}"), true))
}
