// SPDX-License-Identifier: MIT
use super::*;
use std::ops::Range;

pub fn reads(words: &[u64], reg: u64) -> bool {
    // Stop each path at the first write. Both successors of a conditional
    // jump can still observe the incoming value.
    let mut seen = vec![false; words.len()];
    let mut todo = vec![0];
    while let Some(mut pc) = todo.pop() {
        while let Some(&word) = words.get(pc) {
            if std::mem::replace(&mut seen[pc], true) {
                break;
            }
            let op = word as u8;
            let dst = (word >> 8) & 15 == reg;
            let src = (word >> 12) & 15 == reg;
            let x = op & 8 != 0 && src;
            let off = (word >> 16) as i16 as isize;
            pc += 1;
            let (read, stop) = match op & 7 {
                4 | 7 => (x || dst && op & 0xf0 != 0xb0, dst),
                0 if op == 0x18 => {
                    pc += 1;
                    (false, dst)
                }
                0 => (reg == 6 || src, reg == 0),
                1 => (src, dst),
                2 => (dst, false),
                3 => (dst || src || reg == 0 && matches!(op, 0xdb | 0xc3), false),
                _ => match op & 0xf0 {
                    0 => {
                        let delta = if op & 7 == 6 {
                            (word >> 32) as i32 as isize
                        } else {
                            off
                        };
                        pc = pc.wrapping_add_signed(delta);
                        continue;
                    }
                    0x80 => ((1..=5).contains(&reg), reg <= 5),
                    0x90 => (reg == 0, true),
                    _ => {
                        todo.push(pc.wrapping_add_signed(off));
                        (dst || x, false)
                    }
                },
            };
            if read {
                return true;
            }
            if stop {
                break;
            }
        }
    }
    false
}

pub fn kernel(ptx: &str, name: &str) -> Option<Range<usize>> {
    if name.is_empty() || !ptx.contains(name) {
        return None;
    }
    for (i, _) in ptx.match_indices(".entry") {
        let tail = &ptx[i + 6..];
        if ptx[..i]
            .rsplit('\n')
            .next()
            .is_some_and(|line| line.contains("//"))
        {
            continue;
        }
        if !tail.starts_with(char::is_whitespace) {
            continue;
        }
        let Some(params) = tail.trim_start().strip_prefix(name) else {
            continue;
        };
        if !params.trim_start().starts_with('(') {
            continue;
        }
        let after = params.split_once(')')?.1;
        let mut depth = 0usize;
        let mut offset = ptx.len() - after.len();
        for line in after.split_inclusive('\n') {
            let code = line.split("//").next()?;
            for (j, ch) in code.match_indices(['{', '}']) {
                if ch == "{" {
                    depth += 1
                } else {
                    depth = depth.checked_sub(1)?;
                    if depth == 0 {
                        let prefix = ptx[..i].trim_end();
                        let start = if prefix.ends_with(".visible") {
                            prefix.len() - 8
                        } else {
                            i
                        };
                        return Some(start..offset + j + 1);
                    }
                }
            }
            offset += line.len();
        }
    }
    None
}

fn returns(body: &str, name: &str) -> String {
    let mut out = String::new();
    let mut last = 0;
    for (end, _) in body.match_indices(';') {
        let Some(op) = ["ret", "exit"]
            .into_iter()
            .find(|op| body[last..end].ends_with(op))
        else {
            continue;
        };
        let prefix = &body[..end - op.len()];
        if prefix.ends_with(|c: char| c.is_ascii_alphanumeric() || "_.$%@".contains(c)) {
            continue;
        }
        if prefix
            .rsplit('\n')
            .next()
            .is_some_and(|line| line.contains("//"))
        {
            continue;
        }
        // Keep the label on the new call, and repeat its indentation and
        // predicate on the original instruction.
        let mut before = prefix;
        let pred = before
            .trim_end()
            .rsplit([' ', '\t', '\n', '\r', ':'])
            .next()
            .unwrap_or_default();
        let predicate = if pred.starts_with('@') {
            let pos = before.trim_end().len() - pred.len();
            before = &before[..pos];
            &prefix[pos..]
        } else {
            ""
        };
        if let Some(label) = before.trim_end().strip_suffix(':') {
            before =
                label.trim_end_matches(|c: char| c.is_ascii_alphanumeric() || "_$.".contains(c));
        }
        out.push_str(&body[last..prefix.len()]);
        let _ = writeln!(out, "call {name};");
        out.push_str(&before[before.trim_end().len()..]);
        out.push_str(predicate);
        out.push_str(&body[prefix.len()..=end]);
        last = end + 1;
    }
    out.push_str(&body[last..]);
    out
}

fn memory(line: &str) -> bool {
    let Some((op, operands)) = line
        .trim()
        .strip_suffix(';')
        .and_then(|s| s.split_once(' '))
    else {
        return false;
    };
    let mut parts = op.split('.');
    matches!(parts.next(), Some("ld" | "st"))
        && matches!(
            parts.next(),
            Some("const" | "global" | "local" | "param" | "")
        )
        && matches!(
            parts.next(),
            Some(
                "s8" | "s16"
                    | "s32"
                    | "s64"
                    | "u8"
                    | "u16"
                    | "u32"
                    | "u64"
                    | "b8"
                    | "b16"
                    | "b32"
                    | "b64"
                    | "b128"
                    | "f16"
                    | "f16x2"
                    | "f32"
                    | "f64"
            )
        )
        && parts.next().is_none()
        && operands
            .split_once(',')
            .is_some_and(|(a, b)| !a.is_empty() && !b.is_empty())
}

pub fn compile(
    words: &[u64],
    sm: &CStr,
    name: &CStr,
    guard: bool,
    args: bool,
    line: &str,
) -> Option<String> {
    use llvmbpf_compiler::{emit_llvm_ir_with_options, Options};

    // Device helpers take map fds. Other pseudo loads need device addresses.
    if words
        .iter()
        .any(|word| word & 0xff == 0x18 && (word >> 12) & 15 > 1)
    {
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
    unsafe extern "C" {
        fn ptx_emit(
            ir: *const c_char,
            sm: *const c_char,
            name: *const c_char,
            args: bool,
            line: *const u8,
            length: usize,
            out: *mut std::ffi::c_void,
            write: unsafe extern "C" fn(*mut std::ffi::c_void, *const u8, usize),
        );
    }
    unsafe extern "C" fn receive(out: *mut std::ffi::c_void, data: *const u8, len: usize) {
        if let Ok(s) = std::str::from_utf8(std::slice::from_raw_parts(data, len)) {
            *out.cast::<String>() = compiled(s);
        }
    }
    let mut ptx = String::new();
    unsafe {
        ptx_emit(
            ir.as_ptr(),
            sm.as_ptr(),
            name.as_ptr(),
            args,
            line.as_ptr(),
            line.len(),
            (&mut ptx as *mut String).cast(),
            receive,
        )
    }
    if ptx.is_empty() {
        None
    } else if guard {
        Some(guard::guard(&ptx))
    } else {
        Some(ptx)
    }
}

fn probe(words: &[u64], name: &str, line: &str) -> Option<String> {
    compile(
        words,
        c"sm_61",
        &CString::new(name).ok()?,
        false,
        false,
        line,
    )
}

pub fn process(id: usize, raw: &str) -> std::result::Result<String, i32> {
    let (mut ptx, target, words) = parse_request(raw).map_err(|_| 64)?;
    let config = Json::parse(CONFIGS.get(id).ok_or(64)?).map_err(|_| 64)?;
    if !validate(&ptx, config.field("validation").map_err(|_| 64)?) {
        return Err(66);
    }
    if id == 2 {
        let text = reads(&words, 1);
        let mut functions = String::new();
        let mut body = String::new();
        let mut count = 0;
        for line in ptx.split_terminator('\n') {
            let _ = writeln!(body, "{line}");
            if memory(line) {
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
    let name = if id == 0 {
        if words.is_empty() {
            return Ok(response(ptx, false));
        }
        let name = format!("__probe_func__{target}");
        let stub = config
            .field("parameters")
            .and_then(|p| p.text("stub_name"))
            .map_err(|_| 64)?;
        let mut patched = false;
        for op in ["call", "call.uni"] {
            let pattern = format!("{op} {stub}");
            if ptx.contains(&pattern) {
                ptx = ptx.replace(&pattern, &format!("{op} {name}"));
                patched = true;
            }
        }
        if !patched {
            let Some(range) = kernel(&ptx, &target) else {
                return Ok(response(ptx, false));
            };
            let mut i = range.start + ptx[range].find('{').ok_or(66)? + 1;
            if ptx[i..].starts_with('\n') {
                i += 1
            }
            ptx.insert_str(i, &format!("\n    call {name};\n"));
        }
        name
    } else {
        let Some(range) = kernel(&ptx, &target) else {
            return Ok(response(ptx, false));
        };
        let name = format!("__retprobe_func__{target}");
        let body = returns(&ptx[range.clone()], &name);
        ptx.replace_range(range, &body);
        name
    };
    let func = probe(&words, &name, "").ok_or(66)?;
    Ok(response(format!("{func}\n{ptx}"), true))
}
