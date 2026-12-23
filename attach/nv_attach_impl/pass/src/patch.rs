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

fn in_comment(prefix: &str) -> bool {
    prefix
        .rsplit('\n')
        .next()
        .is_some_and(|line| line.contains("//"))
}

pub fn kernel(ptx: &str, name: &str) -> Option<Range<usize>> {
    if name.is_empty() || !ptx.contains(name) {
        return None;
    }
    for (i, _) in ptx.match_indices(".entry") {
        let tail = &ptx[i + 6..];
        if in_comment(&ptx[..i]) || !tail.starts_with(char::is_whitespace) {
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
        if prefix.ends_with(|c: char| c.is_ascii_alphanumeric() || "_.$%@".contains(c))
            || in_comment(prefix)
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
    let (Some("ld" | "st"), Some("const" | "global" | "local" | "param" | ""), Some(ty), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    const TYPES: &[&str] = &[
        "s8", "s16", "s32", "s64", "u8", "u16", "u32", "u64", "b8", "b16", "b32", "b64", "b128",
        "f16", "f16x2", "f32", "f64",
    ];
    TYPES.contains(&ty)
        && operands
            .split_once(',')
            .is_some_and(|(a, b)| !a.is_empty() && !b.is_empty())
}

pub fn compile(words: &[u64], sm: &CStr, name: &CStr, guard: bool, line: &str) -> Option<String> {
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
    let ptx = abi::emit(&ir, sm, name, line);
    if ptx.is_empty() {
        None
    } else if guard {
        Some(guard::guard(&ptx))
    } else {
        Some(ptx)
    }
}

fn probe(words: &[u64], name: &str, line: &str) -> Option<String> {
    compile(words, c"sm_61", &CString::new(name).ok()?, false, line)
}

pub fn process(id: usize, raw: &str) -> std::result::Result<String, i32> {
    let (ptx, kernel, words) = parse_request(raw).map_err(|_| 64)?;
    let out = process_raw(id, &ptx, &kernel, &words)?;
    let modified = out.is_some();
    Ok(response(out.unwrap_or(ptx), modified))
}

pub fn process_raw(
    id: usize,
    ptx: &str,
    target: &str,
    words: &[u64],
) -> std::result::Result<Option<String>, i32> {
    let config = Json::parse(CONFIGS.get(id).ok_or(64)?).map_err(|_| 64)?;
    if !validate(ptx, config.field("validation").map_err(|_| 64)?) {
        return Err(66);
    }
    if id == 2 {
        if !ptx.split_terminator('\n').any(memory) {
            return Ok(None);
        }
        let text = reads(words, 1);
        let mut functions = String::new();
        let mut body = String::new();
        let mut count = 0;
        for line in ptx.split_terminator('\n') {
            let _ = writeln!(body, "{line}");
            if memory(line) {
                count += 1;
                let name = format!("__memcapture__{count}");
                let func = probe(words, &name, if text { line } else { "" }).ok_or(66)?;
                let _ = writeln!(functions, "{func}");
                let _ = writeln!(body, "call {name};");
            }
        }
        return Ok(Some(format!("{functions}\n{body}")));
    }
    if id == 0 {
        if words.is_empty() {
            return Ok(None);
        }
        let name = format!("__probe_func__{target}");
        let stub = config
            .field("parameters")
            .and_then(|p| p.text("stub_name"))
            .map_err(|_| 64)?;
        let has_call = ["call", "call.uni"]
            .into_iter()
            .any(|op| ptx.contains(&format!("{op} {stub}")));
        let range = if has_call {
            None
        } else {
            let Some(range) = kernel(ptx, target) else {
                return Ok(None);
            };
            Some(range)
        };
        let mut out = ptx.to_owned();
        if has_call {
            for op in ["call", "call.uni"] {
                let pattern = format!("{op} {stub}");
                if out.contains(&pattern) {
                    out = out.replace(&pattern, &format!("{op} {name}"));
                }
            }
        } else if let Some(range) = range {
            let mut i = range.start + out[range].find('{').ok_or(66)? + 1;
            if out[i..].starts_with('\n') {
                i += 1
            }
            out.insert_str(i, &format!("\n    call {name};\n"));
        }
        let func = probe(words, &name, "").ok_or(66)?;
        return Ok(Some(format!("{func}\n{out}")));
    }
    let Some(range) = kernel(ptx, target) else {
        return Ok(None);
    };
    let name = format!("__retprobe_func__{target}");
    let body = returns(&ptx[range.clone()], &name);
    let mut out = ptx.to_owned();
    out.replace_range(range, &body);
    let func = probe(words, &name, "").ok_or(66)?;
    Ok(Some(format!("{func}\n{out}")))
}
