// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use std::fmt::Write;

const BASE: &str = "%rd_ptx_instr_base";
const ADDR: &str = "%rd_ptx_instr_addr";
const AREA: &str = "__ptx_register_save_area";

fn registers(line: &str, regs: &mut Vec<(String, u32)>) {
    let Some((decl, _)) = line.split_once(';') else {
        return;
    };
    let mut fields = decl.split_whitespace();
    if fields.next() != Some(".reg") {
        return;
    }
    let width = match fields.next() {
        Some(".b8" | ".s8" | ".u8") => 8,
        Some(".b16" | ".s16" | ".u16" | ".f16") => 16,
        Some(".b32" | ".s32" | ".u32" | ".f32") => 32,
        Some(".b64" | ".s64" | ".u64" | ".f64" | ".f64x2") => 64,
        _ => return,
    };
    for name in fields
        .flat_map(|field| field.split(','))
        .filter(|s| !s.is_empty())
    {
        let vector = name.strip_suffix('>').and_then(|s| s.split_once('<'));
        let base = vector.map_or(name, |v| v.0);
        if matches!(base, "%SP" | "%SPL" | BASE | ADDR) {
            continue;
        }
        if let Some((_, n)) = vector {
            if let Ok(count) = n.parse::<u32>() {
                regs.extend((0..count).map(|i| (format!("{base}{i}"), width)));
            }
        } else {
            regs.push((name.to_owned(), width));
        }
    }
}

fn instrument(lines: &[&str], out: &mut String) {
    let mut regs = vec![];
    let mut body = lines.iter().copied().peekable();
    while let Some(line) = body.next_if(|l| {
        let s = l.trim_start();
        s.is_empty()
            || s.starts_with("//")
            || matches!(s.split_whitespace().next(), Some(".reg" | ".local"))
    }) {
        registers(line, &mut regs);
        out.push_str(line);
    }
    let mut pop = String::new();
    if !regs.is_empty() {
        let _ = writeln!(
            out,
            "\t.local .align 8 .b8 {AREA}[{}];\n\t.reg .b64 {BASE};\n\t.reg .b64 {ADDR};",
            regs.len() * 8
        );
        let base = format!("\tmov.u64 {BASE}, {AREA};\n");
        out.push_str(&base);
        pop.push_str(&base);
        let address = |i: usize| format!("\tadd.u64 {ADDR}, {BASE}, {};\n", i * 8);
        for (i, (name, width)) in regs.iter().enumerate() {
            out.push_str(&address(i));
            let _ = writeln!(out, "\tst.local.u{width} [{ADDR}], {name};");
        }
        for (i, (name, width)) in regs.iter().enumerate().rev() {
            pop.push_str(&address(i));
            let _ = writeln!(pop, "\tld.local.u{width} {name}, [{ADDR}];");
        }
    }
    for line in body {
        let mut words = line.split_whitespace();
        let mut op = words.next();
        if op.is_some_and(|s| s.starts_with('@')) {
            op = words.next()
        }
        if matches!(op, Some("ret;" | "ret")) {
            out.push_str(&pop)
        }
        out.push_str(line);
    }
}

pub fn guard(ptx: &str) -> String {
    let lines: Vec<_> = ptx.split_inclusive('\n').collect();
    let mut out = String::new();
    let mut signature = false;
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        i += 1;
        out.push_str(line);
        let mut fields = line.split_whitespace().skip_while(|s| *s == ".visible");
        if matches!(fields.next(), Some(".func" | ".entry")) {
            signature = true
        }
        if signature && line.trim() == "{" {
            signature = false;
            let mut depth = 1;
            let start = i;
            while i < lines.len() {
                match lines[i].split_whitespace().next() {
                    Some("{") => depth += 1,
                    Some("}") => depth -= 1,
                    _ => (),
                }
                if depth == 0 {
                    break;
                }
                i += 1;
            }
            if depth == 0 {
                instrument(&lines[start..i], &mut out)
            } else {
                out.extend(lines[start..i].iter().copied())
            }
        }
    }
    out
}
