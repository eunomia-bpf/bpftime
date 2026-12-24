// SPDX-License-Identifier: MIT
use super::{return_if, Write};

const BASE: &str = "%rd_ptx_instr_base";
const ADDR: &str = "%rd_ptx_instr_addr";
const AREA: &str = "__ptx_register_save_area";

fn registers(line: &str, regs: &mut Vec<(String, u32)>) {
    let Some((decl, _)) = line.split_once(';') else {
        return;
    };
    let mut fields = decl.split_whitespace();
    return_if!(fields.next() != Some(".reg"));
    let width = match fields.next() {
        Some(".b8" | ".s8" | ".u8") => 8,
        Some(".b16" | ".s16" | ".u16" | ".f16") => 16,
        Some(".b32" | ".s32" | ".u32" | ".f32") => 32,
        Some(".b64" | ".s64" | ".u64" | ".f64" | ".f64x2") => 64,
        _ => return,
    };
    let names = fields.flat_map(|s| s.split(','));
    for name in names.filter(|s| !s.is_empty()) {
        let vector = name.strip_suffix('>').and_then(|s| s.split_once('<'));
        let base = vector.map_or(name, |v| v.0);
        if matches!(base, "%SP" | "%SPL" | BASE | ADDR) {
            continue;
        }
        if let Some((_, n)) = vector {
            let count = n.parse::<u32>().unwrap_or_default();
            regs.extend((0..count).map(|i| (format!("{base}{i}"), width)));
        } else {
            regs.push((name.to_owned(), width));
        }
    }
}

fn instrument(lines: &str, out: &mut String) {
    let mut regs = vec![];
    let mut body = lines.split_inclusive('\n').peekable();
    while let Some(line) = body.next_if(|l| {
        l.trim_start().starts_with("//")
            || matches!(l.split_whitespace().next(), None | Some(".reg" | ".local"))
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
        let op = line.split_whitespace().find(|s| !s.starts_with('@'));
        if matches!(op, Some("ret;" | "ret")) {
            out.push_str(&pop)
        }
        out.push_str(line);
    }
}

pub fn guard(mut ptx: &str) -> String {
    let mut out = String::with_capacity(ptx.len());
    let mut signature = false;
    while let Some((line, rest)) = ptx.split_once('\n') {
        out.push_str(&ptx[..=line.len()]);
        ptx = rest;
        let directive = line.split_whitespace().find(|s| *s != ".visible");
        signature |= matches!(directive, Some(".func" | ".entry"));
        if signature && line.trim() == "{" {
            // Only a balanced body can receive a save and restore sequence.
            let Some(end) = super::patch::body_end(ptx, 1) else {
                break;
            };
            instrument(&ptx[..end - 1], &mut out);
            ptx = &ptx[end - 1..];
            signature = false;
        }
    }
    out.push_str(ptx);
    out
}
