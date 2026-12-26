//! Conservative static check proving a function never reads or aliases entry
//! stack arguments (`[rsp + >=8]` on x86-64, `[sp + >=0]` on AArch64).
use super::{aarch64, x86};

// fp: <= 0 offset from entry SP; 1 caller/unknown FP; 2 proven non-stack value.
#[derive(Clone, Copy)]
struct St {
    pos: usize,
    sp: i32,
    fp: i32,
}

impl St {
    fn ok(&self, b: u8, idx: bool, d: i32, sp: u8, fp: u8) -> bool {
        let f = self.fp;
        (b != sp || (!idx && self.sp.saturating_add(d) < 0))
            && (b != fp || f == 2 || (f <= 0 && !idx && f.saturating_add(d) < 0))
    }
    fn sp(&mut self, v: Option<i32>) -> bool {
        v.filter(|&x| x <= 0).map(|x| self.sp = x).is_some()
    }
    fn fp(&mut self, v: i32) -> bool {
        self.fp = v;
        true
    }
}

fn step_x86(tail: &[u8], st: &mut St) -> Option<(bool, Option<usize>)> {
    if tail.starts_with(&[0x0f, 0x0b]) || *tail.first()? == 0xf4 {
        return Some((false, None));
    }
    let m = x86::decode_meta(tail, true).ok()?;
    let (d, op, m0) = (m.ins, m.op, m.map == 0 && !m.vex);
    let (rw, rb, p) = (m.rex & 8 != 0, m.rex & 1 != 0, st.pos);
    st.pos += d.len;
    if !matches!(d.relative, x86::Relative::None | x86::Relative::Rip) {
        let tgt = (d.relative != x86::Relative::Call).then(|| x86::target(tail, p as u64, d).ok());
        return (!matches!(tgt, Some(None)))
            .then(|| (!d.terminal, tgt.flatten().map(|t| t as usize)));
    }
    let Some((mb, sib, disp, ioff)) = m.modrm else {
        if m0 && op == 0xc3 {
            return (st.sp == 0).then_some((false, None));
        }
        let ok = match (m0, op) {
            (false, _) => m.map == 1 && !m.vex,
            (true, 0x50..=0x5f | 0x68 | 0x6a) => {
                let pop = matches!(op, 0x58..=0x5f);
                (!pop || rb || op != 0x5d || st.fp(1))
                    && (op >= 0x68 || rb || op & 7 != 4)
                    && st.sp(st.sp.checked_add(if pop { 8 } else { -8 }))
            }

            (true, 0xc9) if st.fp <= -8 => st.sp(Some(st.fp + 8)) && st.fp(1),
            (true, 0xb0..=0xbf) => (rb || op & 7 != 4) && (rb || op & 7 != 5 || st.fp(2)),
            (true, 0x90 | 0x98..=0x99 | 0xa8..=0xa9 | 0xf5 | 0xf8..=0xfd) => true,
            (true, _) => op < 0x40 && matches!(op & 7, 4 | 5),
        };
        return ok.then_some((true, None));
    };
    let (md, rf, rmf, fp) = (mb >> 6, (mb >> 3) & 7, mb & 7, st.fp);
    let (reg, rm) = (rf | ((m.rex & 4) << 1), rmf | ((m.rex & 1) << 3));
    let (mut base, mut idx) = (None, false);
    if md != 3 && rmf == 4 {
        base = (md != 0 || sib & 7 != 5).then_some((sib & 7) | ((m.rex & 1) << 3));
        idx = (((sib >> 3) & 7) | ((m.rex & 2) << 2)) != 4;
    } else if md != 3 && (md != 0 || rmf != 5) {
        base = Some(rm);
    }
    if let Some(b) = base.filter(|_| !(m0 && op == 0x8d && matches!(reg, 4 | 5))) {
        st.ok(b, idx, disp, 4, 5).then_some(())?;
    }
    let ok = match (m0, op) {
        (true, 0xff) if matches!(rf, 3..=5) => false,
        (true, 0xff) if rf == 6 => st.sp(st.sp.checked_add(-8)),
        (true, 0x81 | 0x83) if md == 3 && rm == 4 => {
            let imm = match op {
                0x83 => *tail.get(ioff)? as i8 as i32,
                _ => i32::from_le_bytes(tail.get(ioff..ioff.checked_add(4)?)?.try_into().ok()?),
            };
            rw && matches!(rf, 0 | 5) && st.sp(st.sp.checked_add(if rf == 0 { imm } else { -imm }))
        }
        (true, 0x89 | 0x8b) => {
            let (dst, src) = if op == 0x89 { (rm, reg) } else { (reg, rm) };
            let wr = op == 0x8b || md == 3;
            if md == 3 && src == 4 {
                dst == 4 || (dst == 5 && rw && st.fp(st.sp))
            } else if wr && dst == 4 {
                fp <= 0 && md == 3 && src == 5 && rw && st.sp(Some(fp))
            } else {
                !wr || dst != 5 || st.fp(if md == 3 && src == 5 { fp } else { 2 })
            }
        }
        (true, 0x8d) if matches!(reg, 4 | 5) => {
            let v = match (idx, base) {
                (false, Some(4)) => st.sp.checked_add(disp),
                (false, Some(5)) if fp <= 0 => fp.checked_add(disp),
                _ => None,
            };
            (reg == 4 && st.sp(v))
                || (reg == 5 && st.fp(v.map_or(2, |x| if x <= 0 { x } else { 1 })))
        }
        (true, 0x8d | 0x38..=0x3b | 0x84..=0x85 | 0xf6..=0xf7) => true,
        (true, 0x31 | 0x33) if md == 3 && reg == 5 && rm == 5 => st.fp(2),
        _ => reg != 4 && (md != 3 || rm != 4) && (!(reg == 5 || (md == 3 && rm == 5)) || st.fp(1)),
    };
    ok.then_some((true, None))
}

fn step_arm(tail: &[u8], st: &mut St) -> Option<(bool, Option<usize>)> {
    let w = u32::from_le_bytes(tail.get(..4)?.try_into().ok()?);
    let (fp, p, is) = (st.fp, st.pos, |m, v| w & m == v);
    let ret = matches!(w, 0xd65f03c0 | 0xd65f0bff | 0xd65f0fff);
    if ret || is(0xffe0001f, 0xd4200000) || is(0xffff0000, 0) {
        return (!ret || st.sp == 0).then_some((false, None));
    }
    st.pos += 4;
    let unc = is(0xfc000000, 0x14000000);
    if unc || is(0xff000000, 0x54000000) || is(0x7c000000, 0x34000000) {
        return Some((!unc, Some(aarch64::target(w, p as u64)? as usize)));
    }
    let (rd, rn) = ((w & 31) as u8, ((w >> 5) & 31) as u8);
    let ok = if is(0xbf800000, 0x91000000) {
        let imm = (((w >> 10) & 0xfff) << (usize::from(w & 0x00400000 != 0) * 12)) as i32;
        let d = if w & 0x40000000 != 0 { -imm } else { imm };
        match (rn, rd) {
            (31, 31) => st.sp(st.sp.checked_add(d)),
            (31, 29) => st.sp.checked_add(d).is_some_and(|v| v <= 0 && st.fp(v)),
            (31, _) => st.sp.checked_add(d).is_some_and(|v| v < 0),
            (29, 31) => fp <= 0 && st.sp(fp.checked_add(d)),
            (_, 31) => false,
            _ => (rd != 29 || st.fp(2)) && (rn != 29 || st.ok(29, false, d, 31, 29)),
        }
    } else if is(0x3a000000, 0x28000000) {
        let off = ((((w >> 15) & 0x7f) as i32) << 25 >> 25) << (2 + usize::from(w >> 31 != 0));
        let (mode, load) = ((w >> 23) & 3, w & 0x00400000 != 0);
        let f = !load
            || (rd != 29 && (w >> 10) & 31 != 29)
            || st.fp(if rn == 31 && mode == 1 { 1 } else { 2 });
        f && st.ok(rn, false, if mode == 1 { 0 } else { off }, 31, 29)
            && (!(rn == 31 && matches!(mode, 1 | 3)) || st.sp(st.sp.checked_add(off)))
    } else if is(0x3b000000, 0x39000000) {
        let off = (((w >> 10) & 0xfff) << ((w >> 30) & 3)) as i32;
        (w & 0x00400000 == 0 || rd != 29 || st.fp(2)) && st.ok(rn, false, off, 31, 29)
    } else {
        !(is(0x0a000000, 0x08000000) && (rn == 31 || (rn == 29 && fp != 2)))
            && !(is(0x1fe00000, 0x0b200000) && (rd == 31 || rn == 31))
            && (!is(0xfe1f0000, 0xd61f0000) || is(0xfffffc1f, 0xd63f0000))
            && (is(0x1c000000, 0x14000000) || rd != 29 || st.fp(2))
    };
    ok.then_some((true, None))
}

pub fn register_only(code: &[u8], entry: usize, arm: bool) -> bool {
    (|| -> Option<()> {
        let head = code.get(entry..).filter(|h| !h.is_empty())?;
        let pos = entry + usize::from(!arm && head.starts_with(&[0xf3, 0x0f, 0x1e, 0xfa])) * 4;
        let z = St { pos, sp: 0, fp: 1 };
        let (mut work, mut seen, mut wl, mut sl, mut n) = ([z; 32], [z; 64], 1usize, 1, 0);
        let step = if arm { step_arm } else { step_x86 };
        while let Some(i) = wl.checked_sub(1) {
            wl = i;
            let mut st = *work.get(i)?;
            loop {
                n += 1;
                let t = (n <= 256).then(|| code.get(st.pos..))??;
                let (cont, tgt) = step((!t.is_empty()).then_some(t)?, &mut st)?;
                if let Some(pos) = tgt {
                    let ns = St { pos, ..st };
                    (pos < code.len()).then_some(())?;
                    if let Some(x) = seen.get(..sl)?.iter().find(|x| x.pos == pos) {
                        (x.sp == ns.sp && x.fp == ns.fp).then_some(())?;
                    } else {
                        (*seen.get_mut(sl)?, *work.get_mut(wl)?) = (ns, ns);
                        (sl, wl) = (sl + 1, wl + 1);
                    }
                }
                if !cont {
                    break;
                }
            }
        }
        Some(())
    })()
    .is_some()
}
