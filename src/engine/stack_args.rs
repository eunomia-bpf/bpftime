//! Conservative check proving a function never reads or aliases caller stack arguments.
use super::{aarch64, x86};

// (pos, sp_off <= 0, fp: <= 0 known SP offset | 1 caller/unknown | 2 non-stack).
#[derive(Clone, Copy)]
struct St(usize, i32, i32);

impl St {
    fn ok(&self, b: u8, idx: bool, d: i32, sp: u8, fp: u8) -> bool {
        let (s, f) = (self.1, self.2);
        (b != sp || (!idx && s.saturating_add(d) < 0))
            && (b != fp || f == 2 || (f <= 0 && !idx && f.saturating_add(d) < 0))
    }
    fn sp(&mut self, v: Option<i32>) -> bool {
        v.filter(|&x| x <= 0).map(|x| self.1 = x).is_some()
    }
    fn fp(&mut self, v: i32) -> bool {
        (self.2 = v, true).1
    }
}

fn step_x86(tail: &[u8], st: &mut St) -> Option<(bool, Option<usize>)> {
    if tail.starts_with(&[0x0f, 0x0b]) || *tail.first()? == 0xf4 {
        return Some((false, None));
    }
    let m = x86::decode_meta(tail, true).ok()?;
    let (d, op, m0, p) = (m.ins, m.op, m.map == 0 && !m.vex, st.0);
    let (rw, rb) = (m.rex & 8 != 0, m.rex & 1 != 0);
    st.0 += d.len;
    if !matches!(d.relative, x86::Relative::None | x86::Relative::Rip) {
        let t = (d.relative != x86::Relative::Call).then(|| x86::target(tail, p as u64, d).ok());
        return (!matches!(t, Some(None))).then(|| (!d.terminal, t.flatten().map(|x| x as usize)));
    }
    let Some((mb, sib, disp, ioff)) = m.modrm else {
        if m0 && op == 0xc3 {
            return (st.1 == 0).then_some((false, None));
        }
        let ok = match (m0, op) {
            (false, _) => m.map == 1 && !m.vex,
            (true, 0x50..=0x5f | 0x68 | 0x6a) => {
                let pop = matches!(op, 0x58..=0x5f);
                (!pop || rb || op != 0x5d || st.fp(1))
                    && (op >= 0x68 || rb || op & 7 != 4)
                    && st.sp(st.1.checked_add(if pop { 8 } else { -8 }))
            }
            (true, 0xc9) if st.2 <= -8 => st.sp(Some(st.2 + 8)) && st.fp(1),
            (true, 0xb0..=0xbf) => (rb || op & 7 != 4) && (rb || op & 7 != 5 || st.fp(2)),
            (true, 0x90 | 0x98..=0x99 | 0xa8..=0xa9 | 0xf5 | 0xf8..=0xfd) => true,
            (true, _) => op < 0x40 && matches!(op & 7, 4 | 5),
        };
        return ok.then_some((true, None));
    };
    let (md, rf, rmf, fp) = (mb >> 6, (mb >> 3) & 7, mb & 7, st.2);
    let (reg, rm) = (rf | ((m.rex & 4) << 1), rmf | ((m.rex & 1) << 3));
    let (base, idx) = if md != 3 && rmf == 4 {
        let b = (md != 0 || sib & 7 != 5).then_some((sib & 7) | ((m.rex & 1) << 3));
        (b, ((sib >> 3) & 7) | ((m.rex & 2) << 2) != 4)
    } else {
        ((md != 3 && (md != 0 || rmf != 5)).then_some(rm), false)
    };
    if let Some(b) = base.filter(|_| !(m0 && op == 0x8d && matches!(reg, 4 | 5))) {
        st.ok(b, idx, disp, 4, 5).then_some(())?;
    }
    let ok = match (m0, op) {
        (true, 0xff) if matches!(rf, 3..=5) => false,
        (true, 0xff) if rf == 6 => st.sp(st.1.checked_add(-8)),
        (true, 0x81 | 0x83) if md == 3 && rm == 4 => {
            let imm = match op {
                0x83 => *tail.get(ioff)? as i8 as i32,
                _ => i32::from_le_bytes(tail.get(ioff..ioff + 4)?.try_into().ok()?),
            };
            rw && matches!(rf, 0 | 5) && st.sp(st.1.checked_add(if rf == 0 { imm } else { -imm }))
        }
        (true, 0x89 | 0x8b) => {
            let (d, s) = if op == 0x89 { (rm, reg) } else { (reg, rm) };
            let wr = op == 0x8b || md == 3;
            match (md == 3 && s == 4, wr && d == 4) {
                (true, _) => d == 4 || (d == 5 && rw && st.fp(st.1)),
                (_, true) => fp <= 0 && md == 3 && s == 5 && rw && st.sp(Some(fp)),
                _ => !wr || d != 5 || st.fp(if md == 3 && s == 5 { fp } else { 2 }),
            }
        }
        (true, 0x8d) if matches!(reg, 4 | 5) => {
            let v = match (idx, base) {
                (false, Some(4)) => st.1.checked_add(disp),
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
    let (w, fp, p) = (
        u32::from_le_bytes(tail.get(..4)?.try_into().ok()?),
        st.2,
        st.0,
    );
    let is = |m, v| w & m == v;
    let ret = matches!(w, 0xd65f03c0 | 0xd65f0bff | 0xd65f0fff);
    if ret || is(0xffe0001f, 0xd4200000) || is(0xffff0000, 0) {
        return (!ret || st.1 == 0).then_some((false, None));
    }
    st.0 += 4;
    let unc = is(0xfc000000, 0x14000000);
    if unc || is(0xff000000, 0x54000000) || is(0x7c000000, 0x34000000) {
        return Some((!unc, Some(aarch64::target(w, p as u64)? as usize)));
    }
    let (rd, rn) = ((w & 31) as u8, ((w >> 5) & 31) as u8);
    let ok = if is(0xbf800000, 0x91000000) {
        let imm = (((w >> 10) & 0xfff) << (usize::from(w & 0x00400000 != 0) * 12)) as i32;
        let d = if w & 0x40000000 != 0 { -imm } else { imm };
        match (rn, rd) {
            (31, 31) => st.sp(st.1.checked_add(d)),
            (31, 29) => st.1.checked_add(d).is_some_and(|v| v <= 0 && st.fp(v)),
            (31, _) => st.1.checked_add(d).is_some_and(|v| v < 0),
            (29, 31) => fp <= 0 && st.sp(fp.checked_add(d)),
            (_, 31) => false,
            _ => (rd != 29 || st.fp(2)) && (rn != 29 || st.ok(29, false, d, 31, 29)),
        }
    } else if is(0x3a000000, 0x28000000) {
        let off = ((((w >> 15) & 0x7f) as i32) << 25 >> 25) << (2 + usize::from(w >> 31 != 0));
        let (md, ld, r2) = ((w >> 23) & 3, w & 0x00400000 != 0, (w >> 10) & 31);
        let f = !ld || (rd != 29 && r2 != 29) || st.fp(if rn == 31 && md == 1 { 1 } else { 2 });
        f && st.ok(rn, false, if md == 1 { 0 } else { off }, 31, 29)
            && (!(rn == 31 && matches!(md, 1 | 3)) || st.sp(st.1.checked_add(off)))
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
    let go = || -> Option<()> {
        let h = code.get(entry..).filter(|h| !h.is_empty())?;
        let en = usize::from(!arm && h.starts_with(&[0xf3, 0x0f, 0x1e, 0xfa])) * 4;
        let z = St(entry + en, 0, 1);
        let (mut work, mut seen, mut wl, mut sl, mut n) = ([z; 32], [z; 64], 1usize, 1, 0);
        let step = if arm { step_arm } else { step_x86 };
        while let Some(i) = wl.checked_sub(1) {
            let (mut st, mut cont) = (*work.get(i)?, true);
            wl = i;
            while cont {
                n += 1;
                let t = (n <= 256).then(|| code.get(st.0..))??;
                let (c, tgt) = step(Some(t).filter(|t| !t.is_empty())?, &mut st)?;
                cont = c;
                if let Some(pos) = tgt {
                    let ns = St(pos, st.1, st.2);
                    (pos < code.len()).then_some(())?;
                    if let Some(x) = seen.get(..sl)?.iter().find(|x| x.0 == pos) {
                        (x.1 == ns.1 && x.2 == ns.2).then_some(())?;
                    } else {
                        (*seen.get_mut(sl)?, *work.get_mut(wl)?) = (ns, ns);
                        (sl, wl) = (sl + 1, wl + 1);
                    }
                }
            }
        }
        Some(())
    };
    go().is_some()
}
