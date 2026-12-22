//! Emission into bounded slots. Only the OS layer writes executable memory.
use crate::{aarch64 as arm, delta, hotpatch, layout, thunk, window, write, x86, Error, Result};

/// A validated write plan. The original bytes in `saved[..len]` start
/// at `at`, which can precede the entry point for an Intel hotpatch.
pub struct Patch {
    pub at: usize,
    pub len: usize,
    pub saved: [u8; 32],
    /// An Intel rel32 displacement or a complete Arm branch instruction.
    pub word: u32,
    /// The Arm landing sequence already signed the link register.
    pub pac: bool,
}

/// The decoder supplies a complete boundary. Atomic windows must match exactly.
pub fn length(decoded: usize, needed: usize, padding: usize) -> Result<usize> {
    if decoded < needed || needed == 0 || decoded > 32 || padding > 32 - decoded {
        return Err(Error::Unsupported);
    }
    if needed != 5 && decoded != needed {
        return Err(Error::Unsupported);
    }
    Ok(decoded + padding)
}

/// Emit ENDBR64 and undo the dispatcher spill before entering the body
/// at offset 128. The LEA preserves the restored flags.
pub fn continuation(code: &mut [u8]) -> Result<()> {
    let prefix = [0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0xa4, 0x24, 136, 0, 0, 0];
    write(code, 116, &prefix)?;
    if window(code, 116, 12)? != prefix {
        return Err(Error::Validation);
    }
    Ok(())
}

pub fn entry(
    code: &mut [u8],
    pc: u64,
    site: u64,
    dispatch: u64,
    machine: u16,
    target: u64,
) -> Result<()> {
    let bytes = thunk::build(machine, pc, site, dispatch, target)?;
    write(code, 0, &bytes)?;
    thunk::validate(machine, pc, site, dispatch, target, code)?;
    if machine == 62 {
        continuation(code)?
    }
    Ok(())
}

pub fn indirect(code: &mut [u8], target: u64) -> Result<()> {
    let jmp = [0xff, 0x25, 0, 0, 0, 0];
    write(code, 0, &jmp)?;
    write(code, 6, &target.to_le_bytes())?;
    if window(code, 0, 6)? != jmp || window(code, 6, 8)? != target.to_le_bytes() {
        return Err(Error::Validation);
    }
    Ok(())
}

fn minimum(input: &[u8], before: &[u8], pc: usize, skip: usize, live: bool) -> Result<usize> {
    let pad = before.len();
    Ok(if pad != 0 {
        hotpatch::validate(before, input, pc as u64)?;
        if skip != 0 {
            return Err(Error::Unsupported);
        }
        2
    } else if live {
        let len = x86::decode(input)?.len;
        if len < 5 {
            return Err(Error::Unsupported);
        }
        if len > 8 || (pc & 7) + len > 8 {
            return Err(Error::Unsupported);
        }
        len
    } else {
        5
    })
}

fn landing(src: &[u8]) -> Result<usize> {
    if window(src, 0, 4)? == [0xf3, 0x0f, 0x1e, 0xfa] {
        return Ok(4);
    }
    Ok(0)
}

/// Plan an Intel patch from a 32-byte entry window. Pass an empty
/// `before` slice unless the caller owns a five-byte hotpatch pad.
pub fn intel(
    src: &[u8],
    before: &[u8],
    target: usize,
    live: bool,
    base: usize,
    body: &mut [u8],
) -> Result<Patch> {
    let skip = landing(src)?;
    let input = window(src, skip, 28)?;
    let pc = target.checked_add(skip).ok_or(Error::Range)?;
    let pad = before.len();
    let needed = minimum(input, before, pc, skip, live)?;
    let dst = base.checked_add(132).ok_or(Error::Range)? as u64;
    let mut b = x86::relocate(input, pc as u64, dst, needed)?;
    x86::validate(input, pc as u64, dst, &b)?;
    let len = length(b.consumed, needed, pad)?;
    let at = pc.checked_sub(pad).ok_or(Error::Range)?;
    let mut saved = [0; 32];
    write(&mut saved, 0, before)?;
    write(&mut saved, pad, window(input, 0, b.consumed)?)?;
    emit(input, pc, dst, &mut b, body)?;
    if !layout::reachable(at as u64, base as u64, false) {
        return Err(Error::Range);
    }
    let word = delta(base as u64, (at + 5) as u64, 32)? as u32;
    if live && pad == 0 && len != needed {
        return Err(Error::Unsupported);
    }
    Ok(Patch {
        at,
        len,
        saved,
        word,
        pac: false,
    })
}

/// Preserve the landing sequence and redirect the first patchable word.
/// The live path accepts only a NOP or an unconditional direct branch.
pub fn arm64(
    words: [u32; 3],
    target: usize,
    live: bool,
    base: usize,
    body: &mut [u8],
) -> Result<Patch> {
    let (skip, pac) = arm::landing(words)?;
    let at = target.checked_add(4 * skip).ok_or(Error::Range)?;
    let old = *words.get(skip).ok_or(Error::Invalid)?;
    if live && old != 0xd503201f && old & 0xfc000000 != 0x14000000 {
        return Err(Error::Unsupported);
    }
    let pc = at as u64;
    let next = pc.checked_add(4).ok_or(Error::Range)?;
    let dst = base.checked_add(128).ok_or(Error::Range)? as u64;
    arm_body(old, pc, next, dst, body)?;
    let mut saved = [0; 32];
    write(&mut saved, 0, &old.to_le_bytes())?;
    let word = arm::branch(pc, base as u64)?;
    Ok(Patch {
        at,
        len: length(4, 4, 0)?,
        saved,
        word,
        pac,
    })
}

fn branch_class(old: u32) -> bool {
    old & 0x7c000000 == 0x14000000
        || old & 0xff000000 == 0x54000000
        || old & 0x7e000000 == 0x34000000
        || old & 0x7e000000 == 0x36000000
}

fn emit(input: &[u8], pc: usize, dst: u64, b: &mut x86::Block, body: &mut [u8]) -> Result<()> {
    let endbr = [0xf3, 0x0f, 0x1e, 0xfa];
    let resume = pc.checked_add(b.consumed).ok_or(Error::Range)? as u64;
    write(body, 0, &endbr)?;
    write(body, 4, window(&b.bytes, 0, b.len)?)?;

    let tail = dst.checked_add(b.len as u64).ok_or(Error::Range)?;
    let d = delta(resume, tail.checked_add(5).ok_or(Error::Range)?, 32)? as i32;
    finish(input, pc, dst, b, body, (tail, resume, d))
}

fn finish(
    input: &[u8],
    pc: usize,
    dst: u64,
    b: &mut x86::Block,
    body: &mut [u8],
    (tail, resume, d): (u64, u64, i32),
) -> Result<()> {
    write(body, 4 + b.len, &[0xe9])?;
    write(body, 5 + b.len, &d.to_le_bytes())?;
    write(&mut b.bytes, 0, window(body, 4, b.len)?)?;
    x86::validate(input, pc as u64, dst, b)?;
    let jump = window(body, 4 + b.len, 5)?;
    let i = x86::decode(jump)?;
    if i.len != 5 || x86::target(jump, tail, i)? != resume {
        return Err(Error::Validation);
    }
    Ok(())
}

fn arm_body(old: u32, pc: u64, next: u64, dst: u64, body: &mut [u8]) -> Result<()> {
    let t = arm::target(old, pc);
    let internal = (t == Some(pc)) & branch_class(old);
    if old & 0x3b000000 == 0x18000000 {
        let addr = t.ok_or(Error::Unsupported)?;
        if addr.saturating_add(16) > pc && addr < next {
            return Err(Error::Unsupported);
        }
    }
    let new = if internal {
        old
    } else {
        arm::relocate(old, pc, dst)?
    };
    emit_word(new, dst, next, body)?;
    if !internal {
        arm::validate(old, new, pc, dst)?
    }
    Ok(())
}

fn emit_word(new: u32, dst: u64, next: u64, body: &mut [u8]) -> Result<()> {
    let tail = dst.checked_add(4).ok_or(Error::Range)?;
    write(body, 0, &new.to_le_bytes())?;
    write(body, 4, &arm::branch(tail, next)?.to_le_bytes())?;
    let read = |off| -> Result<u32> {
        Ok(u32::from_le_bytes(
            window(body, off, 4)?
                .try_into()
                .map_err(|_| Error::Invalid)?,
        ))
    };
    if arm::target(read(4)?, tail) != Some(next) || read(0)? != new {
        return Err(Error::Validation);
    }
    Ok(())
}

/// Entry, relocated body and dispatch targets for a single private page.
pub struct Page {
    pub base: usize,
    pub site: u64,
    pub target: usize,
    pub entry: u64,
    pub machine: u16,
    pub got: bool,
    pub plan: crate::lifecycle::Plan,
}

/// All slicing and emission happens before the mapping becomes executable.
pub fn synthesize(page: &Page, bytes: &mut [u8], source: &[u8]) -> Result<Option<Patch>> {
    let (a, b) = layout::slot(bytes.len(), 0)?;
    let (c, d) = layout::slot(bytes.len(), 1)?;
    let pc = page.base as u64;
    let dest = if page.got {
        page.target
    } else {
        page.base.checked_add(c).ok_or(Error::Range)?
    } as u64;
    let Some(front) = bytes.get_mut(a..b) else {
        return Err(Error::Capacity);
    };
    if page.plan.mode == 0 {
        entry(front, pc, page.site, page.entry, page.machine, dest)?;
    } else {
        let stub = thunk::fast(page.machine, pc, page.site, page.entry, dest)?;
        write(front, 0, &stub)?;
    }
    let Some(body) = bytes.get_mut(c..d) else {
        return Err(Error::Capacity);
    };
    if page.got {
        if page.machine == 62 {
            indirect(body, dest)?;
        }
        return Ok(None);
    }
    let patch = if page.machine == 62 {
        let pad = if page.plan.hotpatch { 5 } else { 0 };
        let before = window(source, 0, pad)?;
        let input = window(source, pad, 32)?;
        intel(
            input,
            before,
            page.target,
            page.plan.live && !page.plan.quiescent_live,
            page.base,
            body,
        )?
    } else {
        if page.target & 3 != 0 {
            return Err(Error::Invalid);
        }
        let words = [
            u32::from_le_bytes(
                window(source, 0, 4)?
                    .try_into()
                    .map_err(|_| Error::Invalid)?,
            ),
            u32::from_le_bytes(
                window(source, 4, 4)?
                    .try_into()
                    .map_err(|_| Error::Invalid)?,
            ),
            u32::from_le_bytes(
                window(source, 8, 4)?
                    .try_into()
                    .map_err(|_| Error::Invalid)?,
            ),
        ];
        arm64(words, page.target, page.plan.live, page.base, body)?
    };
    Ok(Some(patch))
}

fn mask_qword(orig: u64, jump: u64, shift: usize, len: usize) -> Result<u64> {
    if len < 5 {
        return Err(Error::Unsupported);
    }
    if shift > 3 || len > 8 || shift + len > 8 {
        return Err(Error::Unsupported);
    }
    let mask = u64::MAX >> (8 * (8 - len));
    Ok((orig & !(mask << (8 * shift))) | ((jump & mask) << (8 * shift)))
}

/// Replace one complete instruction without touching adjacent qword bytes.
pub fn atomic_qword(orig: u64, shift: usize, len: usize, rel32: u32) -> Result<u64> {
    let jump = 0x90909000000000e9 | (u64::from(rel32) << 8);
    mask_qword(orig, jump, shift, len)
}

/// Share qword containment and restoration with the executable-memory adapter.
pub fn qword(p: &Patch, orig: u64, restore: bool) -> Result<u64> {
    let shift = p.at & 7;
    if !restore {
        return atomic_qword(orig, shift, p.len, p.word);
    }
    let saved = p.saved[..8].try_into().map_err(|_| Error::Invalid)?;
    mask_qword(orig, u64::from_le_bytes(saved), shift, p.len)
}

/// Bytes for quiescent publication or exact restoration; live x86 uses atomic_qword.
pub fn replacement(p: &Patch, restore: bool, arm: bool) -> [u8; 32] {
    if restore {
        return p.saved;
    }
    let mut bytes = [0x90; 32];
    let off = if arm { 0 } else { 1 };
    let word = p.word.to_le_bytes();
    if !arm {
        bytes[0] = 0xe9;
    }
    bytes[off] = word[0];
    bytes[off + 1] = word[1];
    bytes[off + 2] = word[2];
    bytes[off + 3] = word[3];
    bytes
}
