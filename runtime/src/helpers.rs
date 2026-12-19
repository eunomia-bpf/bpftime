/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 *
 * Panic-free, bounds-checked `no_std` implementations of the pure,
 * security-critical BPF helper logic. Every entry point is a C ABI function
 * prefixed `bpftime_rs_`; the C++ side keeps the OS/VM-specific wiring
 * (shared-memory ring buffers, fault-safe probe reads, stdout I/O, TLS) and
 * delegates the parsing, arithmetic and byte-copy logic to this module.
 *
 * Hard rules observed here:
 * - no Rust references over foreign memory, only raw-pointer reads/writes;
 * - no slice/array indexing, every cursor is checked before dereferencing;
 * - no panicking arithmetic (`saturating_*` / `checked_*` / `wrapping_*`);
 * - malformed user input always becomes a negative errno, never UB.
 */

/* ---- negative errno values (mirror of <asm-generic/errno-base.h>) ------- */
const EINVAL: i64 = -22;
const ERANGE: i64 = -34;
const EFAULT: i64 = -14;

/// Maximum number of varargs accepted by the bprintf-family helpers
/// (`MAX_BPRINTF_VARARGS` in the kernel).
const MAX_ARGS: usize = 12;
/// Shared scratch space for `%s` arguments of `bpf_snprintf`.
const SCRATCH_SIZE: usize = 512;
/// Bound on a directly dereferenced `%s` string of `bpf_trace_vprintk`.
const DIRECT_STR_CAP: usize = 1024;

// ===========================================================================
// PRNG: pure xorshift/SplitMix64 math. Per-thread state and OS seeding stay
// on the C++ side (initial-exec TLS, clock/ASLR/counter entropy).
// ===========================================================================

/// SplitMix64 mixing step, identical to the previous C++ implementation.
#[no_mangle]
pub extern "C" fn bpftime_rs_splitmix64(z: u64) -> u64 {
    let mut x = z;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[repr(C)]
pub struct PrandomStep {
    /// Updated xorshift state to store back into the per-thread slot.
    pub next_state: u64,
    /// 32-bit helper return value.
    pub value: u32,
}

/// One `bpf_get_prandom_u32` draw: xorshift64* advance plus the output
/// multiply. A zero state is reseeded by the caller; this function never
/// returns a zero state to the TLS slot.
#[no_mangle]
pub extern "C" fn bpftime_rs_prandom_u32(state: u64) -> PrandomStep {
    let mut s = state;
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    let value = s.wrapping_mul(0x2545_F491_4F6C_DD1D) as u32;
    PrandomStep {
        next_state: s,
        value,
    }
}

// ===========================================================================
// bpf_csum_diff (helper 28)
// ===========================================================================

/// One's-complement checksum difference.
///
/// Mirrors the historical bpftime contract, including its quirks: both
/// sizes must be multiples of four, a null buffer contributes nothing, and
/// a negative accumulator at the end reports `-EINVAL`. All pointer accesses
/// are unaligned 16-bit loads inside the caller-owned, size-bounded regions.
///
/// # Safety
/// When non-null, `from` must be readable for `from_size` bytes and `to` for
/// `to_size` bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_csum_diff(
    from: *const u8,
    from_size: i32,
    to: *const u8,
    to_size: i32,
    seed: i32,
) -> i32 {
    if from_size < 0 || to_size < 0 || from_size % 4 != 0 || to_size % 4 != 0 {
        return EINVAL as i32;
    }
    let mut acc: i32 = seed;
    if !to.is_null() {
        let words = (to_size as usize) / 2;
        for i in 0..words {
            let word = (to as *const u16).add(i).read_unaligned();
            acc = acc.wrapping_add(word as i32);
        }
    }
    if !from.is_null() {
        let words = (from_size as usize) / 2;
        for i in 0..words {
            let word = (from as *const u16).add(i).read_unaligned();
            // Match the C++ contract: complement inside 16 bits, then
            // zero-extend so the contribution is always a positive u16.
            acc = acc.wrapping_add((!word) as i32);
        }
    }
    if acc < 0 {
        EINVAL as i32
    } else {
        acc
    }
}

// ===========================================================================
// bpf_strncmp (helper 153)
// ===========================================================================

/// Bounded, NUL-terminated string comparison with libc `strncmp` semantics:
/// at most `s1_sz` bytes participate, a NUL in either string ends the
/// comparison, and the result only carries the sign of the first difference.
///
/// # Safety
/// When non-null, `s1` must be readable for `s1_sz` bytes and `s2` for at
/// least the same number of bytes up to its NUL.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_strncmp(
    s1: *const u8,
    s1_sz: usize,
    s2: *const u8,
) -> i32 {
    if s1.is_null() || s2.is_null() {
        return match (s1.is_null(), s2.is_null()) {
            (true, true) => 0,
            (true, false) => -1,
            (false, true) => 1,
            _ => 0,
        };
    }
    for i in 0..s1_sz {
        let a = s1.add(i).read();
        let b = s2.add(i).read();
        if a != b {
            return (a as i32) - (b as i32);
        }
        if a == 0 {
            return 0;
        }
    }
    0
}

// ===========================================================================
// bpf_probe_read_str (helpers 41/43/45): plain bounded copy path.
// Fault-safe (process_vm_readv) and perf-override paths stay in C++; this is
// the direct byte-copy loop, with explicit NUL handling and no overflow.
// ===========================================================================

/// Copy a NUL-terminated string from `src` into the `dstsz`-byte destination
/// buffer. Returns the number of bytes copied including the terminating NUL;
/// when no NUL fits, the last destination byte is forced to NUL and `dstsz`
/// is returned (kernel helper contract). `dstsz == 0` returns 0. A null
/// pointer fails with `-EFAULT` instead of dereferencing null.
///
/// # Safety
/// `dst` must be writable for `dstsz` bytes and, when non-null, `src`
/// readable for up to `dstsz` bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_probe_read_str(
    dst: *mut u8,
    dstsz: usize,
    src: *const u8,
) -> i64 {
    if dstsz == 0 {
        return 0;
    }
    if dst.is_null() || src.is_null() {
        return EFAULT;
    }
    let last = dstsz - 1;
    for i in 0..dstsz {
        // Write first, then test: a NUL is copied as the terminator and a
        // non-NUL final byte is overwritten below, matching the kernel
        // contract with a single branch per byte.
        let byte = src.add(i).read();
        dst.add(i).write(byte);
        if byte == 0 {
            return i as i64 + 1;
        }
    }
    dst.add(last).write(0);
    dstsz as i64
}

// ===========================================================================
// bpf_trace_vprintk (177) and bpf_snprintf (165): shared format engine.
// ===========================================================================

/// Bounded output cursor. Bytes at or beyond `cap` are counted in `len` but
/// never written, so truncation cannot overflow the caller buffer and a
/// zero-capacity cursor never dereferences its (possibly null) pointer.
struct OutBuf {
    ptr: *mut u8,
    cap: usize,
    len: usize,
}

impl OutBuf {
    fn new(ptr: *mut u8, cap: usize) -> Self {
        OutBuf { ptr, cap, len: 0 }
    }

    fn put(&mut self, byte: u8) {
        if self.len < self.cap {
            unsafe { self.ptr.add(self.len).write(byte) };
        }
        self.len = self.len.saturating_add(1);
    }

    fn put_pad(&mut self, n: usize, byte: u8) {
        for _ in 0..n {
            self.put(byte);
        }
    }
}

/// Conversion kinds accepted by the bprintf grammar.
#[derive(Clone, Copy)]
enum Kind {
    Str,
    Char,
    Ptr,
    Int {
        signed: bool,
        wide: bool,
        base: u8,
        upper: bool,
    },
}

#[derive(Clone, Copy)]
struct Spec {
    zero: bool,
    left: bool,
    plus: bool,
    space: bool,
    width: usize,
    kind: Kind,
}

/// Callback used by `bpf_snprintf` to fetch a `%s` argument through the
/// fault-safe C++ `bpf_probe_read_str` path. Returns bytes copied including
/// NUL, or a negative errno.
pub type StrReader = extern "C" fn(dst: *mut u8, dst_size: usize, src: u64) -> i64;

/// Returns the index of the first NUL within `[fmt, fmt + fmt_size)`, or
/// `None` when the format is not terminated inside its declared size.
unsafe fn find_nul(fmt: *const u8, fmt_size: usize) -> Option<usize> {
    if fmt.is_null() {
        return None;
    }
    for i in 0..fmt_size {
        if fmt.add(i).read() == 0 {
            return Some(i);
        }
    }
    None
}

/// Reject the control bytes the kernel rejects: everything below 0x20 apart
/// from TAB/LF/VT/FF/CR (0x09..=0x0d), plus DEL (0x7f).
fn is_rejected_control(c: u8) -> bool {
    (c < 0x20 && (c < b'\t' || c > b'\r')) || c == 0x7f
}

/// Render an unsigned magnitude into a fixed 21-byte local buffer using raw
/// pointer writes only. The divisor is always a compile-time constant so no
/// divide-by-zero panic path is emitted; returns the digit count.
fn render_digits(mut value: u64, base: u8, upper: bool, buf: *mut u8) -> usize {
    const CAP: usize = 21;
    let mut pos = CAP;
    let a = if upper { b'A' } else { b'a' };
    loop {
        // Only bases 10 and 16 are accepted by the grammar; specialize both
        // so the modulo/divide operands are constants (no panic landing
        // pad), and hex uses shifts/masks with the same digit extraction.
        let digit = if base == 16 {
            (value & 0xf) as u8
        } else {
            (value % 10) as u8
        };
        let byte = if digit < 10 {
            b'0' + digit
        } else {
            a + (digit - 10)
        };
        pos = pos.wrapping_sub(1);
        unsafe { buf.add(pos).write(byte) };
        value = if base == 16 { value >> 4 } else { value / 10 };
        if value == 0 {
            break;
        }
    }
    CAP.wrapping_sub(pos)
}

/// Apply minimum width / flags around an already built prefix+digits payload.
/// Both pieces are raw pointer/length pairs to avoid slice-index panic paths.
unsafe fn emit_padded(
    out: &mut OutBuf,
    spec: Spec,
    prefix: (*const u8, usize),
    digits: (*const u8, usize),
    numeric: bool,
) {
    let body = prefix.1.saturating_add(digits.1);
    let pad = spec.width.saturating_sub(body);
    let zero_pad = spec.zero && !spec.left && numeric;
    if !spec.left && !zero_pad {
        out.put_pad(pad, b' ');
    }
    for i in 0..prefix.1 {
        unsafe { out.put(prefix.0.add(i).read()) };
    }
    if zero_pad {
        out.put_pad(pad, b'0');
    }
    for i in 0..digits.1 {
        unsafe { out.put(digits.0.add(i).read()) };
    }
    if spec.left {
        out.put_pad(pad, b' ');
    }
}

/// Format a numeric or pointer conversion from one u64 argument.
unsafe fn emit_numeric(out: &mut OutBuf, spec: Spec, arg: u64) {
    let mut buf = [0u8; 21];
    let mut prefix = [0u8; 3];
    let mut prefix_len = 0usize;
    match spec.kind {
        Kind::Ptr => {
            let n = render_digits(arg, 16, false, buf.as_mut_ptr());
            unsafe {
                prefix.as_mut_ptr().write(b'0');
                prefix.as_mut_ptr().add(1).write(b'x');
            }
            prefix_len = 2;
            let start = buf.len().wrapping_sub(n);
            emit_padded(
                out,
                spec,
                (prefix.as_ptr(), prefix_len),
                (buf.as_ptr().add(start), n),
                true,
            );
        }
        Kind::Int {
            signed,
            wide,
            base,
            upper,
        } => {
            let magnitude;
            if signed {
                let sv = if wide {
                    arg as i64
                } else {
                    (arg as u32) as i32 as i64
                };
                if sv < 0 {
                    unsafe { prefix.as_mut_ptr().add(prefix_len).write(b'-') };
                    prefix_len = prefix_len.wrapping_add(1);
                } else if spec.plus {
                    unsafe { prefix.as_mut_ptr().add(prefix_len).write(b'+') };
                    prefix_len = prefix_len.wrapping_add(1);
                } else if spec.space {
                    unsafe { prefix.as_mut_ptr().add(prefix_len).write(b' ') };
                    prefix_len = prefix_len.wrapping_add(1);
                }
                magnitude = sv.unsigned_abs();
            } else {
                magnitude = if wide { arg } else { arg as u32 as u64 };
            }
            let n = render_digits(magnitude, base, upper, buf.as_mut_ptr());
            let start = buf.len().wrapping_sub(n);
            emit_padded(
                out,
                spec,
                (prefix.as_ptr(), prefix_len),
                (buf.as_ptr().add(start), n),
                true,
            );
        }
        _ => {}
    }
}

/// Emit a string payload with width handling (strings never zero-pad).
fn emit_string(out: &mut OutBuf, spec: Spec, bytes: *const u8, len: usize) {
    let pad = spec.width.saturating_sub(len);
    if !spec.left {
        out.put_pad(pad, b' ');
    }
    for i in 0..len {
        unsafe { out.put(bytes.add(i).read()) };
    }
    if spec.left {
        out.put_pad(pad, b' ');
    }
}

/// Which bprintf entry point is being served; only `%p` rejection differs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Vprintk,
    Snprintf,
}

/// Validate and render one format string into `out`.
///
/// `args` holds `nargs` u64 values already copied into local storage; for
/// snprintf string arguments are rewritten in place to point at `scratch`.
/// `reader` is only used in snprintf mode.
unsafe fn format_inner(
    out: &mut OutBuf,
    fmt: *const u8,
    flen: usize,
    args: *mut u64,
    nargs: usize,
    mode: Mode,
    reader: Option<StrReader>,
    scratch: *mut u8,
    scratch_cap: usize,
) -> i64 {
    let mut arg_idx = 0usize;
    let mut used = 0usize;
    let mut i = 0usize;
    while i < flen {
        let c = fmt.add(i).read();
        if is_rejected_control(c) {
            return EINVAL;
        }
        if c != b'%' {
            out.put(c);
            i += 1;
            continue;
        }
        // Literal percent.
        i += 1;
        if i >= flen {
            return EINVAL;
        }
        if fmt.add(i).read() == b'%' {
            out.put(b'%');
            i += 1;
            continue;
        }
        if arg_idx >= nargs {
            return EINVAL;
        }
        // Flags: any run of "0+- ".
        let mut spec = Spec {
            zero: false,
            left: false,
            plus: false,
            space: false,
            width: 0,
            kind: Kind::Int {
                signed: false,
                wide: false,
                base: 10,
                upper: false,
            },
        };
        loop {
            match fmt.add(i).read() {
                b'0' => spec.zero = true,
                b'+' => spec.plus = true,
                b'-' => spec.left = true,
                b' ' => spec.space = true,
                _ => break,
            }
            i += 1;
            if i >= flen {
                return EINVAL;
            }
        }
        // Minimum field width.
        while i < flen && fmt.add(i).read().is_ascii_digit() {
            let d = (fmt.add(i).read() - b'0') as usize;
            spec.width = spec.width.saturating_mul(10).saturating_add(d);
            i += 1;
        }
        if i >= flen {
            return EINVAL;
        }
        let conv = fmt.add(i).read();
        if conv == b's' {
            spec.kind = Kind::Str;
        } else if conv == b'c' {
            spec.kind = Kind::Char;
        } else if conv == b'p' {
            // bpf_snprintf rejects kernel-hashed pointers such as %pK:
            // the next byte must not be an alnum qualifier.
            if mode == Mode::Snprintf {
                let next = if i + 1 < flen {
                    fmt.add(i + 1).read()
                } else {
                    0
                };
                if next.is_ascii_alphanumeric() {
                    return EINVAL;
                }
            }
            spec.kind = Kind::Ptr;
        } else {
            // Optional long modifiers, then a signed/unsigned integer.
            let mut wide = false;
            if conv == b'l' {
                wide = true;
                i += 1;
                if i >= flen {
                    return EINVAL;
                }
                if fmt.add(i).read() == b'l' {
                    i += 1;
                    if i >= flen {
                        return EINVAL;
                    }
                }
            }
            spec.kind = match fmt.add(i).read() {
                b'd' | b'i' => Kind::Int {
                    signed: true,
                    wide,
                    base: 10,
                    upper: false,
                },
                b'u' => Kind::Int {
                    signed: false,
                    wide,
                    base: 10,
                    upper: false,
                },
                b'x' => Kind::Int {
                    signed: false,
                    wide,
                    base: 16,
                    upper: false,
                },
                b'X' => Kind::Int {
                    signed: false,
                    wide,
                    base: 16,
                    upper: true,
                },
                _ => return EINVAL,
            };
        }
        let arg = args.add(arg_idx).read();
        match spec.kind {
            Kind::Str => {
                if mode == Mode::Snprintf {
                    // Strings share a 512-byte scratch region, fetched
                    // through the fault-safe reader; an unreadable pointer
                    // becomes an empty string as in the kernel.
                    if used >= scratch_cap {
                        return -28; // -ENOSPC
                    }
                    let start = used;
                    let got = match reader {
                        Some(f) => f(scratch.add(start), scratch_cap - start, arg),
                        None => return EINVAL,
                    };
                    if got <= 0 {
                        scratch.add(start).write(0);
                    } else {
                        used = used
                            .saturating_add(got as usize)
                            .min(scratch_cap);
                    }
                    let sptr = scratch.add(start);
                    let slen =
                        slice_strlen(sptr, scratch_cap.saturating_sub(start));
                    args.add(arg_idx).write(sptr as u64);
                    emit_string(out, spec, sptr, slen);
                } else {
                    // vprintk dereferences user pointers directly, bounded.
                    if arg == 0 {
                        static NULL_STR: &[u8; 6] = b"(null)";
                        emit_string(out, spec, NULL_STR.as_ptr(),
                                    NULL_STR.len());
                    } else {
                        let sptr = arg as *const u8;
                        let slen = slice_strlen(sptr, DIRECT_STR_CAP);
                        emit_string(out, spec, sptr, slen);
                    }
                }
            }
            Kind::Char => {
                let byte = arg as u8;
                emit_string(out, spec, &byte as *const u8, 1);
            }
            Kind::Ptr | Kind::Int { .. } => emit_numeric(out, spec, arg),
        }
        arg_idx += 1;
        i += 1;
    }
    out.len as i64
}

/// NUL-length scan bounded by `cap`; a string without NUL inside the bound is
/// treated as `cap` bytes long so the formatter never reads past it.
unsafe fn slice_strlen(ptr: *const u8, cap: usize) -> usize {
    if ptr.is_null() {
        return 0;
    }
    for i in 0..cap {
        if ptr.add(i).read() == 0 {
            return i;
        }
    }
    cap
}

/// Common argument validation for the bprintf helpers. On success returns the
/// number of u64 arguments; on failure a negative errno.
fn validate_args(data: *const u64, data_len: usize, fmt: *const u8) -> Result<usize, i64> {
    if data_len % 8 != 0 || data_len > MAX_ARGS * 8 || (data_len != 0 && data.is_null())
        || fmt.is_null()
    {
        return Err(EINVAL);
    }
    let nargs = data_len / 8;
    if nargs > MAX_ARGS {
        return Err(EINVAL);
    }
    Ok(nargs)
}

/// `bpf_trace_vprintk` core: validate and render the whole line into the
/// caller-provided output buffer. Returns the number of bytes that would be
/// printed (NUL excluded), or a negative errno. The C++ side writes the
/// result to stdout; this module performs no I/O.
///
/// # Safety
/// `fmt` must be readable for `fmt_size` bytes and, when non-null, `args` for
/// `data_len` bytes. `out` must be writable for `out_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_vprintk_format(
    out: *mut u8,
    out_cap: usize,
    fmt: *const u8,
    fmt_size: usize,
    args: *const u64,
    data_len: usize,
) -> i64 {
    let nargs = match validate_args(args, data_len, fmt) {
        Ok(n) => n,
        Err(e) => return e,
    };
    let flen = match find_nul(fmt, fmt_size) {
        Some(n) => n,
        None => return EINVAL,
    };
    let mut locals = [0u64; MAX_ARGS];
    for i in 0..nargs {
        locals
            .as_mut_ptr()
            .add(i)
            .write(args.add(i).read());
    }
    let mut buf = OutBuf::new(out, out_cap);
    format_inner(
        &mut buf,
        fmt,
        flen,
        locals.as_mut_ptr(),
        nargs,
        Mode::Vprintk,
        None,
        core::ptr::null_mut(),
        0,
    )
}

/// `bpf_snprintf` core: render into `out_size` with snprintf truncation
/// semantics. Returns the full formatted length including the terminating
/// NUL (also when truncated), or a negative errno. A null `out` is legal only
/// when `out_size == 0`.
///
/// # Safety
/// `fmt` must be readable for `fmt_size` bytes, `args` for `data_len` bytes,
/// and `out` for `out_size` bytes when `out_size` is non-zero.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_snprintf(
    out: *mut u8,
    out_size: usize,
    fmt: *const u8,
    fmt_size: usize,
    args: *const u64,
    data_len: usize,
    reader: StrReader,
) -> i64 {
    if out_size != 0 && out.is_null() {
        return EINVAL;
    }
    let nargs = match validate_args(args, data_len, fmt) {
        Ok(n) => n,
        Err(e) => return e,
    };
    let flen = match find_nul(fmt, fmt_size) {
        Some(n) => n,
        None => return EINVAL,
    };
    let mut locals = [0u64; MAX_ARGS];
    for i in 0..nargs {
        locals
            .as_mut_ptr()
            .add(i)
            .write(args.add(i).read());
    }
    let mut scratch = [0u8; SCRATCH_SIZE];
    let mut buf = OutBuf::new(out, out_size);
    let full = format_inner(
        &mut buf,
        fmt,
        flen,
        locals.as_mut_ptr(),
        nargs,
        Mode::Snprintf,
        Some(reader),
        scratch.as_mut_ptr(),
        scratch.len(),
    );
    if full < 0 {
        return full;
    }
    if out_size != 0 {
        let nul = if (full as usize) < out_size {
            full as usize
        } else {
            out_size - 1
        };
        out.add(nul).write(0);
    }
    full.saturating_add(1)
}

// ===========================================================================
// bpf_strtol (105) / bpf_strtoul (106): kernel kstrtox-style parsing.
// ===========================================================================

const F_STRTOX_SKIP_LEADING_SPACE: u64 = 1 << 2;

/// Parse the NUL-terminated buffer into a u64 magnitude with base-0
/// auto-detection (0x -> 16, leading 0 -> 8, otherwise 10). The whole buffer
/// up to its NUL must be consumed; trailing garbage yields `-EINVAL`,
/// overflow `-ERANGE`.
unsafe fn parse_magnitude(
    buf: *const u8,
    size: usize,
    skip_space: bool,
) -> Result<(u64, bool), i32> {
    if buf.is_null() || size == 0 {
        return Err(EINVAL as i32);
    }
    let flen = match find_nul(buf, size) {
        Some(n) => n,
        None => return Err(EINVAL as i32),
    };
    let mut i = 0usize;
    if skip_space {
        while i < flen && matches!(buf.add(i).read(), b' ' | b'\t' | b'\n' | b'\x0b' | b'\x0c' | b'\r') {
            i += 1;
        }
    }
    let mut negative = false;
    if i < flen {
        match buf.add(i).read() {
            b'+' => i += 1,
            b'-' => {
                negative = true;
                i += 1;
            }
            _ => {}
        }
    }
    let mut base: u8 = 10;
    if i + 1 < flen && buf.add(i).read() == b'0' {
        match buf.add(i + 1).read() {
            b'x' | b'X' => {
                base = 16;
                i += 2;
            }
            b'0'..=b'7' => base = 8,
            _ => base = 8,
        }
    }
    let start = i;
    let mut magnitude: u64 = 0;
    while i < flen {
        let c = buf.add(i).read();
        let digit = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => return Err(EINVAL as i32),
        };
        if digit >= base {
            return Err(EINVAL as i32);
        }
        magnitude = match magnitude
            .checked_mul(base as u64)
            .and_then(|v| v.checked_add(digit as u64))
        {
            Some(v) => v,
            None => return Err(ERANGE as i32),
        };
        i += 1;
    }
    if i == start {
        return Err(EINVAL as i32);
    }
    Ok((magnitude, negative))
}

/// `bpf_strtol`: flags must be zero; the parsed value is returned as a signed
/// long via `out`.
///
/// # Safety
/// `buf` must be readable for `size` bytes and `out` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_strtol(
    buf: *const u8,
    size: usize,
    flags: u64,
    out: *mut i64,
) -> i32 {
    if flags != 0 || out.is_null() {
        return EINVAL as i32;
    }
    let (magnitude, negative) = match parse_magnitude(buf, size, false) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let value = if negative {
        if magnitude > (i64::MAX as u64).saturating_add(1) {
            return ERANGE as i32;
        }
        0i64.wrapping_sub(magnitude as i64)
    } else {
        if magnitude > i64::MAX as u64 {
            return ERANGE as i32;
        }
        magnitude as i64
    };
    out.write(value);
    0
}

/// `bpf_strtoul`: only `BPF_F_STRTOX_SKIP_LEADING_SPACE` is allowed in flags.
///
/// # Safety
/// `buf` must be readable for `size` bytes and `out` must be a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_strtoul(
    buf: *const u8,
    size: usize,
    flags: u64,
    out: *mut u64,
) -> i32 {
    if flags & !F_STRTOX_SKIP_LEADING_SPACE != 0 || out.is_null() {
        return EINVAL as i32;
    }
    let (magnitude, negative) =
        match parse_magnitude(buf, size, flags & F_STRTOX_SKIP_LEADING_SPACE != 0) {
            Ok(v) => v,
            Err(e) => return e,
        };
    // Negative input wraps modulo 2^N exactly like the kernel kstrtoul:
    // "-1" yields ULONG_MAX, so use wrapping negation rather than checked
    // subtraction (which would report a spurious -ERANGE).
    let value = if negative {
        magnitude.wrapping_neg()
    } else {
        magnitude
    };
    out.write(value);
    0
}

// ===========================================================================
// Ring buffer dispatch helpers (helpers 130-133). The shared-memory ring
// itself stays in C++; only the pure flag/fd logic lives here.
// ===========================================================================

/// `bpf_ringbuf_output` accepts exactly BPF_RB_NO_WAKEUP (1) and
/// BPF_RB_FORCE_WAKEUP (2), and never both at once in practice.
#[no_mangle]
pub extern "C" fn bpftime_rs_ringbuf_output_flags_ok(flags: u64) -> bool {
    flags & !(1 | 2) == 0
}

/// Recover the ring-buffer map fd stored in the 32-bit header word
/// immediately before a reserved record. Returns `-EINVAL` on a null record.
///
/// # Safety
/// `data` must point to a record returned by the ring-buffer reserve path.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_record_fd(data: *const u8) -> i64 {
    if data.is_null() {
        return EINVAL;
    }
    (data as *const i32).sub(1).read() as i64
}

// ===========================================================================
// CO-RE dead-branch poison neutralization (bpftime_prog construction pass).
// ===========================================================================

/// ABI-compatible mirror of `struct ebpf_inst` (8 bytes: opcode, the two
/// 4-bit register fields packed into one byte, offset, immediate).
#[repr(C)]
pub struct RsEbpfInst {
    pub code: u8,
    /// Low nibble = dst_reg, high nibble = src_reg.
    pub regs: u8,
    pub off: i16,
    pub imm: i32,
}

const EBPF_LDDW: u8 = 0x18;
const EBPF_CALL: u8 = 0x85;
const EBPF_EXIT: u8 = 0x95;
const BPF_CORE_POISON_IMM: i32 = 0x0bad_2310;

/// Optional per-rewrite notification: invoked with the instruction index of
/// every poison call that gets neutralized, so the C++ owner can keep its
/// existing diagnostic without re-implementing the scan.
pub type PoisonNotify = extern "C" fn(pc: usize);

/// Rewrite every reachable-shape CO-RE poison helper call
/// (`call imm=0xbad2310` with src_reg 0) into an exit, once, before any VM
/// backend or audit sees the stream. LDDW (0x18) pairs are skipped as a unit.
/// Returns the number of instructions rewritten. A null stream or zero
/// count is a no-op returning 0; a null `on_rewrite` simply suppresses the
/// per-instruction notification.
///
/// # Safety
/// `insns` must point to `cnt` consecutive, writable `ebpf_inst` values.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_neutralize_core_poison(
    insns: *mut RsEbpfInst,
    cnt: usize,
    on_rewrite: Option<PoisonNotify>,
) -> usize {
    if insns.is_null() || cnt == 0 {
        return 0;
    }
    let mut rewritten = 0usize;
    let mut i = 0usize;
    while i < cnt {
        let cur = insns.add(i);
        // Field-sized loads only: the common path (a non-call instruction)
        // touches just the opcode byte, matching the C++ scanner's codegen.
        if cur.read().code == EBPF_LDDW {
            // The following slot is the LDDW immediate data, not code.
            i += 1;
        } else if cur.read().code == EBPF_CALL {
            let inst = cur.read();
            if (inst.regs >> 4) == 0 && inst.imm == BPF_CORE_POISON_IMM {
                cur.write(RsEbpfInst {
                    code: EBPF_EXIT,
                    regs: 0,
                    off: 0,
                    imm: 0,
                });
                if let Some(notify) = on_rewrite {
                    notify(i);
                }
                rewritten += 1;
            }
        }
        i += 1;
    }
    rewritten
}
