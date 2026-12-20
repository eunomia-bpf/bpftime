#![no_std]
#![allow(clippy::missing_safety_doc)]
use core::{
    arch::global_asm,
    cell::UnsafeCell,
    ffi::c_void,
    sync::atomic::{AtomicPtr, AtomicUsize, Ordering},
};
use inline_hook_core as engine;
mod got;
mod linux;
#[cfg(target_arch = "x86_64")]
global_asm!(include_str!("x86_64.S"));
#[cfg(target_arch = "aarch64")]
global_asm!(include_str!("aarch64.S"));
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe extern "C" {
        fn ih_unreachable_panic() -> !;
    }
    unsafe { ih_unreachable_panic() }
}
/// Portable callback view. Registers are observational; only override_value is writable.
#[repr(C)]
pub struct Context {
    pub args: [u64; 8],
    pub retval: u64,
    pub sp: u64,
    pub ip: u64,
    pub flags: u64,
    pub override_value: u64,
    pub overridden: u64,
    pub gpr: [u64; 32],
}
pub type Callback = unsafe extern "C" fn(*mut Context, *mut c_void);
#[repr(C)]
pub struct Options {
    pub entry: Option<Callback>,
    pub leave: Option<Callback>,
    pub replace: Option<Callback>,
    pub user: *mut c_void,
    pub flags: u64,
}
#[repr(C)]
pub struct Site {
    enabled: AtomicUsize,
    active: AtomicUsize,
    target: usize,
    patch: usize,
    code: usize,
    original: usize,
    page: usize,
    consumed: usize,
    entry: Option<Callback>,
    leave: Option<Callback>,
    replace: Option<Callback>,
    user: *mut c_void,
    saved: [u8; 32],
    pac: bool,
    live: bool,
    got_slot: usize,
    hotpatch: bool,
}
#[cfg(target_arch = "x86_64")]
const _: () = assert!(core::mem::offset_of!(Site, original) == 40);
const _: () = assert!(core::mem::size_of::<Tls>() == 1552);
#[repr(C)]
struct Frame {
    site: *mut Site,
    ret: usize,
    sp: usize,
}
#[repr(C)]
struct Tls {
    guard: AtomicUsize,
    depth: AtomicUsize,
    frames: UnsafeCell<[Frame; 64]>,
}
#[link(name = "c")]
unsafe extern "C" {
    fn ih_tls_address() -> *mut Tls;
    fn ih_entry();
    fn ih_return();
    fn ih_override();
}
#[cfg(target_arch = "x86_64")]
#[no_mangle]
static IH_XSAVE_MASK: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
#[cfg(target_arch = "x86_64")]
unsafe fn initialize_vectors() {
    let c = core::arch::x86_64::__cpuid(1);
    let mut mask = 0;
    if c.ecx & (1 << 27) != 0 {
        mask = core::arch::x86_64::_xgetbv(0) as u32 & 0xe7;
    }
    IH_XSAVE_MASK.store(mask, Ordering::Relaxed);
}
const SLOTS: usize = 64;
static SITES: [AtomicPtr<Site>; SLOTS] = [const { AtomicPtr::new(core::ptr::null_mut()) }; SLOTS];
unsafe fn find(handle: *mut Site) -> Result<&'static Site, i32> {
    if handle.is_null() {
        return Err(-22);
    }
    for slot in &SITES {
        if slot.load(Ordering::Acquire) == handle {
            return Ok(&*handle);
        }
    }
    Err(-22)
}
/// Attach-time raw mappings and initial patch require caller-established quiescence.
#[no_mangle]
pub unsafe extern "C" fn ih_attach(
    target: *mut c_void,
    opts: *const Options,
    out: *mut *mut Site,
) -> i32 {
    if target.is_null() || opts.is_null() || out.is_null() {
        return -22;
    }
    *out = core::ptr::null_mut();
    let o = &*opts;
    if o.flags != 1 && o.flags != 2 && !(cfg!(target_arch = "x86_64") && o.flags == 6) {
        return -95;
    }
    for slot in &SITES {
        let p = slot.load(Ordering::Acquire);
        if !p.is_null() && (*p).target == target as usize {
            return -17;
        }
    }
    match prepare(target as usize, o, 0) {
        Ok(site) => {
            let Some(slot) = SITES.iter().find(|s| s.load(Ordering::Acquire).is_null()) else {
                release(site);
                return -28;
            };
            // Cold-plane calls are serialized by the embedding attach manager.
            slot.store(site, Ordering::Release);
            let s = &*site;
            let start = s.patch & !(s.page - 1);
            let end = (s.patch + s.consumed + s.page - 1) & !(s.page - 1);
            let rc = linux::protect(start, end - start, if s.live { 7 } else { 3 });
            if rc < 0 {
                slot.store(core::ptr::null_mut(), Ordering::Release);
                release(site);
                return rc;
            }
            patch(s);
            linux::flush(s.patch, s.patch + s.consumed);
            let rc = linux::protect(start, end - start, 5);
            // If RX restoration fails the handle is retained for caller recovery; no abort.
            *out = site;
            if rc < 0 {
                s.enabled.store(
                    engine::lifecycle::State::Disabled as usize,
                    Ordering::Release,
                );
                return rc;
            }
            s.enabled.store(1, Ordering::Release);
            0
        }
        Err(e) => e,
    }
}
#[no_mangle]
pub unsafe extern "C" fn ih_detach(handle: *mut Site) -> i32 {
    match find(handle) {
        Ok(s) => {
            let next = match engine::lifecycle::decode(s.enabled.load(Ordering::Acquire))
                .and_then(|v| engine::lifecycle::transition(v, engine::lifecycle::Event::Disable))
            {
                Ok(v) => v,
                Err(e) => return e as i32,
            };
            s.enabled.store(next as usize, Ordering::Release);
            0
        }
        Err(e) => e,
    }
}
#[no_mangle]
pub unsafe extern "C" fn ih_enable(handle: *mut Site) -> i32 {
    match find(handle) {
        Ok(s) => {
            let next = match engine::lifecycle::decode(s.enabled.load(Ordering::Acquire))
                .and_then(|v| engine::lifecycle::transition(v, engine::lifecycle::Event::Enable))
            {
                Ok(v) => v,
                Err(e) => return e as i32,
            };
            s.enabled.store(next as usize, Ordering::Release);
            0
        }
        Err(e) => e,
    }
}
/// The caller proves no threads can execute this site, its stubs, or pending returns.
#[no_mangle]
pub unsafe extern "C" fn ih_reclaim_quiescent(handle: *mut Site) -> i32 {
    let s = match find(handle) {
        Ok(s) => s,
        Err(e) => return e,
    };
    if s.enabled.load(Ordering::Acquire) != 2 || s.active.load(Ordering::Acquire) != 0 {
        return -16;
    }
    if engine::lifecycle::transition(
        engine::lifecycle::State::Disabled,
        engine::lifecycle::Event::Reclaim {
            quiescent: true,
            active: s.active.load(Ordering::Acquire),
        },
    )
    .is_err()
    {
        return -16;
    }
    if s.got_slot != 0 {
        let rc = ih_pointer_replace(
            s.got_slot as *mut *mut c_void,
            s.code as *mut c_void,
            s.target as *mut c_void,
        );
        if rc < 0 {
            return rc;
        }
    } else {
        let start = s.patch & !(s.page - 1);
        let end = (s.patch + s.consumed + s.page - 1) & !(s.page - 1);
        let rc = linux::protect(start, end - start, 3);
        if rc < 0 {
            return rc;
        }
        // Volatile byte stores avoid calling a host memcpy whose own page may be patched.
        for i in 0..s.consumed {
            let Some(v) = s.saved.get(i) else {
                return -22;
            };
            core::ptr::write_volatile((s.patch + i) as *mut u8, *v);
        }
        linux::flush(s.patch, s.patch + s.consumed);
        let rc = linux::protect(start, end - start, 5);
        if rc < 0 {
            return rc;
        }
    }
    for slot in &SITES {
        if slot.load(Ordering::Acquire) == handle {
            slot.store(core::ptr::null_mut(), Ordering::Release);
        }
    }
    s.enabled.store(
        engine::lifecycle::State::Reclaimed as usize,
        Ordering::Release,
    );
    release(handle);
    0
}
unsafe fn release(s: *mut Site) {
    let (code, page) = ((*s).code, (*s).page);
    linux::unmap(code, page);
    linux::unmap(s as usize, page);
}
unsafe fn prepare(target: usize, o: &Options, got_slot: usize) -> Result<*mut Site, i32> {
    #[cfg(target_arch = "x86_64")]
    initialize_vectors();
    #[cfg(target_arch = "x86_64")]
    if o.leave.is_some() {
        let mut status = 0usize;
        let rc = linux::syscall(
            158,
            [0x5005, &mut status as *mut usize as usize, 0, 0, 0, 0],
        );
        if rc == 0 && status & 1 != 0 {
            return Err(-95);
        }
        if rc < 0 && rc != -22 && rc != -38 {
            return Err(rc as i32);
        }
    }
    let mut maps = [0u8; 65536];
    let n = linux::maps(&mut maps)?;
    let (mut end, mut perms) = (0, 0);
    for line in maps.get(..n).ok_or(-28)?.split(|c| *c == b'\n') {
        if let Some((a, b, p)) = linux::region(line) {
            if target >= a && target < b {
                end = b;
                perms = p;
                break;
            }
        }
    }
    if perms != 5 || (got_slot == 0 && end - target < 32) {
        return Err(-95);
    }
    // Linux base pages can be 4/16/64 KiB on arm64; derive from AT_PAGESZ.
    let page = page_size()?;
    let code = linux::near(maps.get(..n).ok_or(-28)?, target, page)?;
    let data = match linux::map(0, page, false) {
        Ok(p) => p,
        Err(e) => {
            linux::unmap(code, page);
            return Err(e);
        }
    };
    let s = data as *mut Site;
    core::ptr::write(
        s,
        Site {
            enabled: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            target,
            patch: target,
            code,
            original: code + 128,
            page,
            consumed: 0,
            entry: o.entry,
            leave: o.leave,
            replace: o.replace,
            user: o.user,
            saved: [0; 32],
            pac: false,
            live: o.flags & 2 != 0,
            hotpatch: o.flags == 6,
            got_slot,
        },
    );
    if let Err(e) = if got_slot == 0 {
        synthesize(&mut *s)
    } else {
        got::synthesize(&mut *s)
    } {
        release(s);
        return Err(e);
    }
    #[cfg(target_arch = "x86_64")]
    if let Err(e) = continuation(&mut *s) {
        release(s);
        return Err(e as i32);
    }
    if engine::lifecycle::transition(
        engine::lifecycle::State::Prepared,
        engine::lifecycle::Event::Publish,
    )
    .is_err()
    {
        release(s);
        return Err(-22);
    }
    let rc = linux::protect(code, page, 5);
    if rc < 0 {
        release(s);
        return Err(rc);
    }
    linux::flush(code, code + page);
    Ok(s)
}
unsafe fn aux_value(key: usize) -> Result<usize, i32> {
    // A raw auxv read avoids libc's sysconf and its internal state.
    let fd = linux::syscall(
        linux::NR[3],
        [
            (-100isize) as usize,
            c"/proc/self/auxv".as_ptr() as usize,
            0x80000,
            0,
            0,
            0,
        ],
    );
    let fd = linux::proc_fd(fd)?;
    let mut data = [0usize; 128];
    let r = linux::syscall(
        linux::NR[4],
        [fd as usize, data.as_mut_ptr() as usize, 1024, 0, 0, 0],
    );
    linux::syscall(linux::NR[5], [fd as usize, 0, 0, 0, 0, 0]);
    if r < 0 {
        return Err(r as i32);
    }
    for pair in data.get(..r as usize / 8).ok_or(-28)?.as_chunks::<2>().0 {
        if pair[0] == key {
            return Ok(pair[1]);
        }
    }
    Err(-95)
}
unsafe fn page_size() -> Result<usize, i32> {
    let p = aux_value(6)?;
    if p.is_power_of_two() && p >= 4096 {
        Ok(p)
    } else {
        Err(-95)
    }
}
#[cfg(target_arch = "aarch64")]
unsafe fn sign(mut address: usize, sp: usize) -> usize {
    core::arch::asm!(".arch_extension pauth","pacia {address}, {sp}",address=inout(reg)address,sp=in(reg)sp,options(nostack,preserves_flags));
    address
}
#[cfg(target_arch = "aarch64")]
unsafe fn authenticate(mut address: usize, sp: usize) -> usize {
    core::arch::asm!(".arch_extension pauth","autia {address}, {sp}",address=inout(reg)address,sp=in(reg)sp,options(nostack,preserves_flags));
    address
}
// The dispatcher jumps here before deallocating its red zone. Inline sites
// fall through to the relocated block. GOT sites resume the bound function.
#[cfg(target_arch = "x86_64")]
unsafe fn continuation(s: &mut Site) -> engine::Result<()> {
    let code = core::slice::from_raw_parts_mut(s.code as *mut u8, s.page);
    let prefix = [0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0xa4, 0x24, 136, 0, 0, 0];
    engine::write(code, 116, &prefix)?;
    if s.got_slot != 0 {
        engine::write(code, 128, &[0xff, 0x25, 0, 0, 0, 0])?;
        engine::write(code, 134, &s.target.to_le_bytes())?;
        if engine::window(code, 128, 6)? != [0xff, 0x25, 0, 0, 0, 0]
            || engine::window(code, 134, 8)? != s.target.to_le_bytes()
        {
            return Err(engine::Error::Validation);
        }
    }
    if engine::window(code, 116, 12)? != prefix {
        return Err(engine::Error::Validation);
    }
    s.original = s.code + 116;
    Ok(())
}
#[cfg(target_arch = "x86_64")]
unsafe fn synthesize(s: &mut Site) -> Result<(), i32> {
    use engine::x86;
    let src = core::slice::from_raw_parts(s.target as *const u8, 32);
    if src.starts_with(&[0xf3, 0x0f, 0x1e, 0xfa]) {
        s.patch += 4;
    }
    let input = core::slice::from_raw_parts(s.patch as *const u8, 28);
    if s.hotpatch {
        // The caller owns these bytes; verify they share the target RX mapping.
        let mut maps = [0u8; 65536];
        let n = linux::maps(&mut maps)?;
        if !maps
            .get(..n)
            .ok_or(-28)?
            .split(|c| *c == b'\n')
            .filter_map(linux::region)
            .any(|(a, b, p)| s.target >= a.saturating_add(5) && s.target + 2 <= b && p == 5)
        {
            return Err(-95);
        }
        let before = core::slice::from_raw_parts((s.target - 5) as *const u8, 5);
        engine::hotpatch::validate(before, input, s.target as u64).map_err(|e| e as i32)?;
        if s.patch != s.target {
            return Err(-95);
        }
    }
    if s.live
        && !s.hotpatch
        && (s.patch & 7 != 0 || x86::decode(input).map_err(|e| e as i32)?.len != 8)
    {
        return Err(-95);
    }
    let b = x86::relocate(
        input,
        s.patch as u64,
        (s.original + 4) as u64,
        if s.hotpatch {
            2
        } else if s.live {
            8
        } else {
            5
        },
    )
    .map_err(|e| e as i32)?;
    x86::validate(input, s.patch as u64, (s.original + 4) as u64, &b).map_err(|e| e as i32)?;
    if b.consumed > 32 {
        return Err(-95);
    }
    s.consumed = b.consumed;
    engine::write(
        &mut s.saved,
        0,
        engine::window(input, 0, b.consumed).map_err(|e| e as i32)?,
    )
    .map_err(|e| e as i32)?;
    let code = core::slice::from_raw_parts_mut(s.code as *mut u8, s.page);
    // Reserve red zone without modifying flags, save r11, load immutable site.
    let stub = [
        0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0xa4, 0x24, 0x80, 0xff, 0xff, 0xff, 0x41, 0x53, 0x49,
        0xbb,
    ];
    engine::write(code, 0, &stub).map_err(|e| e as i32)?;
    engine::write(code, 16, &(s as *mut Site as u64).to_le_bytes()).map_err(|e| e as i32)?;
    engine::write(code, 24, &[0xff, 0x25, 0, 0, 0, 0]).map_err(|e| e as i32)?;
    engine::write(code, 30, &(ih_entry as *const () as u64).to_le_bytes()).map_err(|e| e as i32)?;
    engine::write(code, 128, &[0xf3, 0x0f, 0x1e, 0xfa]).map_err(|e| e as i32)?;
    engine::write(code, 132, b.bytes.get(..b.len).ok_or(-28)?).map_err(|e| e as i32)?;
    *code.get_mut(132 + b.len).ok_or(-28)? = 0xe9;
    let d = engine::delta(
        (s.patch + b.consumed) as u64,
        (s.original + 4 + b.len + 5) as u64,
        32,
    )
    .map_err(|e| e as i32)? as i32;
    engine::write(code, 133 + b.len, &d.to_le_bytes()).map_err(|e| e as i32)?;
    engine::delta(s.code as u64, (s.patch + 5) as u64, 32).map_err(|e| e as i32)?;
    // Independently decode the emitted prelude and relocated stream, excluding literals.
    if s.page == 0 || s.code & (s.page - 1) != 0 || code.get(..16) != Some(stub.as_slice()) {
        return Err(-74);
    }
    let mut offset = 0;
    for expected in [4, 8, 2, 10, 6] {
        let i = x86::decode(code.get(offset..30).ok_or(-74)?).map_err(|_| -74)?;
        if i.len != expected {
            return Err(-74);
        }
        offset += i.len;
    }
    if offset != 30
        || code.get(16..24) != Some((s as *mut Site as u64).to_le_bytes().as_slice())
        || code.get(30..38) != Some((ih_entry as *const () as u64).to_le_bytes().as_slice())
    {
        return Err(-74);
    }
    let mut emitted = b.clone();
    engine::write(
        &mut emitted.bytes,
        0,
        engine::window(code, 132, b.len).map_err(|e| e as i32)?,
    )
    .map_err(|e| e as i32)?;
    x86::validate(input, s.patch as u64, (s.original + 4) as u64, &emitted).map_err(|_| -74)?;
    let jump = x86::decode(code.get(132 + b.len..).ok_or(-74)?).map_err(|_| -74)?;
    if jump.len != 5
        || x86::target(
            code.get(132 + b.len..).ok_or(-74)?,
            (s.original + 4 + b.len) as u64,
            jump,
        )
        .map_err(|_| -74)?
            != (s.patch + s.consumed) as u64
    {
        return Err(-74);
    }
    if s.hotpatch {
        s.patch = s.target - 5;
        s.consumed = 7;
        let bytes = core::slice::from_raw_parts(s.patch as *const u8, 7);
        engine::write(&mut s.saved, 0, bytes).map_err(|e| e as i32)?;
        engine::delta(s.code as u64, s.target as u64, 32).map_err(|e| e as i32)?;
    }
    Ok(())
}
#[cfg(target_arch = "x86_64")]
unsafe fn patch(s: &Site) {
    let d = (s.code as i64 - (s.patch + 5) as i64) as i32;
    if s.hotpatch {
        core::ptr::write(s.patch as *mut u8, 0xe9);
        core::ptr::write_unaligned((s.patch + 1) as *mut i32, d);
        core::sync::atomic::fence(Ordering::SeqCst);
        (*(s.target as *const core::sync::atomic::AtomicU16))
            .store(engine::hotpatch::JUMP, Ordering::SeqCst);
        return;
    }
    if s.live {
        let mut bytes = [0x90u8; 8];
        bytes[0] = 0xe9;
        bytes[1..5].copy_from_slice(&d.to_le_bytes());
        (*(s.patch as *const core::sync::atomic::AtomicU64))
            .store(u64::from_le_bytes(bytes), Ordering::SeqCst);
        return;
    }
    core::ptr::write(s.patch as *mut u8, 0xe9);
    core::ptr::write_unaligned((s.patch + 1) as *mut i32, d);
    for i in 5..s.consumed {
        core::ptr::write((s.patch + i) as *mut u8, 0x90);
    }
}
#[cfg(target_arch = "x86_64")]
#[repr(C)]
struct Registers {
    r15: u64,
    r14: u64,
    r13: u64,
    r12: u64,
    r10: u64,
    r9: u64,
    r8: u64,
    rdi: u64,
    rsi: u64,
    rbp: u64,
    rbx: u64,
    rdx: u64,
    rcx: u64,
    rax: u64,
    flags: u64,
    r11: u64,
}
#[cfg(target_arch = "x86_64")]
#[no_mangle]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut Registers) -> usize {
    let sp = r as usize + 256;
    let regs = &mut *r;
    let mut c = Context {
        args: [
            regs.rdi, regs.rsi, regs.rdx, regs.rcx, regs.r8, regs.r9, 0, 0,
        ],
        retval: regs.rax,
        sp: sp as u64,
        ip: 0,
        flags: regs.flags,
        override_value: 0,
        overridden: 0,
        gpr: [
            regs.rax, regs.rbx, regs.rcx, regs.rdx, regs.rsi, regs.rdi, regs.rbp, sp as u64,
            regs.r8, regs.r9, regs.r10, regs.r11, regs.r12, regs.r13, regs.r14, regs.r15, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
    };
    let (dest, value) = dispatch(site, &mut c, sp as *mut usize);
    if let Some(v) = value {
        regs.rax = v;
    }
    dest
}
unsafe fn dispatch(site: *mut Site, c: &mut Context, ret: *mut usize) -> (usize, Option<u64>) {
    let tls = &*ih_tls_address();
    if site.is_null() {
        let depth = tls.depth.load(Ordering::Relaxed);
        // Only stubs installed by a successful push reach this path.
        let f = &*tls.frames.get().cast::<Frame>().add(depth - 1);
        #[allow(unused_mut)]
        let (s, mut destination, sp) = (f.site, f.ret, f.sp);
        let s = &*s;
        c.ip = s.target as u64;
        c.sp = sp as u64;
        #[cfg(target_arch = "aarch64")]
        if s.pac {
            destination = authenticate(destination, sp);
        }
        invoke(s, s.leave, c, tls);
        engine::return_stack::release(&tls.depth);
        s.active.fetch_sub(1, Ordering::Release);
        return (destination, None);
    }
    let s = &*site;
    if s.enabled.load(Ordering::Acquire) != 1 {
        return (s.original, None);
    }
    s.active.fetch_add(1, Ordering::Relaxed);
    c.ip = s.target as u64;
    let entry_sp = c.sp as usize;
    invoke(s, s.entry, c, tls);
    invoke(s, s.replace, c, tls);
    if c.overridden != 0 {
        s.active.fetch_sub(1, Ordering::Release);
        return (ih_override as *const () as usize, Some(c.override_value));
    }
    if s.leave.is_some() && tls.guard.load(Ordering::Relaxed) == 0 {
        if let Some(d) = engine::return_stack::reserve(&tls.depth) {
            let frame = tls.frames.get().cast::<Frame>().add(d);
            core::ptr::write(
                frame,
                Frame {
                    site,
                    ret: *ret,
                    sp: entry_sp,
                },
            );
            #[allow(unused_mut)]
            let mut stub = ih_return as *const () as usize;
            #[cfg(target_arch = "aarch64")]
            if s.pac {
                stub = sign(stub, entry_sp);
            }
            *ret = stub;
            return (s.original, None);
        }
    }
    s.active.fetch_sub(1, Ordering::Release);
    (s.original, None)
}
unsafe fn invoke(s: &Site, callback: Option<Callback>, c: &mut Context, tls: &Tls) {
    if let Some(cb) = callback {
        if tls.guard.swap(1, Ordering::Relaxed) != 0 {
            return;
        }
        cb(c, s.user);
        tls.guard.store(0, Ordering::Relaxed);
    }
}
#[cfg(target_arch = "aarch64")]
unsafe fn synthesize(s: &mut Site) -> Result<(), i32> {
    use engine::aarch64 as a;
    if s.target & 3 != 0 {
        return Err(-22);
    }
    let (skip, signed) = a::landing(*(s.target as *const [u32; 3])).map_err(|e| e as i32)?;
    let p = s.target + 4 * skip;
    s.pac = signed;
    // PACIASP is a hint on CPUs without PAC; authenticate/sign only when PACA is present.
    if s.pac {
        s.pac = aux_value(16)? & (1 << 30) != 0;
    }
    s.patch = p;
    s.consumed = 4;
    s.original = s.code + 64;
    let old = *(p as *const u32);
    // ARM concurrent instruction replacement permits direct branches and NOPs.
    // Other instructions continue to require the quiescent contract.
    if s.live && old != 0xd503201f && old & 0xfc000000 != 0x14000000 {
        return Err(-95);
    }
    // A branch into the overwritten word must target the relocated instruction.
    let self_branch = a::target(old, p as u64) == Some(p as u64)
        && (old & 0x7c000000 == 0x14000000
            || old & 0xff000000 == 0x54000000
            || old & 0x7e000000 == 0x34000000
            || old & 0x7e000000 == 0x36000000);
    if old & 0x3b000000 == 0x18000000 {
        let t = a::target(old, p as u64).ok_or(-95)?;
        if t.saturating_add(16) > p as u64 && t < (p + 4) as u64 {
            return Err(-95);
        }
    }
    let new = if self_branch {
        old
    } else {
        a::relocate(old, p as u64, (s.code + 128) as u64).map_err(|e| e as i32)?
    };
    if !self_branch {
        a::validate(old, new, p as u64, (s.code + 128) as u64).map_err(|e| e as i32)?;
    }
    s.saved[..4].copy_from_slice(&old.to_le_bytes());
    let words = core::slice::from_raw_parts_mut(s.code as *mut u32, 34);
    words[..8].copy_from_slice(&[
        0xd50324df, 0xd10083ff, 0xa90047f0, 0xf9000bfe, 0x58000090, 0x580000b1, 0xd61f0220,
        0xd503201f,
    ]);
    core::ptr::write((s.code + 32) as *mut u64, s as *mut Site as u64);
    core::ptr::write((s.code + 40) as *mut u64, ih_entry as *const () as u64);
    words[16..20].copy_from_slice(&[
        0xd50324df,
        0xa94047f0,
        0x910083ff,
        a::branch((s.code + 76) as u64, (s.code + 128) as u64).map_err(|e| e as i32)?,
    ]);
    words[32] = new;
    words[33] = a::branch((s.code + 132) as u64, (p + 4) as u64).map_err(|e| e as i32)?;
    a::branch(p as u64, s.code as u64).map_err(|e| e as i32)?;
    if s.page == 0
        || s.code & (s.page - 1) != 0
        || words[..8]
            != [
                0xd50324df, 0xd10083ff, 0xa90047f0, 0xf9000bfe, 0x58000090, 0x580000b1, 0xd61f0220,
                0xd503201f,
            ]
        || words[16..19] != [0xd50324df, 0xa94047f0, 0x910083ff]
        || *((s.code + 32) as *const u64) != s as *mut Site as u64
        || *((s.code + 40) as *const u64) != ih_entry as *const () as u64
        || a::target(words[4], (s.code + 16) as u64) != Some((s.code + 32) as u64)
        || a::target(words[5], (s.code + 20) as u64) != Some((s.code + 40) as u64)
        || a::target(words[19], (s.code + 76) as u64) != Some((s.code + 128) as u64)
        || a::target(words[33], (s.code + 132) as u64) != Some((p + 4) as u64)
    {
        return Err(-74);
    }
    if !self_branch {
        a::validate(old, words[32], p as u64, (s.code + 128) as u64).map_err(|_| -74)?;
    }
    Ok(())
}
#[cfg(target_arch = "aarch64")]
unsafe fn patch(s: &Site) {
    // Bounds were validated during synthesis; the aligned store is indivisible.
    let d = ((s.code as i64 - s.patch as i64) >> 2) as u32;
    (*(s.patch as *const core::sync::atomic::AtomicU32))
        .store(0x14000000 | (d & 0x03ffffff), Ordering::SeqCst);
}
#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct Registers {
    x: [u64; 31],
    flags: u64,
}
#[cfg(target_arch = "aarch64")]
#[no_mangle]
unsafe extern "C" fn ih_dispatch(site: *mut Site, r: *mut Registers) -> usize {
    let sp = r as usize + 800;
    let regs = &mut *r;
    let mut storage = core::mem::MaybeUninit::<Context>::uninit();
    let words = storage.as_mut_ptr().cast::<u64>();
    // Volatile initialization cannot become a call to an intercepted host memset.
    for i in 0..core::mem::size_of::<Context>() / 8 {
        core::ptr::write_volatile(words.add(i), 0);
    }
    let c = storage.assume_init_mut();
    for i in 0..8 {
        core::ptr::write_volatile(c.args.as_mut_ptr().add(i), regs.x[i]);
    }
    c.retval = regs.x[0];
    c.sp = sp as u64;
    c.flags = regs.flags;
    // Keep snapshots independent of host memcpy, which may itself be hooked.
    for i in 0..31 {
        core::ptr::write_volatile(c.gpr.as_mut_ptr().add(i), regs.x[i]);
    }
    c.gpr[16] = *((sp - 32) as *const u64);
    c.gpr[17] = *((sp - 24) as *const u64);
    c.gpr[31] = sp as u64;
    let (dest, value) = dispatch(site, c, &mut regs.x[30] as *mut u64 as *mut usize);
    if let Some(v) = value {
        regs.x[0] = v;
        if (*site).pac {
            regs.x[30] = authenticate(regs.x[30] as usize, sp) as u64;
        }
    }
    if site.is_null() {
        regs.x[30] = dest as u64;
        ih_override as *const () as usize
    } else {
        dest
    }
}

/// Cold-plane pointer substitution for an embedding-resolved GOT/data slot.
/// Replacement and original functions are owned by the embedding application.
#[no_mangle]
pub unsafe extern "C" fn ih_pointer_replace(
    slot: *mut *mut c_void,
    expected: *mut c_void,
    replacement: *mut c_void,
) -> i32 {
    if slot.is_null() || !(slot as usize).is_multiple_of(core::mem::align_of::<AtomicPtr<c_void>>())
    {
        return -22;
    }
    let mut maps = [0u8; 65536];
    let n = match linux::maps(&mut maps) {
        Ok(n) => n,
        Err(e) => return e,
    };
    let mut permissions = 0;
    for line in match maps.get(..n) {
        Some(b) => b,
        None => return -28,
    }
    .split(|b| *b == b'\n')
    {
        if let Some((a, b, p)) = linux::region(line) {
            if slot as usize >= a
                && (slot as usize)
                    .checked_add(core::mem::size_of::<usize>())
                    .is_some_and(|end| end <= b)
            {
                permissions = p;
                break;
            }
        }
    }
    // Code pages are not pointer tables. Keep execution permissions unchanged.
    if permissions != 1 && permissions != 3 {
        return -95;
    }
    let pointer = &*slot.cast::<AtomicPtr<c_void>>();
    if pointer.load(Ordering::Acquire) != expected {
        return -17;
    }
    let page = match page_size() {
        Ok(p) => p,
        Err(e) => return e,
    };
    let start = slot as usize & !(page - 1);
    if permissions == 1 {
        let rc = linux::protect(start, page, 3);
        if rc < 0 {
            return rc;
        }
    }
    let changed = pointer
        .compare_exchange(expected, replacement, Ordering::SeqCst, Ordering::Acquire)
        .is_ok();
    if permissions == 1 {
        let rc = linux::protect(start, page, 1);
        if rc < 0 {
            return rc;
        }
    }
    if changed {
        0
    } else {
        -17
    }
}
