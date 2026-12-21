// SPDX-License-Identifier: MIT
use super::{elf::Object, patch::Helpers, Ptr};
use core::{ptr, slice};

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

pub struct Image(*mut u8, usize, pub u64);
const VENEER: usize = if cfg!(target_arch = "riscv64") {
    24
} else {
    16
};

impl Image {
    unsafe fn writable(len: usize) -> Option<Self> {
        if !cfg!(target_os = "linux") || len == 0 || len > isize::MAX as usize {
            return None;
        }
        let p = mmap(ptr::null_mut(), len, 3, 0x22, -1, 0); // RW, private anonymous
        (!p.is_null() && p as isize != -1).then(|| Self(p, len, 0))
    }
}
impl Drop for Image {
    fn drop(&mut self) {
        unsafe {
            munmap(self.0, self.1);
        }
    }
}

pub type Entry = unsafe extern "C" fn(Ptr, usize) -> u64;

pub unsafe fn load(src: *const u8, len: usize, helpers: &Helpers) -> Option<(Image, Entry)> {
    if src.is_null() {
        return None;
    }
    // Never re-read shared bytes after checking their structure.
    let copy = Image::writable(len)?;
    ptr::copy_nonoverlapping(src, copy.0, len);
    let obj = Object::parse(slice::from_raw_parts(copy.0, len))?;
    let mut next = obj.text.len().checked_add(7)? & !7;
    let mut size = next;
    obj.relocate(|_, _, branch| {
        if branch {
            size = size.checked_add(VENEER)?;
        }
        Some(())
    })?;
    let mut image = Image::writable(size)?;
    ptr::copy_nonoverlapping(obj.text.as_ptr(), image.0, obj.text.len());
    let bytes = slice::from_raw_parts_mut(image.0, size);
    let offset = obj.relocate(|off, id, branch| {
        let addr = match id {
            Some(id) => {
                let (slot, addr) = helpers.target(id)?;
                image.2 |= 1 << slot;
                addr
            }
            None => {
                image.2 |= 1 << 63;
                helpers.lddw.val? as usize
            }
        };
        if branch && cfg!(target_arch = "riscv64") {
            let delta = next.checked_sub(off)?;
            if delta >= 0x7fff_f800 {
                return None;
            }
            let pair = bytes.get_mut(off..)?.first_chunk_mut::<8>()?;
            let high = ((delta as u64 + 0x800) & !0xfff) | ((delta as u64 & 0xfff) << 52);
            *pair = (u64::from_le_bytes(*pair) | high).to_le_bytes();
            // auipc t0,0; ld t0,16(t0); jr t0; nop; destination
            *bytes.get_mut(next..)?.first_chunk_mut::<8>()? =
                0x0102_b283_0000_0297u64.to_le_bytes();
            *bytes.get_mut(next + 8..)?.first_chunk_mut::<8>()? =
                0x0000_0013_0002_8067u64.to_le_bytes();
            *bytes.get_mut(next + 16..)?.first_chunk_mut::<8>()? = (addr as u64).to_le_bytes();
            next += VENEER;
        } else if branch {
            // AArch64 B/BL has a 26-bit word displacement. Keep an absolute
            // branch veneer beside the code, even for distant helpers.
            let insn = bytes.get_mut(off..)?.first_chunk_mut::<4>()?;
            let op = u32::from_le_bytes(*insn);
            let delta = next.checked_sub(off)?;
            if delta >= 1 << 27 {
                return None;
            }
            *insn = (op | (delta >> 2) as u32).to_le_bytes();
            *bytes.get_mut(next..)?.first_chunk_mut::<8>()? = 0xd61f0200_58000050u64.to_le_bytes();
            *bytes.get_mut(next + 8..)?.first_chunk_mut::<8>()? = (addr as u64).to_le_bytes();
            next += 16;
        } else {
            *bytes.get_mut(off..)?.first_chunk_mut::<8>()? = (addr as u64).to_le_bytes();
        }
        Some(())
    })?;
    #[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
    {
        unsafe extern "C" {
            fn __clear_cache(start: *mut u8, end: *mut u8);
        }
        __clear_cache(image.0, image.0.add(size));
    }
    // Publish the entry only after removing write access (PROT_READ | PROT_EXEC).
    if mprotect(image.0, size, 5) != 0 {
        return None;
    }
    let entry = core::mem::transmute::<*mut u8, Entry>(image.0.add(offset));
    Some((image, entry))
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[test]
fn load_text_and_large_text() {
    // ELF64 with one string table shared by sections and symbols.
    let mut elf = [0u8; 240 + 6 * 64];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    elf[16..21].copy_from_slice(&[1, 0, 62, 0, 1]);
    (elf[40], elf[52]) = (240, 64);
    elf[58..64].copy_from_slice(&[64, 0, 6, 0, 1, 0]);
    let names = b"\0.rela.text\0.rela.ltext\0bpf_main\0_bpf_helper_ext_0014\0";
    elf[176..176 + names.len()].copy_from_slice(names);
    // Section 0 is null. All fields except flags fit in their low byte.
    let sections = [
        // name, type, flags, offset, size, link, info, entry size
        (0, 3, 0u32, 176, names.len() as u8, 0, 0, 0),
        (6, 1, 6, 64, 0, 0, 0, 0),             // .text
        (17, 1, 0x1000_0006, 64, 12, 0, 0, 0), // .ltext
        (0, 2, 0, 80, 72, 1, 1, 24),           // symbols
        (12, 4, 0x40, 152, 24, 4, 3, 24),      // .rela.ltext
    ];
    for (s, (name, kind, flags, off, size, link, info, stride)) in elf[240 + 64..]
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(sections)
    {
        s[8..12].copy_from_slice(&flags.to_le_bytes());
        (s[0], s[4], s[24], s[32], s[40], s[44], s[56]) =
            (name, kind, off, size, link, info, stride);
    }
    // bpf_main, helper 14, and R_X86_64_64 for the movabs immediate.
    (elf[104], elf[108], elf[110], elf[120]) = (24, 0x12, 3, 12);
    (elf[128], elf[132]) = (33, 0x10);
    (elf[152], elf[160], elf[164]) = (2, 1, 2);
    elf[64..66].copy_from_slice(&[0x48, 0xb8]); // movabs $helper, %rax
    elf[74..76].copy_from_slice(&[0xff, 0xe0]); // jmp *%rax

    extern "C" fn helper(_: Ptr, n: usize) -> u64 {
        n as u64 + 1
    }
    let mut helpers = Helpers::new();
    helpers.register(14);
    helpers.targets[0] = helper as *const () as usize;
    let run = |bytes: &[u8]| unsafe {
        let (_image, entry) = load(bytes.as_ptr(), bytes.len(), &helpers)?;
        Some(entry(ptr::null_mut(), 41))
    };
    assert_eq!(run(&elf), Some(42));
    const TEXT_SIZE: usize = 240 + 2 * 64 + 32;
    const RELA: usize = 240 + 5 * 64;
    // Two code sections, wrong relocation name, wrong target, wrong bpf_main section.
    for (field, value) in [(TEXT_SIZE, 12), (RELA, 1), (RELA + 44, 2), (110, 2)] {
        let mut bad = elf;
        bad[field] = value;
        assert!(Object::parse(&bad).is_none());
    }
    // Even a correctly named .rela.text must not target the empty section.
    (elf[RELA], elf[RELA + 44]) = (1, 2);
    assert!(Object::parse(&elf).is_none());
    (elf[TEXT_SIZE], elf[TEXT_SIZE + 64], elf[110]) = (12, 0, 2);
    assert_eq!(run(&elf), Some(42));
}
