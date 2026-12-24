// SPDX-License-Identifier: MIT
#![allow(unsafe_code)]
use super::{check, elf::Object, Jit, Ptr, Vm};
use core::ptr::{self, NonNull};

unsafe extern "C" {
    fn mmap(addr: Ptr, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
        -> Option<NonNull<u8>>;
    fn mprotect(addr: NonNull<u8>, len: usize, prot: i32) -> i32;
    fn munmap(addr: NonNull<u8>, len: usize) -> i32;
    #[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
    fn __clear_cache(start: NonNull<u8>, end: NonNull<u8>);
}

pub struct Image(NonNull<[u8]>, pub u64);
const RISCV: bool = cfg!(target_arch = "riscv64");
const VENEER: usize = if RISCV { 24 } else { 16 };

fn writable(len: usize) -> Option<Image> {
    check(cfg!(target_os = "linux") && (1..=isize::MAX as usize).contains(&len))?;
    let p = unsafe { mmap(ptr::null_mut(), len, 3, 0x22, -1, 0) }?; // RW, private anonymous
    check(p.as_ptr() as isize != -1)?;
    Some(Image(NonNull::slice_from_raw_parts(p, len), 0))
}

impl Drop for Image {
    fn drop(&mut self) {
        unsafe { munmap(self.0.cast(), self.0.len()) };
    }
}

pub type Entry = unsafe extern "C" fn(Ptr, usize) -> u64;

fn at<const N: usize>(bytes: &mut [u8], offset: usize) -> Option<&mut [u8; N]> {
    bytes.get_mut(offset..)?.first_chunk_mut()
}

impl Vm {
    /// The input may be shared. It must remain readable through the private copy.
    pub unsafe fn load_aot_object(&mut self, src: *const u8, len: usize) -> Jit {
        // Invalidate the entry on failure, but keep the old mapping alive through the copy.
        let _previous = self.image.take();
        check(!src.is_null() && len >= 64)?;
        // Never re-read shared bytes after checking their structure.
        let copy = writable(len)?;
        unsafe { ptr::copy_nonoverlapping(src, copy.0.cast().as_ptr(), len) };
        let obj = Object::parse(unsafe { copy.0.as_ref() })?;

        let mut next = obj.text.len().checked_next_multiple_of(8)?;
        let mut size = next;
        // x86-64 uses only absolute operands, so relocation needs just one pass.
        if !cfg!(target_arch = "x86_64") {
            obj.relocate(|_, _, branch| {
                size = size.checked_add(if branch { VENEER } else { 0 })?;
                Some(())
            })?;
        }
        let mut image = writable(size)?;
        // Only this private mapping is writable, and only until publication.
        let bytes = unsafe { image.0.as_mut() };
        bytes.get_mut(..obj.text.len())?.copy_from_slice(obj.text);
        let offset = obj.relocate(|off, id, branch| {
            let (slot, addr) = self.helpers.target(id)?;
            image.1 |= 1 << slot;
            let dest = if branch {
                let delta = next.checked_sub(off)?;
                if RISCV {
                    check(delta < 0x7fff_f800)?;
                    // auipc t0,0; ld t0,16(t0); jr t0; nop; destination
                    *at(bytes, next)? = 0x0102_b283_0000_0297u64.to_le_bytes();
                    *at(bytes, next + 8)? = 0x0000_0013_0002_8067u64.to_le_bytes();
                    let pair = at(bytes, off)?;
                    let imm = ((delta as u64 + 0x800) & !0xfff) | ((delta as u64) << 52);
                    *pair = (u64::from_le_bytes(*pair) | imm).to_le_bytes();
                } else {
                    // AArch64 B/BL has a 26-bit word displacement.
                    check(delta < 1 << 27)?;
                    *at(bytes, next)? = 0xd61f0200_58000050u64.to_le_bytes();
                    let insn = at(bytes, off)?;
                    *insn = (u32::from_le_bytes(*insn) | (delta >> 2) as u32).to_le_bytes();
                }
                next += VENEER;
                next - 8
            } else {
                off
            };
            *at(bytes, dest)? = (addr as u64).to_le_bytes();
            Some(())
        })?;
        let start = image.0.cast::<u8>();
        #[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
        unsafe {
            __clear_cache(start, start.add(size))
        };
        // Publish the entry only after removing write access (PROT_READ | PROT_EXEC).
        check(unsafe { mprotect(start, size, 5) } == 0)?;
        let entry = unsafe { core::mem::transmute::<NonNull<u8>, Entry>(start.add(offset)) };
        self.image = Some((image, entry));
        Some(entry)
    }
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
    let run = |bytes: &[u8]| {
        super::with_vm(|vm| unsafe {
            assert_eq!(vm.register(14, c"helper", helper as Ptr), 0);
            let entry = vm.load_aot_object(bytes.as_ptr(), bytes.len());
            assert_eq!(entry.map(|f| f(ptr::null_mut(), 41)), Some(42));
            assert!(vm.load_aot_object(bytes.as_ptr(), 1).is_none());
            assert!(vm.image.is_none());
        });
    };
    run(&elf);
    const TEXT_SIZE: usize = 240 + 2 * 64 + 32;
    const RELA: usize = 240 + 5 * 64;
    // Truncated table, bad stride, duplicate text, and out-of-range section indices.
    assert!(Object::parse(&elf[..elf.len() - 1]).is_none());
    for (field, value) in [
        (TEXT_SIZE, 12),
        (RELA, 1),
        (RELA + 44, 2),
        (110, 2),
        (58, 8),
        (RELA + 44, 6),
        (RELA + 40, 6),
        (134, 6),
    ] {
        let mut bad = elf;
        bad[field] = value;
        assert!(Object::parse(&bad).is_none(), "field {field}");
    }
    // Even a correctly named .rela.text must not target the empty section.
    (elf[RELA], elf[RELA + 44]) = (1, 2);
    assert!(Object::parse(&elf).is_none());
    (elf[TEXT_SIZE], elf[TEXT_SIZE + 64], elf[110]) = (12, 0, 2);
    run(&elf);
}
