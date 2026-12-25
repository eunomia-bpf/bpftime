fn check_smaps(maps: &[u8], at: usize) -> super::Result<bool> {
    let (mut target, mut found) = (false, None);
    for line in maps.split(|&c| c == b'\n') {
        found = super::guarded(line, at, &mut target, false)?;
        if found.is_some() {
            break;
        }
    }
    found.ok_or(super::abi::EOPNOTSUPP)
}

#[test]
fn bti_is_local_to_the_target_vma() {
    let maps = b"1000-2000 r-xp 0 00:00 0\nVmFlags: rd ex bt me\n\
                 2000-3000 r-xp 0 00:00 0 bt\nVmFlags: rd ex bti me\n";
    assert_eq!(check_smaps(maps, 0x1ffc), Ok(true));
    assert_eq!(check_smaps(maps, 0x2000), Ok(false));
    assert!(check_smaps(maps, 0x3000).is_err());
    let missing = b"1000-2000 r-xp\n2000-3000 r-xp\nVmFlags: rd ex bt\n";
    assert!(check_smaps(missing, 0x1000).is_err());
    let mut target = true;
    assert_eq!(
        super::guarded(b"VmFlags: rd ex bt", 0x1000, &mut target, true),
        Err(super::abi::ENOSPC)
    );
}

#[test]
fn each_line_handles_eintr_splits_and_long_paths() {
    extern crate std;
    let mut stream = std::vec![0u8; 0];
    let long = std::vec![b'a'; 700];
    stream.extend_from_slice(b"1000-2000 r-xp 0 00:00 0 /");
    stream.extend_from_slice(&long);
    stream.extend_from_slice(b"\nlast-line");
    let (mut pos, mut step) = (0usize, 0usize);
    let mut seen = std::vec::Vec::new();
    super::each_line_read(
        |buf| {
            step += 1;
            if step == 2 {
                return super::abi::EINTR;
            }
            let n = (stream.len() - pos).min(173);
            buf[..n].copy_from_slice(&stream[pos..pos + n]);
            pos += n;
            n as isize
        },
        |line, truncated| {
            seen.push((line.to_vec(), truncated));
            Ok(false)
        },
    )
    .unwrap();
    assert_eq!(seen.len(), 2);
    assert!(seen[0].1 && seen[0].0.len() == 512);
    assert_eq!(
        super::maps::parse_line(&seen[0].0),
        Some((0x1000, 0x2000, 5))
    );
    assert_eq!(seen[1], (b"last-line".to_vec(), false));
}

#[cfg(target_arch = "aarch64")]
#[test]
fn retain_bti_on_attach_and_reclaim() {
    extern crate std;
    use crate::{abi, os, Options, IH_LIVE, IH_QUIESCENT};
    use core::ptr;
    unsafe {
        if os::aux_value(abi::AT_HWCAP2).unwrap() & abi::HWCAP2_BTI == 0 {
            std::eprintln!("BTI unavailable");
            return;
        }
        let page = os::page_size().unwrap();
        let at = os::map(0, page, false).unwrap();
        // BTI c, NOP, RET
        (at as *mut [u32; 3]).write([0xd503245f, 0xd503201f, 0xd65f03c0]);
        let rx = crate::protection(at, page, abi::RX, page).unwrap();
        assert_eq!(os::Vm(true).protect(rx), 0);
        assert!(os::bti(at).unwrap());
        for flags in [IH_LIVE, IH_QUIESCENT] {
            let opts = Options {
                entry: None,
                leave: None,
                replace: None,
                user: ptr::null_mut(),
                flags,
            };
            let mut site = ptr::null_mut();
            assert_eq!(crate::ih_attach(at as _, &opts, &mut site), 0);
            assert!(os::bti(at).unwrap());
            assert_eq!(crate::ih_detach(site), 0);
            assert_eq!(crate::ih_reclaim_quiescent(site), 0);
            assert!(os::bti(at).unwrap());
        }
        os::unmap(at, page);
    }
}

#[cfg(not(miri))]
#[test]
fn attach_across_cow_split_rx_vmas() {
    extern crate std;
    use crate::{abi, os, Options, IH_QUIESCENT};
    use core::ptr;
    use std::io::Write;
    use std::os::fd::AsRawFd;

    unsafe {
        let page = os::page_size().unwrap();
        let mut bytes = std::vec![0u8; page * 2];
        // Place a valid function 8 bytes before the page boundary so its decode
        // window (32B on x86_64, 12B on aarch64) straddles page 0 and page 1.
        let off = page - 8;
        #[cfg(target_arch = "x86_64")]
        let code: &[u8] = &[
            0x48, 0x8d, 0x47, 0x01, 0x90, 0x90, 0x90, 0x90, // lea rax, [rdi+1]; 4x nop
            0xc3, // ret on page 1
        ];
        #[cfg(target_arch = "aarch64")]
        let code: &[u8] = &[
            0x00, 0x04, 0x00, 0x91, // add x0, x0, #1
            0x1f, 0x20, 0x03, 0xd5, // nop
            0xc0, 0x03, 0x5f, 0xd6, // ret on page 1
        ];
        bytes[off..off + code.len()].copy_from_slice(code);

        let path = std::env::temp_dir().join(std::format!(
            "verihook-cow-split-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        file.write_all(&bytes).unwrap();
        file.sync_all().unwrap();
        let _ = std::fs::remove_file(&path);

        // MAP_PRIVATE file-backed RX mapping of 2 pages.
        let base = os::sys(
            os::Sys::Map,
            [0, page * 2, abi::RX, 0x02, file.as_raw_fd() as usize, 0],
        );
        assert!(base >= 0, "file mmap failed: {base}");
        let base = base as usize;

        // Trigger a Linux COW split on page 0 via RWX + write + RX.
        let rw0 = crate::protection(base, page, abi::RWX, page).unwrap();
        let rx0 = crate::protection(base, page, abi::RX, page).unwrap();
        let vm = os::Vm(false);
        assert_eq!(vm.protect(rw0), 0);
        *(base as *mut u8) = 0x00;
        assert_eq!(vm.protect(rx0), 0);

        // Confirm Linux split the mapping into two adjacent r-xp VMAs.
        let mut vmas = 0usize;
        os::each_line(c"/proc/self/maps", |line, _| {
            if let Some((a, z, p)) = os::maps::parse_line(line) {
                if a < base + page * 2 && z > base && p == abi::RX {
                    vmas += 1;
                }
            }
            Ok(false)
        })
        .unwrap();
        assert_eq!(vmas, 2, "expected COW to split 2-page RX mapping");

        let target = base + off;
        let opts = Options {
            entry: None,
            leave: None,
            replace: None,
            user: ptr::null_mut(),
            flags: IH_QUIESCENT,
        };
        let mut site = ptr::null_mut();
        assert_eq!(crate::ih_attach(target as _, &opts, &mut site), 0);
        let call: extern "C" fn(u64) -> u64 = core::mem::transmute(target);
        assert_eq!(call(41), 42);
        assert_eq!(crate::ih_detach(site), 0);
        assert_eq!(crate::ih_reclaim_quiescent(site), 0);
        assert_eq!(call(41), 42);

        // Downgrading page 1 to RO must still fail closed with -EOPNOTSUPP.
        let ro1 = crate::protection(base + page, page, abi::READ, page).unwrap();
        assert_eq!(vm.protect(ro1), 0);
        assert_eq!(
            os::candidates(target, 32, page).unwrap_err(),
            abi::EOPNOTSUPP
        );

        os::unmap(base, page * 2);
    }
}
