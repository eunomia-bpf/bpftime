#[test]
fn bti_is_local_to_the_target_vma() {
    let maps = b"1000-2000 r-xp 0 00:00 0\nVmFlags: rd ex bt me\n\
                 2000-3000 r-xp 0 00:00 0 bt\nVmFlags: rd ex bti me\n";
    assert_eq!(super::guarded(maps, 0x1ffc), Ok(true));
    assert_eq!(super::guarded(maps, 0x2000), Ok(false));
    assert!(super::guarded(maps, 0x3000).is_err());
    let missing = b"1000-2000 r-xp\n2000-3000 r-xp\nVmFlags: rd ex bt\n";
    assert!(super::guarded(missing, 0x1000).is_err());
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
