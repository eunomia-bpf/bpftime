#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#![allow(unsafe_code)]
use crate::{ffi::hook::arg, hooks::imp::Node};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use verihook::{Context, Handler, Hook, HookConfig, IH_LIVE};

#[derive(Clone, Copy)]
#[repr(C)]
struct Dim {
    x: u32,
    y: u32,
    z: u32,
}

#[inline(never)]
extern "C" fn fake_launch(
    func: usize,
    grid: Dim,
    block: Dim,
    args: usize,
    shared: usize,
    stream: usize,
) -> i32 {
    std::hint::black_box(
        (func
            + grid.x as usize
            + grid.y as usize
            + grid.z as usize
            + block.x as usize
            + block.y as usize
            + block.z as usize
            + args
            + shared
            + stream) as i32,
    )
}

#[inline(never)]
extern "C" fn fake_driver(
    f: usize,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    sh: u32,
    st: usize,
    a: usize,
    ex: usize,
) -> i32 {
    std::hint::black_box(
        (f + gx as usize
            + gy as usize
            + gz as usize
            + bx as usize
            + by as usize
            + bz as usize
            + sh as usize
            + st
            + a
            + ex) as i32,
    )
}

#[inline(never)]
extern "C" fn fake_graph(out: usize, g: usize, deps: usize, n: usize, p: *const Node<1>) -> i32 {
    std::hint::black_box((out + g + deps + n + unsafe { (*p).func }) as i32)
}

#[test]
fn verihook_unpacks_launch_driver_and_reentrant_graph() {
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    struct LaunchCheck;
    impl Handler<()> for LaunchCheck {
        fn on_entry(c: &mut Context, _: &'static ()) {
            let (g0, b0) = (arg(c, 1) as u64, arg(c, 3) as u64);
            let got = (
                arg(c, 0),
                g0 as u32,
                (g0 >> 32) as u32,
                arg(c, 2) as u32,
                b0 as u32,
                (b0 >> 32) as u32,
                arg(c, 4) as u32,
                arg(c, 5),
                arg(c, 6),
                arg(c, 7),
            );
            assert_eq!(got, (11, 2, 3, 4, 5, 6, 7, 88, 99, 123));
            SEEN.fetch_add(1, Relaxed);
        }
    }
    struct DriverCheck;
    impl Handler<()> for DriverCheck {
        fn on_entry(c: &mut Context, _: &'static ()) {
            let a = |i| arg(c, i);
            let d = [
                a(1) as u32,
                a(2) as u32,
                a(3) as u32,
                a(4) as u32,
                a(5) as u32,
                a(6) as u32,
                a(7) as u32,
            ];
            assert_eq!(
                (a(0), d, a(8), a(9), a(10)),
                (10, [1, 2, 3, 4, 5, 6, 7], 80, 90, 100)
            );
            let orig: extern "C" fn(
                usize,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                usize,
                usize,
                usize,
            ) -> i32 = unsafe { std::mem::transmute(c.ip as usize) };
            let rc = orig(
                20,
                d[0],
                d[1],
                d[2],
                d[3],
                d[4],
                d[5],
                d[6],
                a(8),
                a(9),
                a(10),
            );
            c.set_override(rc as u64);
            SEEN.fetch_add(1, Relaxed);
        }
    }
    struct GraphCheck;
    impl Handler<()> for GraphCheck {
        fn on_entry(c: &mut Context, _: &'static ()) {
            let mut node = unsafe { *(arg(c, 4) as *const Node<1>) };
            node.func = 700;
            let orig: extern "C" fn(usize, usize, usize, usize, *const Node<1>) -> i32 =
                unsafe { std::mem::transmute(c.ip as usize) };
            let rc = orig(arg(c, 0), arg(c, 1), arg(c, 2), arg(c, 3), &node);
            c.set_override(rc as u64);
            SEEN.fetch_add(1, Relaxed);
        }
    }
    let cfg = HookConfig {
        entry: true,
        leave: false,
        replace: false,
        flags: IH_LIVE,
    };
    let h1 = unsafe { Hook::<LaunchCheck>::attach(fake_launch as *const () as usize, &(), cfg) }
        .ok()
        .expect("attach launch");
    let h2 = unsafe { Hook::<DriverCheck>::attach(fake_driver as *const () as usize, &(), cfg) }
        .ok()
        .expect("attach driver");
    let h3 = unsafe { Hook::<GraphCheck>::attach(fake_graph as *const () as usize, &(), cfg) }
        .ok()
        .expect("attach graph");
    assert_eq!(
        fake_launch(
            11,
            Dim { x: 2, y: 3, z: 4 },
            Dim { x: 5, y: 6, z: 7 },
            88,
            99,
            123
        ),
        348
    );
    assert_eq!(fake_driver(10, 1, 2, 3, 4, 5, 6, 7, 80, 90, 100), 318);
    let node = Node {
        func: 50,
        dims: [0; 7],
        params: 0,
        extra: 0,
        kern: [0],
        ctx: [0],
    };
    assert_eq!(fake_graph(1, 2, 3, 4, &node), 710);
    assert_eq!(SEEN.load(Relaxed), 3);
    assert!(h1.detach().is_ok() && unsafe { h1.reclaim_quiescent() }.is_ok());
    assert!(h2.detach().is_ok() && unsafe { h2.reclaim_quiescent() }.is_ok());
    assert!(h3.detach().is_ok() && unsafe { h3.reclaim_quiescent() }.is_ok());
}
