// SPDX-License-Identifier: MIT
use super::*;

static DATA: u64 = 0x1234;
#[unsafe(naked)]
extern "C" fn auipc(_: u64, _: u64) -> u64 {
    core::arch::naked_asm!(
        "2: auipc a0, %pcrel_hi({data})", "addi a0,a0,%pcrel_lo(2b)", "ret", data = sym DATA
    );
}

macro_rules! target {
    ($name:ident, $body:literal) => {
        #[unsafe(naked)]
        extern "C" fn $name(_: u64, _: u64) -> u64 {
            core::arch::naked_asm!(
                ".option push",
                ".option rvc",
                ".balign 4",
                $body,
                ".option pop"
            );
        }
    };
}
target!(
    jal,
    ".option norvc; jal x0,2f; li a0,0; ret; 2: addi a0,a0,42; ret"
);
target!(
    beqz,
    ".option norvc; beq a0,x0,2f; li a0,1; ret; 2: li a0,2; ret"
);
target!(
    bge,
    ".option norvc; bge a0,a1,2f; li a0,1; ret; 2: li a0,2; ret"
);
target!(cj, "c.j 2f; li a0,0; ret; 2: addi a0,a0,7; ret");
target!(cbnez, "c.bnez a0,2f; li a0,1; ret; 2: li a0,2; ret");
target!(cjr, "c.jr a1");
target!(jalr, ".option norvc; jalr x0,0(a1)");
target!(ebreak, ".option norvc; ebreak; ret");
target!(cebreak, "c.ebreak; ret");
target!(
    branch,
    "c.nop; .option norvc; beq a0,x0,2f; li a0,1; ret; 2: li a0,2; ret"
);
target!(inc, "c.nop; .option norvc; addi a0,a0,1; ret");
target!(helper, "addi a0,a0,1000; ret");

#[test]
fn emulation() {
    let _guard = REGISTRY.lock().unwrap();
    HITS.store(0, Relaxed);
    let mut hits = 0;
    let mut probe = |f: extern "C" fn(u64, u64) -> u64, cases: &[(u64, u64, u64)]| {
        arm(f as usize, ENTRY, count);
        for &(a, b, want) in cases {
            assert_eq!(f(a, b), want);
            hits += 1;
            assert_eq!(HITS.load(Relaxed), hits);
        }
    };
    probe(auipc, &[(0, 0, &raw const DATA as u64)]);
    probe(jal, &[(8, 0, 50)]);
    probe(beqz, &[(0, 0, 2), (9, 0, 1)]);
    probe(bge, &[(5, 5, 2), (4, 5, 1), (u64::MAX, 5, 1)]);
    probe(cj, &[(1, 0, 8)]);
    probe(cbnez, &[(0, 0, 1), (3, 0, 2)]);
    let to = helper as *const () as u64;
    arm(cjr as *const () as usize, ENTRY, count);
    arm(cjr as *const () as usize, RETURN, |r| {
        if arch::retval(r) == 1005 {
            count(r)
        } else {
            -1
        }
    });
    assert_eq!(cjr(5, to), 1005);
    assert_eq!(HITS.load(Relaxed), 12);
    arm(jalr as *const () as usize, ENTRY, count);
    assert_eq!(jalr(6, to), 1006);
    assert_eq!(HITS.load(Relaxed), 13);
    for f in [auipc, jal, beqz, bge, cj, cbnez, cjr, jalr] {
        detach(f as usize, 0);
    }
    for p in [
        0,
        ebreak as *const () as usize,
        cebreak as *const () as usize,
    ] {
        assert!(!unsafe { bpftime_trap_valid(p) });
    }
    assert!(unsafe { bpftime_trap_valid(to as usize) });
}

fn split(f: extern "C" fn(u64, u64) -> u64) -> usize {
    let p = f as usize + 2;
    assert_eq!(p % 4, 2);
    assert_eq!(unsafe { *(p as *const u8) } & 3, 3);
    assert!(unsafe { bpftime_trap_valid(p) });
    p
}

#[test]
fn split_branch() {
    let _guard = REGISTRY.lock().unwrap();
    let p = split(branch);
    let before = bpftime_trap_count(0);
    HITS.store(0, Relaxed);
    arm(p, ENTRY, count);
    assert_eq!(bpftime_trap_count(0), before + 1);
    assert_eq!(branch(0, 0), 2);
    assert_eq!(branch(5, 0), 1);
    assert_eq!(HITS.load(Relaxed), 2);
    detach(p, ENTRY);
    assert_eq!(bpftime_trap_count(0), before + 2);
    assert_eq!(branch(0, 0), 2);
    assert_eq!(HITS.load(Relaxed), 2);
}

#[test]
fn concurrent_three_phase_patch() {
    let _guard = REGISTRY.lock().unwrap();
    let p = split(inc);
    let before = bpftime_trap_count(0);
    static SEEN: AtomicU64 = AtomicU64::new(0);
    fn record(_: &Regs) -> i32 {
        extern "C" {
            fn bpftime_trap_get_func_arg(ctx: u64, n: u32, out: &mut u64, a: u64, b: u64) -> u64;
        }
        let mut arg = 0;
        let rc = unsafe { bpftime_trap_get_func_arg(0, 0, &mut arg, 0, 0) };
        // Reserve bit four for any unexpected argument or helper failure.
        let bit = if rc == 0 && (42..46).contains(&arg) {
            arg - 42
        } else {
            4
        };
        SEEN.fetch_or(1 << bit, Relaxed);
        0
    }
    under_load(
        |i, _| assert_eq!(inc(42 + i, 0), 43 + i),
        || cycles(p, record, false),
    );
    assert_eq!(bpftime_trap_count(0), before + 400);
    assert_eq!(SEEN.load(Relaxed), 15);
    assert_eq!(inc(99, 0), 100);
}
