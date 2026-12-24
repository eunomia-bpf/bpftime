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
            core::arch::naked_asm!(".option push; .option rvc; .balign 4", $body, ".option pop");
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
    let mut ids = std::vec::Vec::new();
    let mut probe = |f: extern "C" fn(u64, u64) -> u64, cases: &[(u64, u64, u64)]| {
        ids.push(arm(f as usize, ENTRY, count));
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
    ids.push(arm(cjr as *const () as usize, ENTRY, count));
    ids.push(arm(cjr as *const () as usize, RETURN, |r| {
        if arch::retval(r) == 1005 {
            count(r)
        } else {
            -1
        }
    }));
    assert_eq!(cjr(5, to), 1005);
    assert_eq!(HITS.load(Relaxed), 12);
    ids.push(arm(jalr as *const () as usize, ENTRY, count));
    assert_eq!(jalr(6, to), 1006);
    assert_eq!(HITS.load(Relaxed), 13);
    for id in ids {
        detach(id);
    }
    for p in [
        0,
        ebreak as *const () as usize,
        cebreak as *const () as usize,
    ] {
        assert!(unsafe { patch::decode(p) }.is_err());
    }
    assert!(unsafe { patch::decode(to as usize) }.is_ok());
}

pub(crate) fn split(addr: usize) -> usize {
    let p = addr + 2;
    assert_eq!(p % 4, 2);
    let (insn, _) = unsafe { patch::decode(p) }.unwrap();
    assert_eq!(insn.orig & 3, 3);
    assert_eq!(insn.len, 4);
    p
}

#[test]
fn split_branch() {
    let _guard = REGISTRY.lock().unwrap();
    let p = split(branch as *const () as usize);
    let before = SPLITS.load(Relaxed);
    HITS.store(0, Relaxed);
    let id = arm(p, ENTRY, count);
    assert_eq!(SPLITS.load(Relaxed), before + 1);
    assert_eq!(branch(0, 0), 2);
    assert_eq!(branch(5, 0), 1);
    assert_eq!(HITS.load(Relaxed), 2);
    detach(id);
    assert_eq!(SPLITS.load(Relaxed), before + 2);
    assert_eq!(branch(0, 0), 2);
    assert_eq!(HITS.load(Relaxed), 2);
}

#[test]
fn concurrent_three_phase_patch() {
    let _guard = REGISTRY.lock().unwrap();
    let p = split(inc as *const () as usize);
    let before = SPLITS.load(Relaxed);
    static SEEN: AtomicU64 = AtomicU64::new(0);
    fn record(_: &Regs) -> i32 {
        let mut arg = 0u64;
        let rc = unsafe { crate::signal::get_arg(0, 0, &raw mut arg as u64, 0, 0) };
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
    assert_eq!(SPLITS.load(Relaxed), before + 400);
    assert_eq!(SEEN.load(Relaxed), 15);
    assert_eq!(inc(99, 0), 100);
}
