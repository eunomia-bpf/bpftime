// SPDX-License-Identifier: MIT
use ptxpass::*;
use std::ffi::{c_char, c_void};

type EmitFn = unsafe extern "C" fn(*mut c_void, *const u8, usize);
extern "C" {
    fn ptx_compile(
        data: *const u64,
        n: usize,
        sm: *const c_char,
        name: *const c_char,
        out: *mut c_void,
        write: EmitFn,
    ) -> bool;
    fn ptx_pass(
        id: usize,
        ptx: *const u8,
        ptx_len: usize,
        target: *const u8,
        target_len: usize,
        words: *const u64,
        words_len: usize,
        out: *mut c_void,
        write: EmitFn,
    ) -> i32;
}

const PTX: &str = concat!(
    ".version 7.0\n.target sm_60\n.address_size 64\n",
    ".visible .entry foo()\n{\n    mov.u32 %r1, 42;\n    ret;\n}\n",
);
const EXIT: u64 = 0x95;
const ENTRY: usize = 0;
const RET: usize = 1;
const MEM: usize = 2;

unsafe extern "C" fn collect(out: *mut c_void, data: *const u8, len: usize) {
    let dst = &mut *out.cast::<Vec<u8>>();
    dst.extend_from_slice(std::slice::from_raw_parts(data, len));
}

#[test]
fn empty_input() {
    let mut out = Vec::<u8>::new();
    let p = (&raw mut out).cast();
    unsafe {
        assert_eq!(
            ptx_pass(
                ENTRY,
                std::ptr::null(),
                0,
                b"foo".as_ptr(),
                3,
                &EXIT,
                1,
                p,
                collect
            ),
            -1
        );
        assert_eq!(
            ptx_pass(
                ENTRY,
                PTX.as_ptr(),
                PTX.len(),
                std::ptr::null(),
                0,
                &EXIT,
                1,
                p,
                collect
            ),
            -1
        );
        assert_eq!(
            ptx_pass(
                ENTRY,
                PTX.as_ptr(),
                PTX.len(),
                b"foo".as_ptr(),
                3,
                std::ptr::null(),
                1,
                p,
                collect
            ),
            -1
        );
        assert_eq!(
            ptx_pass(
                ENTRY,
                b"".as_ptr(),
                0,
                b"foo".as_ptr(),
                3,
                &EXIT,
                1,
                p,
                collect
            ),
            0
        );
        assert_eq!(
            ptx_pass(
                99,
                PTX.as_ptr(),
                PTX.len(),
                b"foo".as_ptr(),
                3,
                &EXIT,
                1,
                p,
                collect
            ),
            -1
        );
    }
    assert!(out.is_empty());
}

#[test]
fn whitespace_only() {
    for s in ["", "   ", "\n\t\r", "  \n\t  \r\n  "] {
        assert_eq!(
            process(ENTRY, s, "foo", &[EXIT]).expect("process whitespace-only PTX"),
            (s.into(), false)
        );
    }
}

#[test]
fn invalid_utf8_rejected() {
    let bad = [0xffu8, 0xfe];
    let mut out = Vec::<u8>::new();
    let p = (&raw mut out).cast();
    unsafe {
        assert_eq!(
            ptx_pass(
                ENTRY,
                bad.as_ptr(),
                bad.len(),
                b"foo".as_ptr(),
                3,
                &EXIT,
                1,
                p,
                collect
            ),
            -1
        );
        assert_eq!(
            ptx_pass(
                ENTRY,
                PTX.as_ptr(),
                PTX.len(),
                bad.as_ptr(),
                bad.len(),
                &EXIT,
                1,
                p,
                collect
            ),
            -1
        );
    }
}

#[test]
fn ptx_pass_direct_roundtrip() {
    let mut out = Vec::<u8>::new();
    let rc = unsafe {
        ptx_pass(
            ENTRY,
            PTX.as_ptr(),
            PTX.len(),
            b"foo".as_ptr(),
            3,
            &EXIT,
            1,
            (&raw mut out).cast(),
            collect,
        )
    };
    assert_eq!(rc, 1);
    let text = std::str::from_utf8(&out).expect("read UTF-8");
    assert!(text.contains("call __probe_func__foo;"));
}

#[test]
fn ptx_compile_direct_roundtrip() {
    let mut out = Vec::<u8>::new();
    let ok = unsafe {
        ptx_compile(
            &EXIT,
            1,
            c"sm_60".as_ptr(),
            c"bpf_main".as_ptr(),
            (&raw mut out).cast(),
            collect,
        )
    };
    assert!(ok);
    let text = std::str::from_utf8(&out).expect("read UTF-8");
    assert!(text.contains(".visible .entry bpf_main()") && text.contains("ret;"));
    unsafe {
        assert!(!ptx_compile(
            std::ptr::null(),
            1,
            c"sm_60".as_ptr(),
            c"bpf_main".as_ptr(),
            (&raw mut out).cast(),
            collect
        ));
    }
}

#[test]
fn duplicate_headers() {
    let out = headers(&format!("{PTX}// first\n{PTX}// second\n"), true);
    for s in [".version", ".target", ".address_size", "//"] {
        assert_eq!(out.matches(s).count(), 1)
    }
    assert!(out.contains(".visible .entry foo()") && out.contains("ret;"));
}

#[test]
fn strip_all_headers() {
    let out = headers(PTX, false);
    for s in [".version", ".target", ".address_size"] {
        assert!(!out.contains(s));
    }
    assert!(out.contains(".visible .entry foo()"));
}

#[test]
fn kernel_boundaries() {
    let s = &PTX[kernel(PTX, "foo").expect("find foo kernel")];
    assert!(s.starts_with(".visible .entry foo()") && s.ends_with('}'));
    assert!(s.contains("mov.u32") && s.contains("ret;"));
    assert!(kernel(PTX, "missing").is_none());
    assert!(kernel(PTX, "fo").is_none());
}

#[test]
fn missing_kernel_skips_compilation() {
    for id in [ENTRY, RET] {
        assert_eq!(
            process(id, PTX, "missing", &[u64::MAX]).expect("skip missing kernel"),
            (PTX.into(), false)
        );
    }
}

#[test]
fn compile_probe() {
    let (out, modified) = process(ENTRY, PTX, "foo", &[EXIT]).expect("compile probe PTX");
    assert!(
        modified && out.contains("call __probe_func__foo;") && out.matches("ret;").count() >= 2
    );
    // r1 = map_fd(42); call map_lookup; exit
    let (map, _) = process(ENTRY, PTX, "foo", &[0x2a00001118, 0, 0x100000085, EXIT]).expect("PTX");
    assert!(map.contains(".func __probe_func__foo()"));
    assert!(map.contains("_bpf_helper_ext_0001"));
    assert!(!map.contains("__llvmbpf_pseudo_"));
    let stub = "call.uni __bpftime_cuda__kernel_trace;";
    assert!(process(ENTRY, stub, "foo", &[EXIT])
        .expect("compile stub probe")
        .0
        .contains("call.uni __probe_func__foo;"));
}

#[test]
fn transform_stats() {
    let input = PTX.replace("ret;", "$L0: @%p1 exit;\n    ret;");
    let (out, modified) = process(RET, &input, "foo", &[EXIT]).expect("transform stats");
    let matches = out.matches("call __retprobe_func__foo;").count();
    assert!(modified && out.len() > input.len());
    assert_eq!(matches, 2);
    assert!(out.contains("call __retprobe_func__foo;\n\n    ret;"));
    assert!(out.contains("$L0: @%p1 call __retprobe_func__foo;") && out.contains("@%p1 exit;"));
}

#[test]
fn return_instruction_boundaries() {
    let input = PTX.replace(
        "ret;",
        "bra my_ret; my_ret: { }ret;\n/* epilogue */ret;\n{ }exit;\ncall foo.ret;",
    );
    let (out, modified) = process(RET, &input, "foo", &[EXIT]).expect("patch return instructions");
    assert!(modified);
    assert_eq!(out.matches("call __retprobe_func__foo;").count(), 3);
    assert!(out.contains("}call __retprobe_func__foo;\nret;"));
    assert!(out.contains("/* epilogue */call __retprobe_func__foo;\nret;"));
    assert!(out.contains("}call __retprobe_func__foo;\nexit;"));
}

#[test]
fn empty_program() {
    assert_eq!(
        process(ENTRY, PTX, "foo", &[]).expect("process empty PTX"),
        (PTX.into(), false)
    );
}

#[test]
fn exit_only() {
    let s = compile(&[EXIT], c"sm_60", c"bpf_main", "").expect("compile exit-only PTX");
    assert!(s.contains(".visible .entry bpf_main()"));
    assert!(s.contains("ret;") && !s.contains(".version") && !s.contains(".target"));
}

#[test]
fn return_probe_preserves_parameters() {
    let input = PTX.replace("foo()", "foo(\n.param .b64 a,\n.param .b64 b\n)");
    let (out, modified) = process(RET, &input, "foo", &[0x100000085, EXIT]).expect("return params");
    assert!(modified && out.contains(".func __retprobe_func__foo()"));
    assert!(out.ends_with(&input.replace("ret;", "call __retprobe_func__foo;\n\n    ret;")));
}

#[test]
fn data_flow() {
    let call = 0x1_0000_0085;
    let mov = 0x7_0000_01b7;
    assert!(!reads(&[0xb7, EXIT], 1));
    assert!(reads(&[0x1071, EXIT], 1));
    assert!(!reads(&[mov, 0x10bf, EXIT], 1));
    assert!(reads(&[0x10215, mov, 0x10bf, EXIT], 1));
    assert!(reads(&[call, EXIT], 1));
    assert!(!reads(&[0x118, 0, call, 0x10bf, EXIT], 1));
    assert!(reads(&[0x1_0000_0006, EXIT, 0x10bf, EXIT], 1));
    assert!(reads(&[0xf1_0000_21c3, 0xb7, EXIT], 0));
}

#[test]
fn memcapture_text() {
    let input = PTX.replace(
        "mov.u32 %r1, 42;",
        "ld.param.u64 %rd1, [param];\n    ld.global.u32 %r1, [%rd1];",
    );
    for op in [0xb7, 0x1071] {
        let (out, modified) = process(MEM, &input, "foo", &[op, EXIT]).expect("memory capture");
        assert!(modified);
        assert_eq!(out.matches(".version").count(), 1);
        for i in 1..=2 {
            let name = format!("__memcapture__{i}");
            assert_eq!(out.matches(&format!(".func {name}()")).count(), 1);
            assert_eq!(out.matches(&format!("call {name};")).count(), 1);
        }
        assert_eq!(
            out.contains("st.u64") || out.contains("st.local.u64"),
            op == 0x1071
        );
    }
}

#[test]
fn memcapture_skips_when_no_memory_ops() {
    let (out, modified) = process(MEM, PTX, "foo", &[EXIT]).expect("process PTX");
    assert!(!modified && out == PTX);
}
