// SPDX-License-Identifier: MIT
use ptxpass::{guard::guard, json::Json, *};
use std::ffi::{c_char, c_void, CStr, CString};
use std::process::Command;
use std::ptr;
use std::sync::OnceLock;

const PTX: &str = ".version 7.0\n.target sm_60\n.address_size 64\n.visible .entry foo()\n{\n    mov.u32 %r1, 42;\n    ret;\n}\n";
const EXIT: u64 = 0x95;
const ENTRY: usize = 0;
const RET: usize = 1;
const MEM: usize = 2;

// Use the same isolated shared libraries as the host. A standalone test run
// builds them with the compiler submodule and needs no device or driver.
fn symbol(id: usize, name: &CStr) -> *mut c_void {
    unsafe extern "C" {
        fn dlmopen(ns: isize, file: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }
    static LIBS: OnceLock<[usize; 3]> = OnceLock::new();
    let libs = LIBS.get_or_init(|| {
        let dir = std::env::var("PTXPASS_DIR").unwrap_or_else(|_| {
            assert!(Command::new("make")
                .args(["-C", "..", "plugins"])
                .status()
                .unwrap()
                .success());
            "../../../target/release".into()
        });
        ["kprobe_entry", "kretprobe", "kprobe_memcapture"].map(|pass| unsafe {
            let file = CString::new(format!("{dir}/libptxpass_{pass}.so")).unwrap();
            let handle = dlmopen(-1, file.as_ptr(), 2);
            assert!(!handle.is_null(), "{:?}", CStr::from_ptr(dlerror()));
            handle as usize
        })
    });
    let addr = unsafe { dlsym(libs[id] as *mut _, name.as_ptr()) };
    assert!(!addr.is_null(), "{name:?}");
    addr
}

macro_rules! function {
    ($id:expr,$name:expr,$ty:ty) => {
        std::mem::transmute::<*mut c_void, $ty>(symbol($id, $name))
    };
}

fn run(id: usize, ptx: &str, name: &str, words: &[u64]) -> (String, bool) {
    let raw = CString::new(request(ptx.into(), name.into(), words)).unwrap();
    let mut out = vec![0u8; 1 << 20];
    let process = unsafe {
        function!(
            id,
            c"process_input",
            unsafe extern "C" fn(*const c_char, i32, *mut u8) -> i32
        )
    };
    assert_eq!(
        unsafe { process(raw.as_ptr(), out.len() as i32, out.as_mut_ptr()) },
        0
    );
    parse_response(CStr::from_bytes_until_nul(&out).unwrap().to_str().unwrap()).unwrap()
}

type ProcessV2 = extern "C" fn(
    *const c_char,
    usize,
    *const c_char,
    usize,
    *mut c_char,
    usize,
    *mut usize,
) -> i32;

fn process_v2(id: usize) -> ProcessV2 {
    unsafe { function!(id, c"process_input_v2", ProcessV2) }
}

fn run_v2(id: usize, meta: &[u8], ptx: &[u8], out: *mut c_char, out_cap: usize) -> (i32, usize) {
    let mut out_len = 0;
    let status = process_v2(id)(
        meta.as_ptr().cast(),
        meta.len(),
        ptx.as_ptr().cast(),
        ptx.len(),
        out,
        out_cap,
        &mut out_len,
    );
    (status, out_len)
}

fn matches_config(raw: &str, kind: i32, point: &str) -> bool {
    let point = CString::new(point).unwrap();
    let regex = unsafe {
        function!(
            ENTRY,
            c"ptx_regex",
            unsafe extern "C" fn(*const c_char, *const c_char) -> bool
        )
    };
    Config::parse(raw)
        .unwrap()
        .matches(kind, |p| unsafe { regex(p.as_ptr(), point.as_ptr()) })
}

#[test]
fn empty_input() {
    let s = std::io::read_to_string(std::io::empty()).unwrap();
    assert!(s.is_empty());
    unsafe {
        let process = function!(
            ENTRY,
            c"process_input",
            extern "C" fn(*const c_char, i32, *mut c_char) -> i32
        );
        let mut buf = [0 as c_char; 8];
        assert_eq!(process(std::ptr::null(), 8, buf.as_mut_ptr()), 65);
        assert_eq!(process(c"".as_ptr(), 8, buf.as_mut_ptr()), 64);
        let req = CString::new(request(PTX.into(), "foo".into(), &[])).unwrap();
        assert_eq!(process(req.as_ptr(), 8, buf.as_mut_ptr()), 0);
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_bytes().len(), 7);
    }
    assert!(parse_request(&s).is_err());
}

#[test]
fn whitespace_only() {
    for s in ["", "   ", "\n\t\r", "  \n\t  \r\n  "] {
        assert!(s.trim().is_empty());
        assert!(parse_request(s).is_err());
    }
    for s in ["a", "  x  ", "\nabc\n"] {
        assert!(!s.trim().is_empty())
    }
}

#[test]
fn environment() {
    assert!(!std::env::var("PATH").unwrap().is_empty());
    assert!(std::env::var("NONEXISTENT_VAR_12345")
        .unwrap_or_default()
        .is_empty());
}

#[test]
fn runtime_input() {
    let input = Json::parse(
        r#"{"full_ptx":".version 7.0\n.target sm_60\n","to_patch_kernel":"test_kernel"}"#,
    )
    .unwrap();
    assert_eq!(
        input.text("full_ptx").unwrap(),
        ".version 7.0\n.target sm_60\n"
    );
    assert_eq!(input.text("to_patch_kernel").unwrap(), "test_kernel");
    assert!(Json::parse("not json").is_err());
    assert!(parse_request("not json").is_err());
}

#[test]
fn runtime_request() {
    let words = vec![100, 200, 300, u64::MAX];
    let raw = request(PTX.into(), "foo".into(), &words);
    assert_eq!(
        parse_request(&raw).unwrap(),
        (PTX.into(), "foo".into(), words)
    );
    assert!(parse_request(&raw.replace("upper_32bit", "bad")).is_err());
}

#[test]
fn runtime_output() {
    let s = "test_ptx_output\n\"\\\tλ";
    let j = Json::parse(&response(s.into(), true)).unwrap();
    assert_eq!(j.text("output_ptx").unwrap(), s);
    assert!(matches!(j.get("modified"), Some(Json::Bool(true))));
}

fn valid(ptx: &str, rules: &str) -> bool {
    validate(ptx, &Json::parse(rules).unwrap())
}

#[test]
fn entry_function() {
    let rules = r#"{"require_entry":true}"#;
    assert!(valid(PTX, rules));
    assert!(valid(".visible .entry foo()", rules));
    assert!(!valid(".func bar()", rules));
    assert!(!valid("", rules));
}

#[test]
fn ret_instruction() {
    let rules = r#"{"require_ret":true}"#;
    for s in [PTX, "{\n    ret;\n}", "{\n\tret;\n}"] {
        assert!(valid(s, rules))
    }
    assert!(!valid("no return here", rules));
}

#[test]
fn version() {
    for s in [PTX, ".version 6.5\n.target sm_60\n"] {
        assert!(valid(s, r#"{"ptx_version_min":"6.0"}"#));
        assert_eq!(valid(s, r#"{"ptx_version_min":"7.0"}"#), s == PTX);
    }
}

#[test]
fn validation_rules() {
    let rules = r#"{"require_entry":true,"require_ret":true,"ptx_version_min":"7.0"}"#;
    assert!(valid(PTX, rules));
    for s in [".visible .entry", "ret;", "7.0"] {
        assert!(!valid(&PTX.replace(s, "6.0"), rules))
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
fn kernel_boundaries() {
    let s = &PTX[kernel(PTX, "foo").unwrap()];
    assert!(s.starts_with(".visible .entry foo()") && s.ends_with('}'));
    assert!(s.contains("mov.u32") && s.contains("ret;"));
    assert!(kernel(PTX, "missing").is_none());
    assert!(kernel(PTX, "fo").is_none());
}

#[test]
fn missing_kernel_skips_compilation() {
    for id in [ENTRY, RET] {
        assert_eq!(run(id, PTX, "missing", &[u64::MAX]), (PTX.into(), false));
    }
}

#[test]
fn attach_points() {
    let raw = r#"{"attach_points":{"includes":["kprobe/.*","kretprobe/.*"],"excludes":["kprobe/do_not_match"]}}"#;
    for name in ["kprobe/foo", "kprobe/bar_123", "kretprobe/baz"] {
        assert!(matches_config(raw, 0, name))
    }
    for name in ["kprobe/do_not_match", "uprobe/something"] {
        assert!(!matches_config(raw, 0, name))
    }
}

#[test]
fn config_from_file() {
    let raw = std::fs::read_to_string("../configs/ptxpass/kprobe_entry.json").unwrap();
    assert!(matches_config(&raw, 8, "kprobe/foo"));
    assert!(!matches_config(&raw, 8, "kprobe/__memcapture"));
    assert!(Config::parse(&raw.replace("includes", "unknown")).is_none());
}

#[test]
fn compile_probe() {
    let (out, modified) = run(ENTRY, PTX, "foo", &[EXIT]);
    assert!(
        modified && out.contains("call __probe_func__foo;") && out.matches("ret;").count() >= 2
    );
    // r1 = map_fd(42); call map_lookup; exit
    let (map, _) = run(ENTRY, PTX, "foo", &[0x2a00001118, 0, 0x100000085, EXIT]);
    assert!(map.contains(".func __probe_func__foo()"));
    assert!(map.contains("_bpf_helper_ext_0001"));
    assert!(!map.contains("__llvmbpf_pseudo_"));
    let stub = "call.uni __bpftime_cuda__kernel_trace;";
    assert!(run(ENTRY, stub, "foo", &[EXIT])
        .0
        .contains("call.uni __probe_func__foo;"));
}

#[test]
fn transform_stats() {
    let input = PTX.replace("ret;", "$L0: @%p1 exit;\n    ret;");
    let (out, modified) = run(RET, &input, "foo", &[EXIT]);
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
    let (out, modified) = run(RET, &input, "foo", &[EXIT]);
    assert!(modified);
    assert_eq!(out.matches("call __retprobe_func__foo;").count(), 3);
    assert!(out.contains("}call __retprobe_func__foo;\nret;"));
    assert!(out.contains("/* epilogue */call __retprobe_func__foo;\nret;"));
    assert!(out.contains("}call __retprobe_func__foo;\nexit;"));
}

#[test]
fn default_configs() {
    for id in [ENTRY, RET, MEM] {
        let mut buf = [0 as c_char; 1024];
        let raw = unsafe {
            function!(id, c"print_config", extern "C" fn(i32, *mut c_char))(1024, buf.as_mut_ptr());
            CStr::from_ptr(buf.as_ptr()).to_str().unwrap()
        };
        for (kind, point, want) in [
            (8, "kprobe/test", ENTRY),
            (8, "kprobe/sys_read", ENTRY),
            (8, "kprobe/__memcapture", MEM),
            (9, "kretprobe/test", RET),
            (9, "kretprobe/sys_read", RET),
        ] {
            assert_eq!(matches_config(raw, kind, point), id == want);
        }
    }
}

#[test]
fn empty_program() {
    assert_eq!(run(ENTRY, PTX, "foo", &[]), (PTX.into(), false));
    assert!(valid(PTX, r#"{"require_entry":true,"require_ret":true}"#));
}

#[test]
fn exit_only() {
    unsafe {
        let compile = function!(
            ENTRY,
            c"ptx_compile",
            extern "C" fn(*const u64, usize, *const c_char, *const c_char, bool) -> *mut c_char
        );
        let p = compile(&EXIT, 1, c"sm_60".as_ptr(), c"__probe__".as_ptr(), true);
        assert!(!p.is_null());
        let s = CStr::from_ptr(p).to_str().unwrap();
        assert!(s.contains("ret") && !s.contains(".version") && !s.contains(".target"));
        function!(ENTRY, c"ptx_free", extern "C" fn(*mut c_char))(p);
    }
}

#[test]
fn register_guard() {
    let out = guard(".func __memcapture__15\n{\n.local .align 8 .b8 depot[16464];\n.reg .b64 %SP;\n.reg .b64 %SPL;\n.reg .b16 %rs<3>;\n.reg .b64 %rd<4>;\nmov.u64 %SPL, depot;\nret;\n}");
    assert!(out.contains("__ptx_register_save_area[56]"));
    for reg in ["%rs0", "%rs1", "%rs2", "%rd0", "%rd1", "%rd2", "%rd3"] {
        assert!(
            out.contains(&format!("], {reg};"))
                && out.contains(&format!("{reg}, [%rd_ptx_instr_addr]"))
        );
    }
    assert!(!out.contains("], %SP;") && !out.contains("], %SPL;"));
}

#[test]
fn register_guard_comma_separated() {
    let out = guard(".func guarded()\n{\n.reg .b32 %r1, %r2;\n.reg .b32 %a<2>,%b;\nret;\n}");
    assert!(out.contains("__ptx_register_save_area[40]"));
    for reg in ["%r1", "%r2", "%a0", "%a1", "%b"] {
        assert!(out.contains(&format!("st.local.u32 [%rd_ptx_instr_addr], {reg};")));
        assert!(out.contains(&format!("ld.local.u32 {reg}, [%rd_ptx_instr_addr];")));
    }
}

#[test]
fn register_guard_parameters() {
    let out = guard(".visible .func guarded(\n.param .b64 a,\n.param .b64 b\n)\n{\n.reg .b64 %rd<2>;\nmov.u64 %rd1, 7;\nret;\n}");
    assert!(out.contains("__ptx_register_save_area[16]"));
    assert!(out.contains("st.local.u64 [%rd_ptx_instr_addr], %rd0;"));
    assert!(out.contains("ld.local.u64 %rd1, [%rd_ptx_instr_addr];"));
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
        let (out, modified) = run(MEM, &input, "foo", &[op, EXIT]);
        assert!(
            modified
                && out.contains("call __memcapture__1;")
                && out.contains("call __memcapture__2;")
        );
        assert_eq!(
            out.contains("st.u64") || out.contains("st.local.u64"),
            op == 0x1071
        );
    }
}

#[test]
fn v2_fast_reject_and_errors() {
    let ptx = CString::new(PTX).unwrap();
    let mut out = vec![0 as c_char; 1 << 16];
    let cases: [(usize, &str, &[u64]); 4] = [
        (ENTRY, "missing", &[EXIT]),
        (RET, "missing", &[EXIT]),
        (ENTRY, "foo", &[]),
        (MEM, "foo", &[EXIT]),
    ];
    for (id, kernel, words) in cases {
        let meta = CString::new(request_meta(kernel, words)).unwrap();
        let (status, out_len) = run_v2(
            id,
            meta.as_bytes(),
            ptx.as_bytes(),
            out.as_mut_ptr(),
            out.len(),
        );
        assert_eq!((status, out_len), (0, 0), "pass {id} kernel {kernel}");
    }
    let meta = CString::new(request_meta("foo", &[EXIT])).unwrap();
    for bad in [&b"not json"[..], &[0xff][..]] {
        let (status, _) = run_v2(ENTRY, bad, ptx.as_bytes(), out.as_mut_ptr(), out.len());
        assert_eq!(status, -64);
    }
    let (status, _) = run_v2(ENTRY, meta.as_bytes(), &[0xff], out.as_mut_ptr(), out.len());
    assert_eq!(status, -64);
    let process = process_v2(ENTRY);
    let mut out_len = 0;
    assert_eq!(
        process(
            meta.as_ptr(),
            meta.as_bytes().len(),
            ptx.as_ptr(),
            ptx.as_bytes().len(),
            out.as_mut_ptr(),
            out.len(),
            ptr::null_mut(),
        ),
        -65
    );
    for (meta_ptr, meta_len, ptx_ptr, ptx_len) in [
        (ptr::null::<c_char>(), 1, ptx.as_ptr(), ptx.as_bytes().len()),
        (
            meta.as_ptr(),
            meta.as_bytes().len(),
            ptr::null::<c_char>(),
            1,
        ),
    ] {
        assert_eq!(
            process(
                meta_ptr,
                meta_len,
                ptx_ptr,
                ptx_len,
                out.as_mut_ptr(),
                out.len(),
                &mut out_len,
            ),
            -65
        );
    }
}

#[test]
fn v2_buffer_too_small_and_exact_retry() {
    let (expected, modified) = run(ENTRY, PTX, "foo", &[EXIT]);
    assert!(modified);
    let meta = CString::new(request_meta("foo", &[EXIT])).unwrap();
    let mut small = [0x55 as c_char; 1];
    let (status, need) = run_v2(
        ENTRY,
        meta.as_bytes(),
        PTX.as_bytes(),
        small.as_mut_ptr(),
        small.len(),
    );
    assert_eq!((status, need), (2, expected.len()));
    assert_eq!(small[0], 0x55 as c_char);
    let (status, need_null) = run_v2(ENTRY, meta.as_bytes(), PTX.as_bytes(), ptr::null_mut(), 0);
    assert_eq!((status, need_null), (2, expected.len()));
    let mut exact = vec![0 as c_char; expected.len()];
    let (status, _) = run_v2(
        ENTRY,
        meta.as_bytes(),
        PTX.as_bytes(),
        exact.as_mut_ptr(),
        exact.len(),
    );
    assert_eq!(status, 2);
    let mut out = vec![0 as c_char; expected.len() + 1];
    let (status, out_len) = run_v2(
        ENTRY,
        meta.as_bytes(),
        PTX.as_bytes(),
        out.as_mut_ptr(),
        out.len(),
    );
    assert_eq!((status, out_len), (1, expected.len()));
    let got = unsafe { CStr::from_ptr(out.as_ptr()) }.to_str().unwrap();
    assert_eq!(got, expected);
}

#[test]
fn v2_matches_v1_output() {
    let mem_ptx = PTX.replace(
        "mov.u32 %r1, 42;",
        "ld.param.u64 %rd1, [param];\n    ld.global.u32 %r1, [%rd1];",
    );
    let cases: [(usize, &str, &str, &[u64]); 5] = [
        (ENTRY, PTX, "foo", &[EXIT]),
        (RET, PTX, "foo", &[EXIT]),
        (MEM, &mem_ptx, "foo", &[EXIT]),
        (MEM, &mem_ptx, "foo", &[0xb7, EXIT]),
        (MEM, &mem_ptx, "foo", &[0x1071, EXIT]),
    ];
    for (id, ptx, kernel, words) in cases {
        let (v1, modified) = run(id, ptx, kernel, words);
        assert!(modified);
        let meta = CString::new(request_meta(kernel, words)).unwrap();
        let mut out = vec![0 as c_char; 1 << 20];
        let (status, out_len) = run_v2(
            id,
            meta.as_bytes(),
            ptx.as_bytes(),
            out.as_mut_ptr(),
            out.len(),
        );
        assert_eq!(status, 1);
        let v2 = unsafe { CStr::from_ptr(out.as_ptr()) }.to_str().unwrap();
        assert_eq!(out_len, v2.len());
        assert_eq!(v2, v1);
    }
}
