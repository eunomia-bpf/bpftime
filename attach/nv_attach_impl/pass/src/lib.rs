// SPDX-License-Identifier: MIT
use std::ffi::{c_char, CStr, CString};
use std::fmt::Write;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
macro_rules! ensure {
    ($ok:expr, $message:literal) => {
        if !$ok {
            return Err($message.into());
        }
    };
}
mod abi;
pub mod guard;
#[path = "../../../../tools/bpftimetool/src/json.rs"]
pub mod json;
mod patch;
use json::Json;
pub use patch::{kernel, reads};

pub const CONFIGS: [&str; 3] = [
    r#"{"attach_points":{"excludes":["^kprobe/__memcapture$"],"includes":["^kprobe/.*$"]},"attach_type":8,"description":"Instrument PTX at kprobe entry points, excluding __memcapture","name":"kprobe_entry","parameters":{"emit_nops_for_alignment":false,"pad_nops":0,"save_strategy":"minimal","stub_name":"__bpftime_cuda__kernel_trace"},"validation":null}"#,
    r#"{"attach_points":{"excludes":[],"includes":["^kretprobe/.*$"]},"attach_type":9,"description":"Inject call before ret/exit for kretprobe/*","name":"kretprobe","parameters":{},"validation":{}}"#,
    r#"{"attach_points":{"excludes":[],"includes":["^kprobe/__memcapture$"]},"attach_type":8,"description":"Emit a probe per ld/st and push source line text to local memory","name":"kprobe_memcapture","parameters":{},"validation":{}}"#,
];

pub struct Config {
    kind: i32,
    includes: Vec<CString>,
    excludes: Vec<CString>,
}

impl Config {
    pub fn parse(raw: &str) -> Option<Self> {
        let Json::Object(obj) = Json::parse(raw).ok()? else {
            return None;
        };
        let patterns = |key| {
            let Some(Json::Object(points)) = obj.get("attach_points") else {
                return Some(vec![]);
            };
            let Json::Array(items) = points.get(key)? else {
                return None;
            };
            items
                .iter()
                .map(|item| match item {
                    Json::Text(s) => CString::new(s.as_str()).ok(),
                    _ => None,
                })
                .collect()
        };
        Some(Self {
            kind: obj
                .get("attach_type")
                .and_then(|v| v.integer().ok())
                .unwrap_or_default(),
            includes: patterns("includes")?,
            excludes: patterns("excludes")?,
        })
    }
    pub fn matches(&self, kind: i32, point: &CStr) -> bool {
        unsafe extern "C" {
            fn ptx_regex(pattern: *const c_char, point: *const c_char) -> bool;
        }
        let hit = |p: &CString| unsafe { ptx_regex(p.as_ptr(), point.as_ptr()) };
        self.kind == kind && self.includes.iter().any(hit) && !self.excludes.iter().any(hit)
    }
}

pub fn validate(ptx: &str, rules: &Json) -> bool {
    let required = |key| matches!(rules.get(key), Some(Json::Bool(true)));
    if required("require_entry") && !ptx.contains(".visible .entry")
        || required("require_ret") && !ptx.contains("\n    ret;") && !ptx.contains("\n\tret;")
    {
        return false;
    }
    let version = |s: &str| s.split_whitespace().next()?.parse::<f64>().ok();
    let have = ptx
        .lines()
        .find_map(|line| line.strip_prefix(".version"))
        .and_then(version);
    let want = rules.text("ptx_version_min").ok().and_then(version);
    !matches!((have, want), (Some(a), Some(b)) if a < b)
}

pub fn request(ptx: String, kernel: String, words: &[u64]) -> String {
    let mut out = String::from("{\"ebpf_instructions\":[");
    for (i, word) in words.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            r#"{{"lower_32bit":{},"upper_32bit":{}}}"#,
            *word as u32,
            word >> 32
        );
    }
    out.push_str(r#"],"input":{"ebpf_communication_data_symbol":"constData","full_ptx":"#);
    Json::Text(ptx).write(&mut out, 0);
    out.push_str(r#","global_ebpf_map_info_symbol":"map_info","to_patch_kernel":"#);
    Json::Text(kernel).write(&mut out, 0);
    out.push_str("}}");
    out
}

pub fn parse_request(raw: &str) -> Result<(String, String, Vec<u64>)> {
    let Json::Object(mut req) = Json::parse(raw)? else {
        return Err("expected request".into());
    };
    let Some(Json::Object(mut input)) = req.remove("input") else {
        return Err("expected input".into());
    };
    let Some(Json::Array(items)) = req.remove("ebpf_instructions") else {
        return Err("expected instructions".into());
    };
    let mut words = Vec::with_capacity(items.len());
    for item in items {
        let hi: u32 = item.num("upper_32bit")?;
        let lo: u32 = item.num("lower_32bit")?;
        words.push((u64::from(hi) << 32) | u64::from(lo));
    }
    let mut text = |key| match input.remove(key) {
        Some(Json::Text(s)) => s,
        _ => String::new(),
    };
    Ok((text("full_ptx"), text("to_patch_kernel"), words))
}

pub fn response(ptx: String, modified: bool) -> String {
    let mut out = format!(r#"{{"modified":{modified},"output_ptx":"#);
    Json::Text(ptx).write(&mut out, 0);
    out.push('}');
    out
}

pub fn headers(ptx: &str, keep_first: bool) -> String {
    let mut out = String::with_capacity(ptx.len());
    let mut seen = [!keep_first; 4];
    for line in ptx.split_terminator('\n') {
        let prefixes = [".version", ".target", ".address_size", "//"];
        if let Some(i) = prefixes.iter().position(|p| line.starts_with(p)) {
            if std::mem::replace(&mut seen[i], true) {
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn compiled(ptx: &str) -> String {
    let mut out = headers(ptx, false);
    for params in [
        "(\n\t.param .b64 bpf_main_param_0,\n\t.param .b64 bpf_main_param_1\n)",
        "()",
    ] {
        out = out.replacen(&format!(".visible .func bpf_main{params}"), "", 1);
    }
    let mut start = 0;
    while let Some(i) = out[start..].find(".extern") {
        let begin = start + i;
        let Some(len) = out[begin..].find(';') else {
            break;
        };
        let end = begin + len + 1;
        let decl = &out[begin..end];
        if decl.split_whitespace().nth(1) == Some(".func")
            && decl.contains("func_retval0")
            && decl.contains("_bpf_helper_ext_")
        {
            out.replace_range(begin..end, "");
            start = begin;
        } else {
            start = end;
        }
    }
    out
}
