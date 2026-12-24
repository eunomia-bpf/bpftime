// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
use bpftime_attach_common::{return_if, some_or_return};
use std::ffi::{c_char, CStr, CString};
use std::fmt::Write;

#[allow(unsafe_code)]
mod abi;
pub mod guard;
pub use bpftime_host::{
    json,
    protocol::{parse_response, request, Config},
};
use bpftime_host::{protocol, Result};
mod patch;
use json::Json;
pub use patch::{kernel, reads};

pub const CONFIGS: [&str; 3] = [
    r#"{"attach_points":{"excludes":["^kprobe/__memcapture$"],"includes":["^kprobe/.*$"]},"attach_type":8,"description":"Instrument PTX at kprobe entry points, excluding __memcapture","name":"kprobe_entry","parameters":{"emit_nops_for_alignment":false,"pad_nops":0,"save_strategy":"minimal","stub_name":"__bpftime_cuda__kernel_trace"},"validation":null}"#,
    r#"{"attach_points":{"excludes":[],"includes":["^kretprobe/.*$"]},"attach_type":9,"description":"Inject call before ret/exit for kretprobe/*","name":"kretprobe","parameters":{},"validation":{}}"#,
    r#"{"attach_points":{"excludes":[],"includes":["^kprobe/__memcapture$"]},"attach_type":8,"description":"Emit a probe per ld/st and push source line text to local memory","name":"kprobe_memcapture","parameters":{},"validation":{}}"#,
];

pub fn validate(ptx: &str, rules: &Json) -> bool {
    let required = |key| matches!(rules.get(key), Some(Json::Bool(true)));
    let entry = || ptx.contains(".visible .entry");
    let ret = || ptx.contains("\n    ret;") || ptx.contains("\n\tret;");
    return_if!(required("require_entry") && !entry(), false);
    return_if!(required("require_ret") && !ret(), false);

    let version = |s: &str| s.split_whitespace().next()?.parse::<f64>().ok();
    let directive = ptx.lines().find_map(|line| line.strip_prefix(".version"));
    let have = directive.and_then(version);
    let want = rules.text("ptx_version_min").ok().and_then(version);
    !matches!((have, want), (Some(a), Some(b)) if a < b)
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
    protocol::headers(ptx.split_terminator('\n'), ptx.len(), keep_first)
}

fn compiled(ptx: &str) -> String {
    let body = headers(ptx, false).replacen(".visible .func bpf_main()", "", 1);
    // Only discard complete helper declarations. Keep text preceding an
    // extern in the same statement, including labels and directives.
    let mut out = String::with_capacity(body.len());
    for statement in body.split_inclusive(';') {
        let (prefix, decl) = statement.split_once(".extern").unwrap_or((statement, ""));
        let helper = decl.ends_with(';')
            && decl.split_whitespace().next() == Some(".func")
            && decl.contains("func_retval0")
            && decl.contains("_bpf_helper_ext_");
        out.push_str(if helper { prefix } else { statement });
    }
    out
}
