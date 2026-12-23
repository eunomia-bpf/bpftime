// SPDX-License-Identifier: MIT
#![deny(unsafe_code)]
use std::collections::BTreeMap;
use std::ffi::{c_char, CStr, CString};
use std::fmt::Write;

#[allow(unsafe_code)]
mod abi;
pub mod guard;
pub use bpftime_host::{
    json,
    protocol::{parse_response, request, request_meta, Config},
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

pub fn parse_request(raw: &str) -> Result<(String, String, Vec<u64>)> {
    let (mut input, words) = parse_fields(raw)?;
    let mut text = |key| match input.remove(key) {
        Some(Json::Text(s)) => s,
        _ => String::new(),
    };
    Ok((text("full_ptx"), text("to_patch_kernel"), words))
}

pub fn parse_meta(raw: &str) -> Result<(String, Vec<u64>)> {
    let (mut input, words) = parse_fields(raw)?;
    let target = match input.remove("to_patch_kernel") {
        Some(Json::Text(s)) => s,
        _ => String::new(),
    };
    Ok((target, words))
}

fn parse_fields(raw: &str) -> Result<(BTreeMap<String, Json>, Vec<u64>)> {
    let Json::Object(mut req) = Json::parse(raw)? else {
        return Err("expected request".into());
    };
    let Some(Json::Object(input)) = req.remove("input") else {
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
    Ok((input, words))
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
    let mut out = headers(ptx, false);
    out = out.replacen(".visible .func bpf_main()", "", 1);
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
