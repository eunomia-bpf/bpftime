// SPDX-License-Identifier: MIT
use crate::Result;
use std::{collections::BTreeMap, fmt::Write, str::FromStr};

pub enum Json<'a> {
    Object(BTreeMap<String, Json<'a>>),
    Array(Vec<Json<'a>>),
    Text(String),
    Number(&'a str),
    Bool(bool),
    Null,
}

use Json::*;
impl<'a> Json<'a> {
    pub fn get(&self, key: &str) -> Option<&Self> {
        let Object(map) = self else { return None };
        map.get(key)
    }
    pub fn field(&self, key: &str) -> Result<&Self> {
        self.get(key)
            .ok_or_else(|| format!("missing key: {key}").into())
    }
    pub fn text(&self, key: &str) -> Result<&str> {
        match self.field(key)? {
            Text(val) if !val.contains('\0') => Ok(val),
            _ => Err(format!("invalid string for {key}").into()),
        }
    }
    pub fn integer<T: FromStr>(&self) -> Result<T> {
        let Number(raw) = self else {
            return Err("expected an integer".into());
        };
        raw.parse().map_err(|_| "integer out of range".into())
    }
    pub fn num<T: FromStr>(&self, key: &str) -> Result<T> {
        self.field(key)?.integer()
    }
    pub fn optional<T: FromStr + Default>(&self, key: &str) -> Result<T> {
        self.get(key).map_or(Ok(T::default()), Self::integer)
    }
    pub fn parse(input: &'a str) -> Result<Self> {
        let mut parser = Parser(input.trim_start_matches('\u{feff}'));
        let val = parser.value(0)?;
        ensure!(parser.rest().is_empty(), "trailing JSON input");
        Ok(val)
    }
}

// Snapshots contain only objects with fixed ASCII keys and scalar values.
pub fn quote(text: &str) -> String {
    let mut out = String::from('"');
    for ch in text.chars() {
        match "\"\\\n\r\t\x08\x0c".find(ch) {
            Some(idx) => out.extend(['\\', b"\"\\nrtbf"[idx] as char]),
            None if ch < ' ' => _ = write!(out, "\\u{:04x}", ch as u32),
            None => out.push(ch),
        }
    }
    out.push('"');
    out
}

struct Parser<'a>(&'a str);
impl<'a> Parser<'a> {
    fn rest(&mut self) -> &'a str {
        self.0 = self.0.trim_start_matches([' ', '\t', '\n', '\r']);
        self.0
    }
    fn take(&mut self, prefix: &str) -> bool {
        let Some(tail) = self.0.strip_prefix(prefix) else {
            return false;
        };
        self.0 = tail;
        true
    }
    fn next(&mut self) -> Result<char> {
        let ch = self.0.chars().next().ok_or("unexpected end of JSON")?;
        self.0 = &self.0[ch.len_utf8()..];
        Ok(ch)
    }
    fn hex(&mut self) -> Result<u16> {
        let hex = self.0.get(..4).ok_or("short unicode escape")?;
        ensure!(!hex.starts_with('+'), "bad unicode escape");
        self.0 = &self.0[4..];
        Ok(u16::from_str_radix(hex, 16)?)
    }
    fn string(&mut self) -> Result<String> {
        ensure!(self.take("\""), "expected JSON string");
        let esc = b"\"/\\\n\t\r\x0c\x08";
        let mut text = String::new();
        loop {
            text.push(match self.next()? {
                '"' => return Ok(text),
                '\0'..='\x1f' => return Err("control character in string".into()),
                '\\' => match self.next()? {
                    'u' => {
                        let mut units = [self.hex()?, 0];
                        if (0xd800..=0xdbff).contains(&units[0]) && self.take("\\u") {
                            units[1] = self.hex()?;
                        }
                        char::decode_utf16(units).next().unwrap()?
                    }
                    ch => esc["\"/\\ntrfb".find(ch).ok_or("bad escape")?] as char,
                },
                ch => ch,
            });
        }
    }
    fn digits(&mut self) -> Result<()> {
        let len = self.0.len();
        self.0 = self.0.trim_start_matches(|ch: char| ch.is_ascii_digit());
        ensure!(len != self.0.len(), "expected digit");
        Ok(())
    }
    fn value(&mut self, depth: usize) -> Result<Json<'a>> {
        ensure!(depth <= 64, "JSON nesting is too deep");
        let input = self.rest();
        let object = self.take("{");
        if object || self.take("[") {
            let end = if object { "}" } else { "]" };
            let (mut map, mut items) = (BTreeMap::new(), Vec::new());
            self.rest();
            while !self.take(end) {
                if !map.is_empty() || !items.is_empty() {
                    ensure!(self.take(","), "expected comma");
                    self.rest();
                }
                if object {
                    let key = self.string()?;
                    self.rest();
                    ensure!(self.take(":"), "expected colon");
                    let val = self.value(depth + 1)?;
                    ensure!(map.insert(key, val).is_none(), "duplicate JSON object key");
                } else {
                    items.push(self.value(depth + 1)?);
                }
                self.rest();
            }
            return Ok(if object { Object(map) } else { Array(items) });
        }
        match input.as_bytes().first() {
            Some(b'"') => return self.string().map(Text),
            _ if self.take("true") => return Ok(Bool(true)),
            _ if self.take("false") => return Ok(Bool(false)),
            _ if self.take("null") => return Ok(Null),
            _ => {}
        }
        self.take("-");
        if !self.take("0") {
            self.digits()?;
        }
        if self.take(".") {
            self.digits()?;
        }
        if self.take("e") || self.take("E") {
            _ = self.take("+") || self.take("-");
            self.digits()?;
        }
        let num = &input[..input.len() - self.0.len()];
        Ok(Number(if num == "-0" { "0" } else { num }))
    }
}
