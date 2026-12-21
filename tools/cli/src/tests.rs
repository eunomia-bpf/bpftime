// SPDX-License-Identifier: MIT
use super::*;

#[test]
fn parser_parity() {
    for (line, sub) in [
        ("attach 123 --help", "attach"),
        ("trace --pid --help", "trace"),
        ("start -sh", "start"),
    ] {
        let args: Vec<_> = line.split_whitespace().map(OsString::from).collect();
        assert_eq!(parse(&args).unwrap().output, Some(usage(sub)), "{line}");
    }
    let help = parse(&["-i".into(), "--help".into()]).map(|o| o.output);
    assert_eq!(help.is_ok(), var_os("HOME").is_some());
    assert_eq!(default_install(OsString::new()), Path::new("/.bpftime"));
    for value in ["-00.5", "-00e1", "-01E-2"] {
        let args = ["trace", "--pidof", value].map(OsString::from);
        assert_eq!(parse(&args).unwrap().comm, value);
    }
    assert!(option("-00".as_ref()));
    assert_eq!(number("0b10".as_ref()), Ok(2));
    assert_eq!(number("0X10".as_ref()), Ok(16));
    assert!(number("+1".as_ref()).is_err());
    let args = ["load".into(), "--no-jit=true".into()];
    let opts = parse(&args).unwrap();
    assert_eq!(opts.vars, [("BPFTIME_DISABLE_JIT", "true".into())]);
    assert_eq!(opts.args, [OsStr::new("true")]);
}

#[test]
fn process_creation_errors() {
    use io::ErrorKind::*;
    for kind in [WouldBlock, OutOfMemory] {
        assert_eq!(spawn_error(&Command::new("test"), kind.into()), 1);
    }
}
