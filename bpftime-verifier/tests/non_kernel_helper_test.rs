use bpftime_verifier::{set_helpers, verify, Argument::*, Prototype, Return};

#[test]
fn custom_helper() {
    let helper = Prototype {
        name: c"my_helper".into(),
        result: Return::Integer,
        args: [Anything, Unused, Unused, Unused, Unused],
    };
    set_helpers([(100001, Some(helper))]);
    verify(&[0x1000001b7, 0x186a100000085, 0x95], c"uprobe/read").expect("verify");
}
