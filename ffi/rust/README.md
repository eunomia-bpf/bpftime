# verihook

A `no_std` callback runtime for Linux and macOS on x86-64 and AArch64.
Building requires a C preprocessor. The caller supplies the panic handler in
`no_std` builds. Read the [examples](https://github.com/eunomia-bpf/verihook#quickstart)
and [safety contract](https://github.com/eunomia-bpf/verihook/blob/main/docs/bpftime-integration.md)
before attaching callbacks or reclaiming sites.
