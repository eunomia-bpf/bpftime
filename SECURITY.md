# Security policy

Please report suspected memory corruption, incorrect control flow, unsafe
reclamation or disclosure of process data privately through
[GitHub security advisories](https://github.com/eunomia-bpf/bpftime-inline-hook/security/advisories/new).
If private reporting is unavailable, open a public issue requesting a private
contact without including technical details.

Include the revision, architecture, kernel, loader, attachment mode and a
minimal example using a disposable test process. Describe expected behavior,
observed behavior and whether callers or pending returns were active. Omit
credentials, proprietary binaries, process dumps and unrelated addresses.

## Trust boundary

Use the library only inside a process you control. The caller owns the code,
module lifetimes, slot binding, callback behavior and final quiescence. The
library assumes a stable loader list and valid mapped ELF headers. It cannot
isolate an untrusted callback. Live inline patching briefly requires writable
executable target pages. Use the quiescent mode or a suitable data slot when
the host forbids that transition.

Review the [integration requirements](docs/bpftime-integration.md) and
[verification scope](docs/verification.md) before deployment. Test fixes on
the current main branch and on the affected architecture.
