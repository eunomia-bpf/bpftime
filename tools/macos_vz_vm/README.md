# bpftime macOS Virtualization.framework launcher

Rootless ARM64 Ubuntu 24.04 VM tooling for running unmodified Linux eBPF tools (`bpftrace`, BCC, `libbpf`, OpenTelemetry eBPF profiler) on Apple Silicon macOS against native macOS processes through the `BPFTIME_REMOTE_HOST` bridge. State lives under `$HOME/.bpftime/macos-vm` (`BPFTIME_VM_DIR`): NAT virtio networking, host `/Users` shared at the same path via virtiofs, `disk.raw.lock` serializing concurrent `setup`/`run`, direct kernel boot when `vmlinuz` + `initrd.img` exist, otherwise EFI boot with a recreated NVRAM store.

## Build & start

```bash
cd tools/macos_vz_vm
/usr/bin/swiftc -O bpftime_vz.swift -o bpftime-vz -framework Virtualization
codesign --sign - --entitlements entitlements.plist --force bpftime-vz
./bpftime-vz setup    # download + SHA-256 verify image, SSH key and cloud-init seed
./bpftime-vz run      # boot VM (--vm-dir DIR --memory-gb N --cpus N); writes vm-info.json
./bpftime-vz ip       # re-discover the guest IP if discovery timed out
```

Keep `bpftime-vz run` alive in a separate terminal; `bpftime-macos` never starts or stops the VM. It syncs the repo into the VM, installs build dependencies, builds `bpftime-syscall-server`, mounts virtiofs, starts `bpftime-remote-host`, then runs the requested Linux tool with the bridge environment exported (`tools/macos_vz_vm/bpftime-macos execsnoop`, or `... --rebuild bpftrace --version`). Overrides: `BPFTIME_VM_DIR`, `BPFTIME_BUILD_DIR`, `BPFTIME_REMOTE_PORT` (default `49512`), `BPFTIME_MACOS_SUDO=1|0|auto`, `BPFTIME_GO_SECCOMP`. The OpenTelemetry runner [`run-macos.sh`](../../example/otel-ebpf-profiler/scripts/run-macos.sh) also needs `OTEL_COLLECTOR_BIN` pointing at a dynamic arm64 Linux `otelcol-ebpf-profiler` binary visible in the VM (steps in the [example README](../../example/otel-ebpf-profiler/README.md)); it errors clearly when unset.

## Access control

Both entry points bind `bpftime-remote-host` strictly to `--bind <gateway-ip>` (the VZ NAT gateway from `vm-info.json`, never `0.0.0.0`), and require a 256-bit hex session token in a `0600` file (`--token-file`), staged into a per-invocation `0600` guest file over SSH stdin and exported as `BPFTIME_REMOTE_TOKEN` (never passed in SSH or shell argv).

## Companion components

This directory is only the host/VM convenience layer. A full cross-end run also needs: the Darwin `libbpftime-agent.dylib` preload constructor, in `master` (#1143) at `build/runtime/agent/libbpftime-agent.dylib`, injected into the native Mach-O victim with `DYLD_INSERT_LIBRARIES`; `bpftime-remote-host`, the VZ-NAT-gateway host daemon not yet in `master` (#1017), without which `bpftime-macos` fails clearly; and a guest `libbpftime-syscall-server.so` remote client honoring `BPFTIME_REMOTE_HOST`/`BPFTIME_REMOTE_TOKEN`, not in `master` and carried by no open pull request yet — without it the guest `LD_PRELOAD` server ignores `BPFTIME_REMOTE_HOST`, so neither entry point reaches the macOS target.
