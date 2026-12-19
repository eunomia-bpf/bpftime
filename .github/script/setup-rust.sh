#!/bin/sh
# Provision the pinned Rust toolchain used to build the dependency-free
# #![no_std] runtime crate (runtime/Cargo.toml -> libbpftime_runtime_rs.a).
#
# Idempotent: GitHub-hosted Ubuntu/macOS runners already ship rustup, while the
# Linux CI containers do not, so bootstrap rustup only when it is missing. The
# minimal profile keeps the download small; the crate has zero dependencies and
# always builds with `cargo --offline`.
# Written for POSIX /bin/sh (the CI containers run steps with dash, which has no
# `pipefail`); avoid bash-only syntax so `sh setup-rust.sh` works everywhere.
set -eu
# Cross-compilation jobs export BPFTIME_RUST_TARGETS (space-separated rustc
# target triples, e.g. "riscv64gc-unknown-linux-gnu") so the matching std is
# installed; the host target is always available from the toolchain itself.

BPFTIME_RUST_VERSION="${BPFTIME_RUST_VERSION:-1.85.0}"

if ! command -v rustup >/dev/null 2>&1; then
	echo "rustup not found; bootstrapping via https://sh.rustup.rs"
	# Bare CI images (e.g. debian:12) ship neither rustup nor a downloader,
	# so install curl through the distro package manager when both are absent.
	if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
		if command -v apt-get >/dev/null 2>&1; then
			apt-get update
			apt-get install -y --no-install-recommends ca-certificates curl
		elif command -v dnf >/dev/null 2>&1; then
			dnf install -y curl
		elif command -v yum >/dev/null 2>&1; then
			yum install -y curl
		else
				echo "setup-rust: curl or wget is required to install rustup" >&2
				exit 1
		fi
	fi
	if command -v curl >/dev/null 2>&1; then
		curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup-init.sh
	else
		wget -qO /tmp/rustup-init.sh https://sh.rustup.rs
	fi
	# --no-modify-path keeps rustup from editing shell rc files (some runners
	# make ~/.config/powershell read-only); PATH is exported below instead.
	sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain none --no-modify-path
	rm -f /tmp/rustup-init.sh
fi

# Make the cargo bin dir available to later CI steps even when this script runs
# in a fresh shell that has not sourced $HOME/.cargo/env.
export PATH="$HOME/.cargo/bin:$PATH"

rustup toolchain install "$BPFTIME_RUST_VERSION" --profile minimal
# Set the runner-wide default so the choice holds regardless of the working
# directory CMake invokes cargo from (the runtime/ subdirectory).
rustup default "$BPFTIME_RUST_VERSION"

for target in ${BPFTIME_RUST_TARGETS:-}; do
	rustup target add "$target"
done

if [ -n "${GITHUB_PATH:-}" ]; then
	echo "$HOME/.cargo/bin" >>"$GITHUB_PATH"
fi

rustc --version
cargo --version
rustup target list --installed
