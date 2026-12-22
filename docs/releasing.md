# Releasing verihook

## One-time setup

For the first release, set the repository secret `CARGO_REGISTRY_TOKEN` to a
crates.io token that can publish new crates. Once both names exist, configure
[Trusted Publishing](https://crates.io/docs/trusted-publishing) in the settings
of **each** crate, `verihook-core` and `verihook`. Select GitHub, owner
`eunomia-bpf`, repository `verihook`, workflow `release.yml`, and leave the
environment blank. Remove the token secret to use short-lived OIDC credentials.
A configured token always takes precedence.

Optionally set `HOMEBREW_TAP_TOKEN` to a token with permission to push contents
to the default branch of `eunomia-bpf/homebrew-tap`. Without it the formula
update is skipped. The workflow renders `Formula/verihook.rb` from the four
published checksums.

## Cut a release

1. Set matching versions in `core/Cargo.toml` and `ffi/rust/Cargo.toml`.
   Update the workspace core dependency, the C library and CMake versions,
   installation examples and `Cargo.lock`. Commit and wait for CI.
2. Run `./tests/package.sh` on a clean checkout. It packages both crates together
   and builds and tests them outside the workspace. The runtime uses the
   unpacked core through a temporary Cargo patch.
3. To rehearse, run **Release** manually on the release commit with version
   `vX.Y.Z` and **dry_run** enabled. This uploads SDK artifacts only.
4. Tag the tested commit and push the tag, for example
   `git tag v0.1.0 && git push origin v0.1.0`. Manual runs publish by default.
   Use the same tag and commit when retrying a partial release.

The workflow builds `verihook-vX.Y.Z-<target>.tar.gz` for
`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`,
`x86_64-apple-darwin` and `aarch64-apple-darwin`. Linux AArch64 requires LSE.
It publishes the core before the runtime and skips versions already on crates.io.
Check the release assets and `SHA256SUMS`, the four public download tests and,
when enabled, `brew test eunomia-bpf/tap/verihook`.
