## Requirement Source (Verbatim Human Quote)

<!-- Required as the VERY FIRST section of every pull request, above every other section. Quote the human author or maintainer who requested this change verbatim in a Markdown blockquote (`> ...`); link a public issue, discussion, or comment if one exists. A verbatim human quote without a public link (including one phrased as a question from direct discussion) is valid and should not block review. Never substitute AI-generated summaries, paraphrases, or automated closing comments for the human words. The only exception is a purely autonomous crash/race/CI fix with zero behavior or scope expansion: write `Autonomous bug fix (no new requirement)` and attach the concrete failing command, test, or error log that proves it. -->

## Real-World Trigger & Reproduction

<!-- Required: cite the workload, issue, failing test, error log or measured bottleneck that triggered this change. A defense for an edge case that no real workload has shown needs a maintainer's agreement first. -->

## Description

**Problem statement**:

<!-- State the exact reproduced bug, failure symptom, or missing capability this PR solves. Cite the failing command, test, workload, or issue. -->

**Necessity & why existing primitives are insufficient**:

<!-- Explain the root cause and why existing OS/kernel/libc/Boost/bpftime primitives or configuration cannot solve it directly. Do not hand-roll replacements for standard primitives without proving they fail here. -->

**Scope & diff size (`prod +X/-Y`, `test +A/-B`, `doc +C/-D`)**:

<!-- Keep to one independent root cause or cohesive capability (~50-100 prod lines target where feasible). Confirm zero unrelated refactors, speculative abstractions, or extra bundled changes. -->

<!-- Related issue or discussion, if one exists. An issue is not required before opening a pull request. -->

## Mechanisms & Simplicity

- **Mechanism introduced**:
- **Measured value and real benefit**:
- **Simpler alternatives considered (and why ruled out)**:

## Type of change

<!-- Delete options that are not relevant. -->

- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New feature (non-breaking change which adds functionality)
- [ ] Refactor / cleanup (simplifies or reduces code without changing behavior)
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [ ] Documentation update

## How Has This Been Tested?

<!-- Describe the build, unit tests, and integration tests you ran to verify your changes. -->

**Test Configuration**:

- OS / Kernel:
- Arch:
- Toolchain / Compiler:
- Build options (e.g. LLVM / CUDA / Frida / syscall-server):

## Benchmark and performance impact

<!-- Required for every pull request. -->

**Performance impact analysis**:

<!-- Which hot paths does this change touch (uprobe/syscall callbacks, BPF helpers, map, ring buffer and perf event operations, attach/detach, agent startup under LD_PRELOAD)? What does it add or remove on them: instructions, atomics, locks, allocations, syscalls? If it touches none of them, name the paths you checked and why they are unaffected. -->

**Benchmark** (master vs. this PR, same machine and build options; include a run with several threads or processes when the change touches a lock or shared state):

| Benchmark | master | this PR | change |
| --- | --- | --- | --- |
|  |  |  |  |

- Command(s):
- Machine (CPU, cores) and runs per measurement:

## Checklist

<!-- Every checkbox must be checked before merge. If a conditional item does not apply, check the box and state the reason inline, e.g. `(N/A: ...)`. -->

- [ ] Requirement source & intent alignment: the Requirement Source section at the top quotes the human author/maintainer verbatim (or cites concrete autonomous bug-fix evidence), and the diff strictly matches that intent with no unrequested scope expansion
- [ ] Mechanism value & simpler alternative check: the Mechanisms & Simplicity section above justifies every introduced mechanism with measured value and confirms no simpler single-source alternative exists (no unnecessary caches, copies, or cross-layer data passing)
- [ ] My code follows the style guidelines and `AGENTS.md` of this project
- [ ] Single responsibility (one PR, one thing): addresses one independent root cause or cohesive capability without bundling orthogonal changes ("A and B")
- [ ] Necessity proven: explicitly stated the reproduced problem, why existing OS/library/runtime primitives cannot solve it directly, and exact `prod / test / doc` line deltas with zero extra baggage
- [ ] Real-world trigger proven: the Real-World Trigger & Reproduction section above cites an observed failure, workload, benchmark bottleneck or maintainer request, not an edge case that no real workload has shown
- [ ] I have performed a self-review of my own code and my changes generate no new warnings
- [ ] No over-engineering: smallest necessary diff (~50-100 prod lines target where feasible), no speculative abstractions, unrequested teardown/GC state machines without a production caller, test-only IPC/control-plane backdoors, parallel rewrites of already-idempotent functions, unused config knobs, or unnecessary new `.so` libraries
- [ ] Anti-ratchet simplicity: no persistent cache, hash table, or cross-call state machine unless a measured end-to-end bottleneck proves a stateless fix is too slow; when review finds edge cases in a cache/state machine this PR adds, delete it and fall back to the stateless implementation instead of piling on flags, arrays, or edge-case tests
- [ ] No over-testing, no unnecessary new test files, and no unnecessary mock tests: fold new cases into existing test files unless strictly required or a new production code file is created; keep regression tests concise and real (no fake CLI/script stubs, script slicing, source-regex assertions, or mock scaffolding where real components can run); cleanup/removal PRs must be net-negative lines with zero tombstone tests, and no unit tests purely for config/flag/env defaults or parsing; delegate general BPF/map/helper correctness to upstream Linux kernel selftests / bpf_conformance / bcc tools instead of hand-writing large custom test suites
- [ ] Test leanliness: no copy-pasted test harness block over 30 lines between cases (extract a shared helper in the existing test file), and the test diff stays proportional to the production diff
- [ ] Reverses no entry in `DECISIONS.md`; adds no cross-process lock primitive or wrapper outside `runtime/include/robust_shm_mutex.hpp`; any new lock, new lock callsite, lock policy change, new mechanism (shared-memory layout or attach path, thread, constructor, environment variable, protocol), or change over ~100 production lines records its reason and the maintainer's agreement in the pull request (an existing approval in an issue or pull-request comment may be linked)
- [ ] If touching `runtime/` or `attach/`: verified `LD_PRELOAD` safety redlines and hot-path "Four Zeros" (zero libc heap alloc / no `__cxa_atexit` static heap containers, zero dynamic Boost SHM alloc, zero non-robust cross-process locks, zero unapproved active syscalls, zero internal `errno` writes and zero host `errno` save/restore wrappers; `O_CLOEXEC`; static TLS guard; silent stdio; fail-open)
- [ ] All BPF print helpers (`bpf_trace_printk`, `bpf_trace_vprintk`, GPU helper `puts`) publish into the lock-free shared-memory trace pipe ring buffer with no host `stdout`/`stderr` writes, FIFO/files, heap buffers, or locks — even when no `bpftime trace` reader is attached; messages with no ring available are dropped silently, and `bpftime trace` (no command) is the only process printing them on its own stdout
- [ ] I have filled in the benchmark and performance impact section above with measured numbers
- [ ] New and existing unit tests pass locally with my changes
- [ ] I have made corresponding changes to the documentation where applicable
