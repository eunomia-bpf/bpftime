# Runtime contributor checklist

Read the [repository rules](../AGENTS.md) first. Use the
[runtime design](README.md) for ownership, layering and host safety.
Check [maintainer decisions](../DECISIONS.md) for the relevant history.

## Before editing

- Identify the caller, the bytes it needs and their lifetime.
- Look for state or work to delete before adding storage or synchronization.
- Separate the design target from current behavior. Check actual callers
  before changing an address, layout or failure sentinel.

## During implementation

- Keep imports directed toward lower layers. Use Rust calls internally
  and keep the public C boundary in `src/ffi.rs`.
- Keep backend-specific behavior in its backend.
- Use checked views for shared storage. Explain bounds, alignment,
  publication order and the point at which readers have quiesced.
- Prefer lock-free operations. Follow the existing SHM acquisition policy
  and trace the failure path for contention and owner death.
- Check thread ownership, event lifetime, reentry and child reset together.
- Keep callbacks allocation-free, panic-free and silent. Preserve host
  `errno`, signals and the calling convention. Fail open on tracing errors.

## Before submitting

- Compare total `unsafe` use and raw pointers across all affected modules.
  State which caller obligations disappeared.
- Run the relevant [validation commands](README.md#build-and-validation).
  Exercise the actual boundary changed and report observed results.
- Update the design in `runtime/README.md` when the contract or baseline
  changes. Keep this checklist short and link to the owning document.
