## NV PTX Passes - How to Run End-to-End

This guide demonstrates how to trigger the `nv_attach_impl` fatbin processing workflow on an existing CUDA example. The process extracts PTX, applies the built-in passes, adds a trampoline, and compiles the patched source in process.

### Prerequisites
- CUDA is installed (e.g., in `/usr/local/cuda-12.6`).
- `nvcc` and `cuobjdump` are available in your PATH.

### Build and Run (Automated Script)

```bash
# Optional: Specify the CUDA installation path
export BPFTIME_CUDA_ROOT=/usr/local/cuda-12.6

# Run the script (this will automatically build and run the server/client)
bash example/gpu/cuda-counter/run_nv_ptx_passes.sh
```

**Script Steps:**
- Builds `bpftime` with `make release FEATURES=cuda,llvm-aot` and the selected CUDA root.
- Builds the `cuda_probe` and `vec_add` examples located in `example/gpu/cuda-counter`.
- Starts the server (with syscall-server preloaded).
- Runs `vec_add` with the agent preloaded, which triggers the CUDA fatbin registration.
- Inspects the output files `main.ptx` (after the built-in passes) and `out.fatbin` (when fatbin repackaging is enabled) in the `/tmp/bpftime-recompile-nvcc` directory.

### Expected Results
- The `vec_add` program should run and produce its normal output; CUDA events should be observable in the server-side logs.
- The file `/tmp/bpftime-recompile-nvcc/main.ptx` should exist and contain the following:
  - A `.func __probe_func__<kernel>` definition.
  - A `call __probe_func__<kernel>;` instruction inside the target kernel's body.
  - If memory capture attach is enabled, a `.func __memcapture__N` definition and a corresponding `call __memcapture__N;` instruction will be present.
  - The file should **not** contain any temporary registers like `%ptxpass_*`, `mov.u64 %..., %globaltimer;` instructions, or any injected marker comments (as these should have been removed).
- The file `/tmp/bpftime-recompile-nvcc/out.fatbin` should exist and be non-empty (indicating it has been repackaged by `nvcc`).

### Troubleshooting
- If `/tmp/bpftime-recompile-nvcc/main.ptx` is not generated:
  - Check the selected pass and its diagnostics in the host log. Pass selection uses the attach type and kernel name, and the bundled implementations live in `pass/src/lib.rs`.

### Pass interface

The host selects a built-in pass from the attach type and kernel name. The default pass implementations live in `pass/src/lib.rs`.

`ptx_pass` receives PTX bytes, the target kernel name, and the eBPF instruction words as typed arguments. It writes modified PTX through the supplied output callback and returns `0` for no modification, `1` for a successful modification, or `-1` on failure. No serialized request or response crosses the attach boundary.
