## NV PTX Passes - How to Run End-to-End

This guide demonstrates how to trigger the `nv_attach_impl` fatbin processing workflow on an existing CUDA example. The process involves extracting PTX, serially executing external passes, adding a trampoline, and repackaging the fatbin with `nvcc`.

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
- Builds `bpftime` with the flags `-DBPFTIME_ENABLE_CUDA_ATTACH=ON` and `-DBPFTIME_CUDA_ROOT`.
- Builds the `cuda_probe` and `vec_add` examples located in `example/gpu/cuda-counter`.
- Starts the server (with syscall-server preloaded).
- Runs `vec_add` with the agent preloaded, which triggers the CUDA fatbin registration.
- Inspects the output files `main.ptx` (after serial execution of external passes) and `out.fatbin` (the repackaged result) in the `/tmp/bpftime-recompile-nvcc` directory.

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
  - Check the shared libraries under `build/attach/nv_attach_impl/pass/`. Each target has its own directory containing `lib<target>.so`.
  - The targets are `ptxpass_kprobe_entry`, `ptxpass_kretprobe` and `ptxpass_kprobe_memcapture`. Set `BPFTIME_PTXPASS_LIBRARIES` to a colon-separated list of library paths to override them.

### Pass interface

The host loads each library and calls `print_config(int length, char *out)` to discover its attach type and inclusion and exclusion patterns. The bundled defaults live in `pass/src/lib.rs`.

`process_input(const char *input, int length, char *out)` accepts a NUL-terminated JSON request. The `input` object carries `full_ptx`, `to_patch_kernel`, `global_ebpf_map_info_symbol` and `ebpf_communication_data_symbol`. The top-level `ebpf_instructions` array stores each instruction as unsigned `upper_32bit` and `lower_32bit` fields.

On success the pass returns zero and writes a JSON object with `output_ptx` and `modified`. The buffer length includes the terminating NUL. The host retries truncated output with a larger buffer.
