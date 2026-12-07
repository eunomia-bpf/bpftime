#!/usr/bin/env bash
# Timing for #1121: run vec_add_streams under the PR's trampoline and under
# master's, five times per configuration on the same GPU, and print the
# victim's elapsed_us for each run. Not part of the regular CI.
set -uo pipefail
ROOT="$(pwd)"
OUT="$ROOT/gpu-example-logs"
mkdir -p "$OUT"
export CUDA_HOME="${BPFTIME_CUDA_ROOT:-/usr/local/cuda}"
export NVCC="$CUDA_HOME/bin/nvcc"
RESULTS="$OUT/timing.tsv"
printf 'variant\tconfig\trun\telapsed_us\tmax_calls\n' > "$RESULTS"

run_variant() {
  local variant="$1"
  make -C example/gpu/cudagraph clean >/dev/null
  make -C example/gpu/cudagraph -j || exit 1
  for cfg in "4 50" "1 200"; do
    for i in 1 2 3 4 5; do
      local name="bench-${variant}-${cfg// /x}-$i"
      GPU_EXAMPLE_NAME="$name" GPU_EXAMPLE_PATH=cudagraph \
        GPU_EXAMPLE_EXECUTABLE=./cuda_probe \
        GPU_EXAMPLE_VICTIM="./vec_add_streams $cfg" \
        GPU_EXAMPLE_EXPECTED="calls:" GPU_EXAMPLE_MODE=two-process \
        bash .github/script/run_gpu_example.sh || true
      mkdir -p "$OUT/$name"
      cp server.log client.log "$OUT/$name/" 2>/dev/null || true
      local us max
      us="$(grep -oE 'elapsed_us=[0-9]+' client.log | tail -n 1 | cut -d= -f2)"
      max="$(grep -oE 'calls: [0-9]+' server.log | awk '{print $2}' | sort -n | tail -n 1)"
      printf '%s\t%s\t%s\t%s\t%s\n' "$variant" "$cfg" "$i" "${us:-none}" "${max:-none}" >> "$RESULTS"
    done
  done
}

run_variant pr
git checkout origin/master -- attach/nv_attach_impl/trampoline/default_trampoline.cu attach/nv_attach_impl/trampoline_ptx.h
cmake --build build --config Debug --target bpftime-agent bpftime-syscall-server -j"$(nproc)" || exit 1
run_variant master
nvidia-smi -L
column -t -s $'\t' "$RESULTS"
cat "$RESULTS" >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
