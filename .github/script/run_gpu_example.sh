#!/usr/bin/env bash
# Runs one GPU example the way its README describes (server and victim,
# direct run, late attach, or two concurrent victims) and checks its
# output. Called by
# run_gpu_examples.py for each example from the repository root, with
# GPU_EXAMPLE_NAME, GPU_EXAMPLE_PATH, GPU_EXAMPLE_EXECUTABLE,
# GPU_EXAMPLE_VICTIM, GPU_EXAMPLE_EXPECTED and GPU_EXAMPLE_MODE set and
# bpftime built in target/release/. Writes server.log, client.log and tool.log in
# the repository root.
set -euo pipefail
ROOT_DIR=$(pwd)
EXAMPLE_DIR="$ROOT_DIR/example/gpu/${GPU_EXAMPLE_PATH}"
BUILD_DIR="$ROOT_DIR/target/release"
SERVER_SO="$BUILD_DIR/libbpftime-syscall-server.so"
AGENT_SO="$BUILD_DIR/libbpftime-agent.so"
EXE_REL="${GPU_EXAMPLE_EXECUTABLE}"
VICTIM_REL="${GPU_EXAMPLE_VICTIM}"
EXPECTED="${GPU_EXAMPLE_EXPECTED}"
EXAMPLE_NAME="${GPU_EXAMPLE_NAME}"
EXAMPLE_MODE="${GPU_EXAMPLE_MODE}"
CLIENT_TIMEOUT=30
BPFTIME_CLI="$BUILD_DIR/bpftime"
BPFTIMETOOL="$BUILD_DIR/bpftimetool"
export SPDLOG_LEVEL=info
export BPFTIME_LOG_LEVEL=INFO
export CUDA_LAUNCH_BLOCKING=0
export CUDA_MODULE_LOADING=LAZY
export BPFTIME_GLOBAL_SHM_NAME="bpftime_maps_shm_${EXAMPLE_NAME}"
# GPU per-thread map sizing (some examples are memory-sensitive).
GPU_THREAD_COUNT=8192
case "$EXAMPLE_NAME" in
  kernelretsnoop) GPU_THREAD_COUNT=10 ;;       # per README: avoid bad_alloc
  threadhist) GPU_THREAD_COUNT=524288 ;;       # per README: allow large thread id space
  kernel_trace) GPU_THREAD_COUNT=4096 ;;       # kernel_trace vec_add launches 32*128=4096 threads
esac
export BPFTIME_MAP_GPU_THREAD_COUNT="$GPU_THREAD_COUNT"
export LD_LIBRARY_PATH="$BUILD_DIR:${LD_LIBRARY_PATH:-}"
# Resolve the bundled passes relative to this checkout.
export BPFTIME_PTXPASS_LIBRARIES="$BUILD_DIR/libptxpass_kprobe_entry.so:$BUILD_DIR/libptxpass_kretprobe.so:$BUILD_DIR/libptxpass_kprobe_memcapture.so"
export BPFTIME_PTX_COMPILER_LIB="$BUILD_DIR/libnv_attach_impl_ptx_compiler.so"

dump_logs() {
  for f in "$@"; do
    echo "--- $f (tail) ---"
    tail -n 200 "$f" || true
  done
}

start_bg() {
  local log="$1"
  local wait_s="$2"
  local label="$3"
  shift 3
  # exec replaces the subshell so STARTED_PID is the target binary PID.
  (cd "$EXAMPLE_DIR" && exec "$@") > "$ROOT_DIR/$log" 2>&1 &
  STARTED_PID=$!
  echo "$label PID: $STARTED_PID"
  if [ "$wait_s" -gt 0 ]; then
    sleep "$wait_s"
    if ! kill -0 "$STARTED_PID" 2>/dev/null; then
      echo "$label crashed early. Showing $log tail:"
      tail -n 200 "$log" || true
      exit 1
    fi
  fi
}

# Reap with a script-level bound: only wait once the process is
# observed dead, so an uninterruptible victim cannot stall the job
# past the teardown window. If it survives the grace period the
# SIGKILL did not take effect, which is a real failure rather than
# an intended teardown — do not fabricate a passing 137.
reap_pid() {
  local pid="$1"
  local label="$2"
  local grace=0
  REAP_KILLED=0
  # Only treat the victim's 137 as the intended teardown if it was
  # still alive when we killed it. A process that already died (for
  # example an OOM SIGKILL) must not be excused just because 137
  # matches the teardown code.
  if kill -0 "$pid" 2>/dev/null; then
    kill -9 "$pid" 2>/dev/null || true
    REAP_KILLED=1
  fi
  while [ "$grace" -lt 10 ] && kill -0 "$pid" 2>/dev/null; do
    sleep 1
    grace=$((grace + 1))
  done
  if ! kill -0 "$pid" 2>/dev/null; then
    REAP_RC=0
    wait "$pid" 2>/dev/null || REAP_RC=$?
  else
    echo "FAILURE: $label still alive after teardown grace period"
    REAP_RC=1
  fi
}

# A 137 is accepted only when we verified the process was still alive and
# killed it as the intended timeout/teardown (killed=1). A 137 from an
# external OOM kill that happened on its own, or any other non-zero status,
# is a real failure and fails the case.
check_rc() {
  local label="$1"
  local rc="$2"
  local killed="$3"
  local log="$4"
  if [ -n "$rc" ] && [ "$rc" -ne 0 ] &&
     { [ "$rc" -ne 137 ] || [ "$killed" -ne 1 ]; }; then
    echo "FAILURE: $label exited unexpectedly with code $rc (intentional_kill=$killed)"
    tail -n 200 "$log" || true
    RESULT=1
  fi
}

df -h /dev/shm || true
# Best-effort cleanup in case a previous job was interrupted.
# Note: `pkill -f` matches argv only (not environment variables),
# so we must kill known binaries explicitly.
SERVER_BIN="$(basename "${EXE_REL%% *}")"
VICTIM_BIN="${VICTIM_REL:+$(basename "${VICTIM_REL%% *}")}"
for proc in atomizer kernel_trace gpu_shared_map threadscheduling cuda_probe threadhist directly_run kernelretsnoop launchlate mem_trace vec_add vec_add_graph cutlass_launch_counter cutlass_gemm "$SERVER_BIN" $VICTIM_BIN; do
  pkill -9 -x "$proc" 2>/dev/null || true
done
# Remove bpftime shared memory segments and semaphores
rm -f /dev/shm/bpftime* /dev/shm/sem.bpftime* || true
# Re-check after cleanup: lingering processes can keep shm pinned.
df -h /dev/shm || true
# ensure previous logs do not interfere
rm -f server.log client.log client2.log tool.log || true
: > server.log
: > client.log
: > tool.log

# tune shared memory size per example (ringbuf-heavy examples need more)
# 16MB is often too small once CUDA init + maps are involved.
SHM_MB=64
if [ "$EXAMPLE_NAME" = "kernel_trace" ]; then
  SHM_MB=256
fi
# Guard against small /dev/shm (common in containerized runners).
# If /dev/shm is smaller than requested, shared_memory_object::truncate()
# will fail with ENOSPC ("No space left on device").
AVAIL_MB=$(df --output=avail -m /dev/shm 2>/dev/null | tail -1 | tr -d ' ')
if [[ "${AVAIL_MB:-}" =~ ^[0-9]+$ ]] && [ "$AVAIL_MB" -gt 0 ]; then
  HEADROOM_MB=8
  MAX_MB=$((AVAIL_MB - HEADROOM_MB))
  if [ "$MAX_MB" -lt 32 ]; then
    echo "Not enough /dev/shm available: avail=${AVAIL_MB}MB (need at least 32MB)."
    df -h /dev/shm || true
    ls -lh /dev/shm | head -n 200 || true
    exit 1
  fi
  if [ "$SHM_MB" -gt "$MAX_MB" ]; then
    echo "Clamping BPFTIME_SHM_MEMORY_MB from $SHM_MB to $MAX_MB due to /dev/shm avail=${AVAIL_MB}MB"
    SHM_MB="$MAX_MB"
  fi
fi

# Default to "not an intentional teardown"; each victim path sets
# this to 1 only after confirming the process was alive and reaped
# by our own timeout/teardown. Initialized before the mode branches
# so the validation gate never sees a stale or post-branch reset.
CLIENT_KILLED_INTENTIONALLY=0
if [ "$EXAMPLE_MODE" = "direct-run" ]; then
  echo "Launching direct-run server with $SERVER_SO: $EXE_REL (BPFTIME_SHM_MEMORY_MB=$SHM_MB)"
  # Don't preload into the shell itself; only preload into the target binary.
  start_bg server.log 15 Server env BPFTIME_SHM_MEMORY_MB="$SHM_MB" BPFTIME_LOG_OUTPUT=console bash -lc "LD_PRELOAD=\"$SERVER_SO\" exec $EXE_REL"
  SERVER_PID=$STARTED_PID
  if [ ! -x "$BPFTIMETOOL" ]; then
    echo "bpftimetool not found at $BPFTIMETOOL"
    tail -n 200 server.log || true
    exit 1
  fi
  echo "Running bpftimetool run-on-cuda (GEMM) ..."
  set +e
  timeout -s SIGKILL ${CLIENT_TIMEOUT}s "$BPFTIMETOOL" run-on-cuda cuda__gemm 1 4 4 1 16 16 1 > tool.log 2>&1
  TOOL_RC=$?
  set -e
  sleep 5
elif [ "$EXAMPLE_MODE" = "dynamic-attach" ]; then
  if [ ! -x "$BPFTIME_CLI" ]; then
    echo "bpftime CLI not found at $BPFTIME_CLI"
    echo "--- target/release (ls) ---"
    ls -la "$BUILD_DIR" || true
    exit 1
  fi
  echo "Launching target (no preload): $VICTIM_REL"
  # Some CI environments restrict ptrace/Frida injection unless the
  # target explicitly allows it (e.g., yama ptrace_scope=1). The
  # dynamic_hook victim can opt-in via BPFTIME_ALLOW_PTRACE.
  start_bg client.log 5 Victim env BPFTIME_ALLOW_PTRACE=1 bash -lc "exec $VICTIM_REL"
  VICTIM_PID=$STARTED_PID
  echo "Launching bpftime trace (late attach): $EXE_REL (target pid=$VICTIM_PID)"
  start_bg server.log 0 Trace env BPFTIME_SHM_MEMORY_MB="$SHM_MB" BPFTIME_LOG_OUTPUT=console "$BPFTIME_CLI" trace --pid "$VICTIM_PID" $EXE_REL
  SERVER_PID=$STARTED_PID
  sleep 15
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    # Let trace handle detach/cleanup.
    kill -INT "$SERVER_PID" 2>/dev/null || true
    sleep 2
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
  wait "$SERVER_PID" 2>/dev/null || true
  unset SERVER_PID
  set +e
  reap_pid "$VICTIM_PID" victim
  CLIENT_RC=$REAP_RC
  CLIENT_KILLED_INTENTIONALLY=$REAP_KILLED
  set -e
else
  echo "Launching server with $SERVER_SO: $EXE_REL (BPFTIME_SHM_MEMORY_MB=$SHM_MB)"
  # Don't preload into the shell itself; only preload into the target binary.
  start_bg server.log 5 Server env BPFTIME_SHM_MEMORY_MB="$SHM_MB" BPFTIME_LOG_OUTPUT=console bash -lc "LD_PRELOAD=\"$SERVER_SO\" exec $EXE_REL"
  SERVER_PID=$STARTED_PID
  echo "Launching client with $AGENT_SO: $VICTIM_REL"
  set +e
  # two-agents starts a second concurrent victim against the same server:
  # the regression case for concurrent CUDA agents, where each agent must
  # use its own helper mailbox instead of one shared CommSharedMem.
  CLIENT_COUNT=1
  if [ "$EXAMPLE_MODE" = "two-agents" ]; then
    CLIENT_COUNT=2
    : > "$ROOT_DIR/client2.log"
  fi
  CLIENT_LOG_LEVEL=$SPDLOG_LEVEL
  if [ "$EXAMPLE_NAME" = "atomizer" ]; then
    # Leave room for probe output in the 64-slot ring while the server sleeps.
    CLIENT_LOG_LEVEL=warn
  fi
  CLIENT_LOGS=(client.log client2.log)
  CLIENT_PIDS=()
  for ((i = 0; i < CLIENT_COUNT; ++i)); do
    # Don't preload into the shell itself; only preload into the target binary.
    # Run it in the background and bound the window ourselves so an exit-137
    # caused by an external OOM kill (before the window elapses) is
    # distinguishable from our own timeout teardown.
    start_bg "${CLIENT_LOGS[$i]}" 0 "Client $i" env SPDLOG_LEVEL="$CLIENT_LOG_LEVEL" BPFTIME_LOG_OUTPUT=console bash -lc "LD_PRELOAD=\"$AGENT_SO\" exec $VICTIM_REL"
    CLIENT_PIDS+=("$STARTED_PID")
  done
  for ((elapsed = 0; elapsed < CLIENT_TIMEOUT; ++elapsed)); do
    ALIVE=0
    for pid in "${CLIENT_PIDS[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        ALIVE=1
      fi
    done
    if [ "$ALIVE" -eq 0 ]; then
      break
    fi
    sleep 1
  done
  reap_pid "${CLIENT_PIDS[0]}" "client 0"
  CLIENT_RC=$REAP_RC
  CLIENT_KILLED_INTENTIONALLY=$REAP_KILLED
  if [ "$CLIENT_COUNT" -gt 1 ]; then
    reap_pid "${CLIENT_PIDS[1]}" "client 1"
    CLIENT2_RC=$REAP_RC
    CLIENT2_KILLED_INTENTIONALLY=$REAP_KILLED
  fi
  set -e
  # Idle servers such as atomizer drain pending shared logs on normal exit.
  # Leave any server still running after two seconds to forced cleanup below.
  kill -TERM "$SERVER_PID" 2>/dev/null || true
  for ((i = 0; i < 20; ++i)); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      wait "$SERVER_PID" 2>/dev/null || true
      unset SERVER_PID
      break
    fi
    sleep 0.1
  done
fi

echo "Checking expected output: $EXPECTED"
# Aggregate failures into RESULT instead of aborting under set -e:
# the background server still needs cleanup below and all three logs
# are uploaded as artifacts. Start green; every check below only
# flips RESULT to 1, so a later check can never mask an earlier
# failure.
RESULT=0
# TOOL_RC is set only on the direct-run path: bpftimetool
# run-on-cuda is a finite workload wrapped in timeout, so any
# non-zero status - including 137 from a timeout SIGKILL on a hang
# - is a real failure even if tool.log contains the expected text.
if [ "${TOOL_RC:-0}" -ne 0 ]; then
  echo "FAILURE: bpftimetool run-on-cuda exited with code ${TOOL_RC}"
  tail -n 200 tool.log || true
  RESULT=1
fi
check_rc "victim/client" "${CLIENT_RC:-}" "${CLIENT_KILLED_INTENTIONALLY:-0}" client.log
# Same exit-code rule for the second concurrent victim (two-agents mode).
check_rc "second victim" "${CLIENT2_RC:-}" "${CLIENT2_KILLED_INTENTIONALLY:-0}" client2.log
LOG_FILES="server.log client.log tool.log"
if [ "$EXAMPLE_MODE" = "two-agents" ]; then
  LOG_FILES="$LOG_FILES client2.log"
  # Concurrent-agent regression: an illegal memory access or CUDA error in
  # either victim's log is a failure even when the expected server output
  # appeared, because that is exactly how the shared-mailbox bug showed up.
  if grep -Eiq "(illegal memory|CUDA error|cudaError)" client.log client2.log; then
    echo "FAILURE: CUDA/illegal-memory error in a victim log"
    dump_logs client.log client2.log
    RESULT=1
  fi
fi
# treat crashes as failure even if expected string appears
if grep -Eiq "(core dumped|Segmentation fault|Aborted)" $LOG_FILES; then
  echo "Detected crash in logs"
  dump_logs server.log client.log tool.log
  RESULT=1
else
  FOUND=1
  case "$EXAMPLE_NAME" in
    directly_run_on_gpu)
      # For GEMM, expect a non-zero fixed-point value after bpftimetool ran.
      if grep -Eq "GEMM C\\[0\\]=[1-9]" server.log; then
        FOUND=0
      fi
      ;;
    cutlass)
      # Counter prints periodically; require a non-zero count to ensure attachment worked.
      if grep -Eq "CUTLASS launches: [1-9]" server.log; then
        FOUND=0
      fi
      ;;
    cuda-counter)
      if grep -Fq "calls:" server.log || grep -Fq "C[0] =" client.log || grep -Fq "C[1] =" client.log; then
        FOUND=0
      fi
      ;;
    cudagraph-streams)
      # 4 streams x 50 launches (#1120): the largest count printed must be
      # exactly 200. Larger means another request's value (a timestamp)
      # reached call_count; smaller means lost updates. The victim is a
      # finite workload, so it must also exit 0 on its own.
      MAX_CALLS="$(grep -oE 'calls: [0-9]+' server.log | awk '{print $2}' | sort -n | tail -n 1 || true)"
      echo "largest call_count printed: ${MAX_CALLS:-none}"
      if [ "${MAX_CALLS:-}" = "200" ] && [ "${CLIENT_RC:-1}" -eq 0 ] &&
         grep -Fq "total_launched=200" client.log; then
        FOUND=0
      fi
      ;;
    mem_trace)
      if grep -Fq "counter[0]=" server.log || grep -Fq "mem_traces:" server.log; then
        FOUND=0
      fi
      ;;
    *)
      if grep -Fq "$EXPECTED" server.log client.log; then
        FOUND=0
      fi
      ;;
  esac
  if [ $FOUND -eq 0 ]; then
    echo "SUCCESS: found README-like output for $EXAMPLE_NAME"
    # Keep RESULT untouched: an exit-code failure above must not be
    # overwritten by a matching expected string.
  else
    echo "FAILURE: expected output not found for $EXAMPLE_NAME"
    dump_logs server.log client.log tool.log
    RESULT=1
  fi
fi
if [ -n "${SERVER_PID:-}" ]; then
  kill -9 "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
fi
exit $RESULT
