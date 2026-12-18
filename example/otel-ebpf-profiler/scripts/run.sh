#!/usr/bin/env bash
# SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
# Unmodified upstream OpenTelemetry eBPF profiler, pinned tag v0.0.202632, rootless
# seccomp USER_NOTIF. Modes: probe (malloc/free uprobes on a C victim), cpu
# (out-of-process C + Python On-CPU sampling, no target LD_PRELOAD), all (both).

set -euo pipefail

TAG="v0.0.202632"
MODE="probe"
RUN_SECONDS="${RUN_SECONDS:-12}"

while [[ $# -gt 0 ]]; do
	case "$1" in
		--mode)
			[[ $# -ge 2 ]] || { echo "missing argument for --mode" >&2; exit 2; }
			MODE="$2"
			shift 2
			;;
		--mode=*) MODE="${1#--mode=}"; shift ;;
		-h|--help)
			echo "Usage: OTEL_COLLECTOR_BIN=/path/to/otelcol-ebpf-profiler-dyn $0 [--mode probe|cpu|all]"
			echo "Pinned tag ${TAG}; overrides: RUN_SECONDS, BUILD_DIR, LOG_DIR, LIBC_PATH, PYTHON_BIN, BPFTIME_SHM_MEMORY_MB"
			exit 0
			;;
		*) echo "unknown argument: $1" >&2; exit 2 ;;
	esac
done
[[ "${MODE}" =~ ^(probe|cpu|all)$ ]] || {
	echo "unsupported mode '${MODE}' (expected: probe, cpu, or all)" >&2
	exit 2
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${BPFTIME_REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}/build}"
SERVER_SO="${BUILD_DIR}/runtime/syscall-server/libbpftime-syscall-server.so"
AGENT_SO="${BUILD_DIR}/runtime/agent/libbpftime-agent.so"
COLLECTOR="${OTEL_COLLECTOR_BIN:-}"
PROBE_CONFIG="${EXAMPLE_DIR}/config/otelcol.yaml"
CPU_CONFIG="${EXAMPLE_DIR}/config/otelcol-cpu.yaml"
VICTIM="${EXAMPLE_DIR}/victim"
CPU_VICTIM="${EXAMPLE_DIR}/cpu_victim"
CPU_PY_VICTIM="${EXAMPLE_DIR}/victim-src/cpu_victim.py"
LOG_ROOT="${LOG_DIR:-${EXAMPLE_DIR}/.run-logs/$(date +%Y%m%d-%H%M%S)}"
LD_PATH="${BUILD_DIR}/runtime/syscall-server:${BUILD_DIR}/runtime/agent:${BUILD_DIR}/attach/text_segment_transformer${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

PYTHON_CMD="${PYTHON_BIN:-/usr/bin/python3}"
[[ -x "${PYTHON_CMD}" ]] || PYTHON_CMD="$(command -v python3 || true)"

[[ -x "${COLLECTOR}" ]] || {
	echo "set OTEL_COLLECTOR_BIN to the dynamic otelcol-ebpf-profiler executable built from tag ${TAG}" >&2
	exit 1
}
for f in "${SERVER_SO}" "${AGENT_SO}" "${PROBE_CONFIG}" "${CPU_CONFIG}"; do
	[[ -e "${f}" ]] || { echo "required build artifact not found: ${f}" >&2; exit 1; }
done

# Locate the victim glibc: LIBC_PATH override, then ldd, then per-arch paths.
detect_libc() {
	[[ -n "${LIBC_PATH:-}" && -e "${LIBC_PATH}" ]] && { echo "${LIBC_PATH}"; return; }
	local p
	p="$(ldd "${VICTIM}" 2>/dev/null | awk '/libc\.so\.6 =>/{print $3; exit}')"
	[[ -n "${p}" && -e "${p}" ]] && { echo "${p}"; return; }
	case "$(uname -m)" in
		x86_64 | amd64) set -- /lib/x86_64-linux-gnu/libc.so.6 /usr/lib64/libc.so.6 ;;
		aarch64 | arm64) set -- /lib/aarch64-linux-gnu/libc.so.6 /usr/lib/aarch64-linux-gnu/libc.so.6 /usr/lib64/libc.so.6 ;;
		*) set -- /usr/lib64/libc.so.6 /usr/lib/libc.so.6 ;;
	esac
	local c
	for c in "$@"; do [[ -e "${c}" ]] && { echo "${c}"; return; }; done
	return 1
}

PIDS=()
SHM_NAME=""

# Kill/wait every process of the current phase, then drop its SHM and synthetic dirs.
reset_phase() {
	local pid
	for pid in "${PIDS[@]:-}"; do
		kill "${pid}" 2>/dev/null || true
		wait "${pid}" 2>/dev/null || true
		rm -rf "${TMPDIR:-/tmp}"/bpftime-synthetic-fs-"${pid}"-* 2>/dev/null || true
	done
	[[ -n "${SHM_NAME}" ]] && rm -f "/dev/shm/${SHM_NAME}" "/dev/shm/sem.${SHM_NAME}" "/tmp/bpftime-shm-${SHM_NAME}.lock"
	PIDS=()
	SHM_NAME=""
}

on_exit() { local status=$?; trap - EXIT INT TERM; reset_phase; echo "logs: ${LOG_ROOT}" >&2; exit "${status}"; }
trap on_exit EXIT INT TERM

fail() { echo "$1" >&2; tail -n 80 "$2" >&2 || true; exit 1; }

# Wait for a timeout-bounded victim; 124 is timeout's expected SIGTERM status.
wait_victim() {
	local pid="$1" name="$2" rc=0
	wait "${pid}" || rc=$?
	[[ "${rc}" -eq 0 || "${rc}" -eq 124 ]] || { echo "${name} exited with status ${rc}" >&2; exit 1; }
}

collector_ready() {
	local mode="$1" log_dir="$2"
	case "${mode}" in
		probe)
			grep -Fq "Attached probes" "${log_dir}/collector.log" &&
				[[ "$(grep -Ec 'Created uprobe/uretprobe perf event handler, module name .*libc\.so\.6,' "${log_dir}/bpftime-collector.log" 2>/dev/null || true)" -ge 2 ]]
			;;
		cpu) grep -Fq "Attached tracer program" "${log_dir}/collector.log" ;;
	esac
}

# Start the seccomp-interposed collector and block until its readiness marker lands.
start_collector() {
	local mode="$1" config="$2" log_dir="$3" pid i
	BPFTIME_GO_SECCOMP=1 BPFTIME_GLOBAL_SHM_NAME="${SHM_NAME}" \
	BPFTIME_SHM_MEMORY_MB="${BPFTIME_SHM_MEMORY_MB:-512}" BPFTIME_MAX_FD_COUNT=65536 \
	BPFTIME_LOG_OUTPUT="${log_dir}/bpftime-collector.log" SPDLOG_LEVEL=info \
	LD_LIBRARY_PATH="${LD_PATH}" LD_PRELOAD="${SERVER_SO}" \
		"${COLLECTOR}" --feature-gates=+service.profilesSupport \
			--set=receivers.profiling.no_kernel_version_check=true \
			--config "${config}" >"${log_dir}/collector.log" 2>&1 &
	PIDS=("$!"); pid="${PIDS[0]}"
	for ((i = 0; i < 20; i++)); do
		kill -0 "${pid}" 2>/dev/null || fail "OpenTelemetry collector exited during ${mode} startup" "${log_dir}/collector.log"
		if grep -Fq "Using rootless seccomp notification for Go syscalls" "${log_dir}/bpftime-collector.log" 2>/dev/null &&
			collector_ready "${mode}" "${log_dir}"; then
			return 0
		fi
		sleep 1
	done
	fail "collector did not reach ${mode} readiness before timeout" "${log_dir}/collector.log"
}

# Verify the collector stayed alive and exported a profile naming the target executable.
expect_profile() {
	local log_dir="$1" exe="$2"
	sleep 6
	kill -0 "${PIDS[0]}" 2>/dev/null || { echo "collector exited before exporting profiles" >&2; exit 1; }
	grep -Fq "Profiles" "${log_dir}/collector.log" &&
		grep -Fq "process.executable.name: Str(${exe})" "${log_dir}/collector.log" ||
		fail "collector did not export a profile for ${exe}" "${log_dir}/collector.log"
}

run_probe() {
	local log_dir="${LOG_ROOT}/probe" libc victim_pid attached=0 i
	mkdir -p "${log_dir}"
	SHM_NAME="bpftime_otel_probe_$$"
	[[ -x "${VICTIM}" ]] || cc -O2 -g -Wall -Wextra "${EXAMPLE_DIR}/victim-src/victim.c" -o "${VICTIM}"
	libc="$(detect_libc)" || { echo "could not locate libc.so.6; set LIBC_PATH=/path/to/libc.so.6" >&2; exit 1; }
	echo "mode=probe tag=${TAG} libc=${libc} shm=${SHM_NAME} log_dir=${log_dir}" >&2

	# BPFTIME_GO_SECCOMP arms seccomp USER_NOTIF from a loader constructor; --set skips the kernel version gate.
	OTEL_MALLOC_PROBE="uprobe:${libc}:malloc" OTEL_FREE_PROBE="uprobe:${libc}:free" \
		start_collector probe "${PROBE_CONFIG}" "${log_dir}"

	# The agent enumerates published handlers and attaches via Frida.
	timeout "${RUN_SECONDS}" env BPFTIME_GLOBAL_SHM_NAME="${SHM_NAME}" \
		BPFTIME_SHM_MEMORY_MB="${BPFTIME_SHM_MEMORY_MB:-512}" \
		BPFTIME_LOG_OUTPUT="${log_dir}/bpftime-victim.log" SPDLOG_LEVEL=info \
		LD_LIBRARY_PATH="${LD_PATH}" LD_PRELOAD="${AGENT_SO}" \
		"${VICTIM}" >"${log_dir}/victim.log" 2>&1 & victim_pid=$!
	PIDS+=("${victim_pid}")

	# Catch the attach banner early, before ringbuf-full logs rotate the sink.
	for ((i = 0; i < 25; i++)); do
		if grep -Eq 'Attach (successfully|finished with)' "${log_dir}"/bpftime-*log* 2>/dev/null; then
			attached=1
			break
		fi
		kill -0 "${victim_pid}" 2>/dev/null || break
		sleep 0.2
	done
	wait_victim "${victim_pid}" victim
	if [[ "${attached}" -ne 1 ]] && ! grep -Eq 'Attach (successfully|finished with)' "${log_dir}"/bpftime-*log* 2>/dev/null; then
		echo "bpftime agent did not attach inside the victim" >&2
		exit 1
	fi
	expect_profile "${log_dir}" victim
	reset_phase
	echo "PASS (probe): OpenTelemetry eBPF profiler ${TAG} uprobes exported a victim profile"
}

run_cpu() {
	local log_dir="${LOG_ROOT}/cpu" c_pid py_pid paranoid frame
	mkdir -p "${log_dir}"
	SHM_NAME="bpftime_otel_cpu_$$"
	[[ -n "${PYTHON_CMD}" && -x "${PYTHON_CMD}" ]] || { echo "python3 is required for cpu mode; set PYTHON_BIN=/path/to/python3" >&2; exit 1; }
	[[ -x "${CPU_VICTIM}" ]] || cc -O2 -g -Wall -Wextra "${EXAMPLE_DIR}/victim-src/cpu_victim.c" -o "${CPU_VICTIM}"
	if [[ -r /proc/sys/kernel/perf_event_paranoid ]]; then
		paranoid="$(cat /proc/sys/kernel/perf_event_paranoid)"
		[[ "${paranoid}" -le 2 ]] || { echo "kernel.perf_event_paranoid=${paranoid} blocks unprivileged software perf_event_open (requires <= 2)" >&2; exit 1; }
	fi
	echo "mode=cpu tag=${TAG} python=${PYTHON_CMD} shm=${SHM_NAME} log_dir=${log_dir}" >&2
	start_collector cpu "${CPU_CONFIG}" "${log_dir}"

	# Pure out-of-process sampling: neither target carries LD_PRELOAD.
	timeout "${RUN_SECONDS}" "${CPU_VICTIM}" >"${log_dir}/cpu-victim.log" 2>&1 & c_pid=$!
	timeout "${RUN_SECONDS}" "${PYTHON_CMD}" "${CPU_PY_VICTIM}" >"${log_dir}/py-victim.log" 2>&1 & py_pid=$!
	PIDS+=("${c_pid}" "${py_pid}")

	wait_victim "${c_pid}" cpu_victim
	wait_victim "${py_pid}" cpu_victim.py
	expect_profile "${log_dir}" cpu_victim
	for frame in py_hot_leaf py_mid_compute py_outer_dispatch py_main; do
		grep -Fq "${frame}" "${log_dir}/collector.log" ||
			fail "collector did not symbolize Python frame ${frame} from cpu_victim.py" "${log_dir}/collector.log"
	done
	reset_phase
	echo "PASS (cpu): OpenTelemetry eBPF profiler ${TAG} out-of-process CPU sampling exported C + Python stacks"
}

case "${MODE}" in
	probe) run_probe ;;
	cpu) run_cpu ;;
	all) run_probe; run_cpu ;;
esac
