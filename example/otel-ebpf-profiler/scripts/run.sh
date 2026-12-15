#!/usr/bin/env bash
# SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
# Runs the unmodified upstream OpenTelemetry eBPF profiler against the malloc/free
# uprobes of a looping victim in rootless pure-userspace mode via seccomp USER_NOTIF
# (LD_PRELOAD of libbpftime-syscall-server.so on the collector and libbpftime-agent.so
# on the victim).

set -euo pipefail

RUN_SECONDS="${RUN_SECONDS:-12}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${BPFTIME_REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}/build}"
SERVER_SO="${BUILD_DIR}/runtime/syscall-server/libbpftime-syscall-server.so"
AGENT_SO="${BUILD_DIR}/runtime/agent/libbpftime-agent.so"
COLLECTOR="${OTEL_COLLECTOR_BIN:-}"
CONFIG="${EXAMPLE_DIR}/config/otelcol.yaml"
VICTIM="${EXAMPLE_DIR}/victim"
LOG_DIR="${LOG_DIR:-${EXAMPLE_DIR}/.run-logs/$(date +%Y%m%d-%H%M%S)}"
SHM_NAME="bpftime_otel_profiler_$$"

[[ -x "${COLLECTOR}" ]] || { echo "set OTEL_COLLECTOR_BIN to the built dynamic otelcol-ebpf-profiler executable" >&2; exit 1; }
[[ -x "${VICTIM}" ]] || cc -O2 -g -Wall -Wextra "${EXAMPLE_DIR}/victim-src/victim.c" -o "${VICTIM}"

for f in "${SERVER_SO}" "${AGENT_SO}" "${CONFIG}"; do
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
LIBC="$(detect_libc)" || { echo "could not locate libc.so.6; set LIBC_PATH=/path/to/libc.so.6" >&2; exit 1; }

mkdir -p "${LOG_DIR}"
COLLECTOR_PID=""
VICTIM_PID=""

cleanup() {
	local status=$?
	trap - EXIT INT TERM
	# shellcheck disable=SC2086
	kill ${VICTIM_PID} ${COLLECTOR_PID} 2>/dev/null || true
	# shellcheck disable=SC2086
	wait ${VICTIM_PID} ${COLLECTOR_PID} 2>/dev/null || true
	rm -f "/dev/shm/${SHM_NAME}" "/dev/shm/sem.${SHM_NAME}" "/tmp/bpftime-shm-${SHM_NAME}.lock"
	# Synthetic /proc and tracefs dirs are removed only via libc atexit, which SIGTERM skips.
	rm -rf "${TMPDIR:-/tmp}"/bpftime-synthetic-fs-"${COLLECTOR_PID:-}"-* "${TMPDIR:-/tmp}"/bpftime-synthetic-fs-"${VICTIM_PID:-}"-* 2>/dev/null || true
	echo "logs: ${LOG_DIR}" >&2
	exit "${status}"
}
trap cleanup EXIT INT TERM

# Both processes resolve the co-located bpftime libraries and share one SHM.
LD_PATH="${BUILD_DIR}/runtime/syscall-server:${BUILD_DIR}/runtime/agent:${BUILD_DIR}/attach/text_segment_transformer${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

echo "mode=userspace(rootless-seccomp) libc=${LIBC} shm=${SHM_NAME} log_dir=${LOG_DIR}" >&2

# BPFTIME_GO_SECCOMP arms seccomp USER_NOTIF from a loader constructor to
# catch the collector's raw bpf(2); --set skips the kernel version gate.
BPFTIME_GO_SECCOMP=1 BPFTIME_GLOBAL_SHM_NAME="${SHM_NAME}" \
BPFTIME_SHM_MEMORY_MB="${BPFTIME_SHM_MEMORY_MB:-512}" BPFTIME_MAX_FD_COUNT=65536 \
BPFTIME_LOG_OUTPUT="${LOG_DIR}/bpftime-collector.log" SPDLOG_LEVEL=info \
LD_LIBRARY_PATH="${LD_PATH}" LD_PRELOAD="${SERVER_SO}" \
OTEL_MALLOC_PROBE="uprobe:${LIBC}:malloc" OTEL_FREE_PROBE="uprobe:${LIBC}:free" \
	"${COLLECTOR}" --feature-gates=+service.profilesSupport \
		--set=receivers.profiling.no_kernel_version_check=true \
		--config "${CONFIG}" >"${LOG_DIR}/collector.log" 2>&1 &
COLLECTOR_PID=$!

# Wait until rootless seccomp creates both libc uprobe handlers and the collector attaches them.
ready=0
for ((i = 0; i < 20; i++)); do
	kill -0 "${COLLECTOR_PID}" 2>/dev/null || {
		tail -n 80 "${LOG_DIR}/collector.log" >&2 || true
		echo "OpenTelemetry collector exited during startup" >&2
		exit 1
	}
	if grep -Fq "Using rootless seccomp notification for Go syscalls" "${LOG_DIR}/bpftime-collector.log" 2>/dev/null &&
		[[ "$(grep -Ec 'Created uprobe/uretprobe perf event handler, module name .*libc\.so\.6,' "${LOG_DIR}/bpftime-collector.log" 2>/dev/null || true)" -ge 2 ]] &&
		grep -Fq "Attached probes" "${LOG_DIR}/collector.log" 2>/dev/null; then
		ready=1
		break
	fi
	sleep 1
done
[[ "${ready}" -eq 1 ]] || { echo "collector did not publish both probes in rootless seccomp mode before the timeout" >&2; exit 1; }

# Data plane: the agent enumerates published handlers and attaches via Frida.
# Observe the attach banner early, before high-rate ringbuf-full logs rotate the 5 MB sink.
timeout "${RUN_SECONDS}" env BPFTIME_GLOBAL_SHM_NAME="${SHM_NAME}" \
	BPFTIME_SHM_MEMORY_MB="${BPFTIME_SHM_MEMORY_MB:-512}" \
	BPFTIME_LOG_OUTPUT="${LOG_DIR}/bpftime-victim.log" SPDLOG_LEVEL=info \
	LD_LIBRARY_PATH="${LD_PATH}" LD_PRELOAD="${AGENT_SO}" \
	"${VICTIM}" >"${LOG_DIR}/victim.log" 2>&1 &
VICTIM_PID=$!

agent_attached=0
for ((i = 0; i < 25; i++)); do
	if grep -Eq 'Attach (successfully|finished with)' "${LOG_DIR}"/bpftime-*log* 2>/dev/null; then
		agent_attached=1
		break
	fi
	kill -0 "${VICTIM_PID}" 2>/dev/null || break
	sleep 0.2
done

victim_rc=0
wait "${VICTIM_PID}" || victim_rc=$?
[[ "${victim_rc}" -eq 0 || "${victim_rc}" -eq 124 ]] || {
	echo "victim exited with unexpected status ${victim_rc}" >&2
	exit 1
}
[[ "${agent_attached}" -eq 1 ]] || grep -Eq 'Attach (successfully|finished with)' "${LOG_DIR}"/bpftime-*log* 2>/dev/null ||
	{ echo "bpftime agent did not attach inside the victim" >&2; exit 1; }
sleep 6

kill -0 "${COLLECTOR_PID}" 2>/dev/null || { echo "collector exited before exporting a profile" >&2; exit 1; }
grep -Fq "Profiles" "${LOG_DIR}/collector.log" && grep -Fq "process.executable.name: Str(victim)" "${LOG_DIR}/collector.log" ||
	{ echo "collector did not export a profile for the victim" >&2; exit 1; }
echo "PASS (userspace/rootless): bpftime ran the profiler in userspace and exported a victim profile"
