#!/usr/bin/env bash
# SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
# Rootless OpenTelemetry eBPF profiler on Apple Silicon macOS: ARM64 Linux VM collector
# <-> bpftime-remote-host on the VZ NAT gateway <-> native Mach-O victim.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"; EXAMPLE_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${BPFTIME_REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}"; BUILD_DIR="${BPFTIME_BUILD_DIR:-${REPO_ROOT}/build}"
REMOTE_HOST_BIN="${REMOTE_HOST_BIN:-${BUILD_DIR}/tools/bpftime_remote_host/bpftime-remote-host}"
AGENT_DYLIB="${REMOTE_AGENT_DYLIB:-${BUILD_DIR}/runtime/agent/libbpftime-agent.dylib}"; VM_DIR="${BPFTIME_VM_DIR:-$HOME/.bpftime/macos-vm}"
die() { local msg="$1"; shift; for f in "$@"; do tail -n 80 "$f" >&2 || true; done; echo "$msg" >&2; exit 1; }
[[ -f "${VM_DIR}/vm-info.json" ]] || die "set BPFTIME_VM_DIR to a running bpftime-vz directory containing vm-info.json"
{ IFS= read -r VM_IP; IFS= read -r GW_IP; IFS= read -r SSH_KEY; IFS= read -r SSH_USER; } <<< "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("\n".join(d[k] for k in ("vm_ip","gateway_ip","ssh_key","ssh_user")))' "${VM_DIR}/vm-info.json")"
VM_BUILD_DIR="${VM_BUILD_DIR:-/home/${SSH_USER}/bpftime-build}"; VM_SERVER_SO="${VM_SERVER_SO:-${VM_BUILD_DIR}/syscall-server/libbpftime-syscall-server.so}"
COLLECTOR="${OTEL_COLLECTOR_BIN:-}"; [[ -n "${COLLECTOR}" ]] || die "set OTEL_COLLECTOR_BIN to the dynamic arm64 Linux otelcol-ebpf-profiler binary (visible in VM)"
PORT="${BPFTIME_REMOTE_PORT:-$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')}"
RUN_SECONDS="${RUN_SECONDS:-14}"; STARTUP_WAIT="${STARTUP_WAIT:-30}"; FLUSH_WAIT="${FLUSH_WAIT:-6}"; CONFIG="${OTEL_CONFIG:-${EXAMPLE_DIR}/config/otelcol.yaml}"
LOG_DIR="${LOG_DIR:-${EXAMPLE_DIR}/.run-logs/macos-$(date +%Y%m%d-%H%M%S)}"; mkdir -p "${LOG_DIR}"; VICTIM_MACOS="${LOG_DIR}/victim-macos"
for f in "${REMOTE_HOST_BIN}" "${AGENT_DYLIB}" "${CONFIG}"; do [[ -e "${f}" ]] || die "required host artifact not found: ${f}"; done
cc -O2 -g -fno-builtin -Wall -Wextra "${EXAMPLE_DIR}/victim-src/victim.c" -o "${VICTIM_MACOS}"
SSH_OPTS=(-i "${SSH_KEY}" -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8)
vssh() { ssh "${SSH_OPTS[@]}" "${SSH_USER}@${VM_IP}" "$@"; }
HOST_PID="" HOST_SHM="" VM_SHM="" COLLECTOR_PID="" VICTIM_PID=""
darwin_shm_unlink() { python3 -c 'import ctypes,sys; n=sys.argv[1]; ctypes.CDLL("libSystem.B.dylib",use_errno=True).shm_unlink((n if n.startswith("/") else "/"+n).encode())' "$1" 2>/dev/null || true; }
cleanup() {
	local status=$? forced=0; trap - EXIT INT TERM
	[[ -n "${VICTIM_PID}" ]] && kill -9 "${VICTIM_PID}" 2>/dev/null || true
	vssh "pid=\$(cat '${GUEST_PIDFILE:-/dev/null/none}' 2>/dev/null); [ -n \"\$pid\" ] && kill -9 \"\$pid\" 2>/dev/null; rm -f '${GUEST_PIDFILE:-/dev/null/none}' '${GUEST_TOKEN_FILE:-/dev/null/none}' '/dev/shm/${VM_SHM:-bpftime_otel_vm_none}' 2>/dev/null || true" 2>/dev/null || true
	[[ -n "${COLLECTOR_PID}" ]] && kill -9 "${COLLECTOR_PID}" 2>/dev/null || true
	if [[ -n "${HOST_PID}" ]]; then
		kill -TERM "${HOST_PID}" 2>/dev/null || true
		for _ in $(seq 1 20); do kill -0 "${HOST_PID}" 2>/dev/null || break; sleep 0.25; done
		if kill -0 "${HOST_PID}" 2>/dev/null; then kill -9 "${HOST_PID}" 2>/dev/null || true; forced=1; fi
		[[ "${forced}" -eq 1 && -n "${HOST_SHM}" ]] && darwin_shm_unlink "${HOST_SHM}"
	fi
	wait 2>/dev/null || true; echo "logs: ${LOG_DIR}" >&2; exit "${status}"
}
trap cleanup EXIT INT TERM
# 1. Dedicated bpftime-remote-host on the VZ NAT gateway with a per-run 256-bit token.
TOKEN_FILE="${LOG_DIR}/remote.token"; ( umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' >"${TOKEN_FILE}" ); chmod 0600 "${TOKEN_FILE}"
REMOTE_TOKEN="$(tr -d '\r\n' <"${TOKEN_FILE}")"; [[ "${#REMOTE_TOKEN}" -ge 64 ]] || die "failed to provision a 256-bit remote token in ${TOKEN_FILE}"
BPFTIME_SHM_MEMORY_MB=1024 BPFTIME_LOG_OUTPUT="${LOG_DIR}/bpftime-host-shm.log" SPDLOG_LEVEL=info "${REMOTE_HOST_BIN}" -p "${PORT}" --bind "${GW_IP}" --token-file "${TOKEN_FILE}" >"${LOG_DIR}/remote-host.log" 2>&1 &
HOST_PID=$!
for ((i = 0; i < 20; i++)); do
	kill -0 "${HOST_PID}" 2>/dev/null || die "bpftime-remote-host exited early" "${LOG_DIR}/remote-host.log"
	HOST_SHM="$(sed -n 's/.*created SHM segment \([A-Za-z0-9_]*\).*/\1/p' "${LOG_DIR}/remote-host.log" | head -n 1)"; [[ -n "${HOST_SHM}" ]] && break
	sleep 0.2
done
[[ -n "${HOST_SHM}" ]] || die "failed to detect SHM segment from bpftime-remote-host" "${LOG_DIR}/remote-host.log"
echo "mode=macos-cross-end bridge=${GW_IP}:${PORT} host_shm=${HOST_SHM} log_dir=${LOG_DIR}" >&2
# 2. Unmodified arm64 Linux OTel collector in the VM; token staged over SSH stdin.
VM_SHM="bpftime_otel_vm_$$"; GUEST_PIDFILE="/tmp/${VM_SHM}.pid"; GUEST_TOKEN_FILE="/tmp/${VM_SHM}.token"
vssh "rm -f '${GUEST_PIDFILE}' '${GUEST_TOKEN_FILE}' '/dev/shm/${VM_SHM}' 2>/dev/null || true" 2>/dev/null || true
printf '%s' "${REMOTE_TOKEN}" | vssh "umask 077; cat > '${GUEST_TOKEN_FILE}'; chmod 600 '${GUEST_TOKEN_FILE}'"
vssh "echo \$\$ > '${GUEST_PIDFILE}'; export BPFTIME_REMOTE_TOKEN=\"\$(cat '${GUEST_TOKEN_FILE}')\"; exec env BPFTIME_GO_SECCOMP=1 BPFTIME_REMOTE_HOST='${GW_IP}:${PORT}' BPFTIME_GLOBAL_SHM_NAME='${VM_SHM}' BPFTIME_SHM_MEMORY_MB=512 BPFTIME_MAX_FD_COUNT=65536 BPFTIME_LOG_OUTPUT='${LOG_DIR}/bpftime-vm-collector.log' SPDLOG_LEVEL=info LD_PRELOAD='${VM_SERVER_SO}' OTEL_MALLOC_PROBE='uprobe:/lib/aarch64-linux-gnu/libc.so.6:malloc' OTEL_FREE_PROBE='uprobe:/lib/aarch64-linux-gnu/libc.so.6:free' '${COLLECTOR}' --feature-gates=+service.profilesSupport --set=service.telemetry.metrics.level=none --set=receivers.profiling.no_kernel_version_check=true --config '${CONFIG}'" >"${LOG_DIR}/collector.log" 2>&1 &
COLLECTOR_PID=$!
for ((i = 0; i < STARTUP_WAIT; i++)); do
	kill -0 "${COLLECTOR_PID}" 2>/dev/null || die "VM OTel collector exited during startup" "${LOG_DIR}/collector.log" "${LOG_DIR}/remote-host.log"
	grep -Fq "Attached probes" "${LOG_DIR}/collector.log" 2>/dev/null && break; sleep 1
done
grep -Fq "Attached probes" "${LOG_DIR}/collector.log" 2>/dev/null || die "VM OTel collector did not finish attaching probes within ${STARTUP_WAIT}s" "${LOG_DIR}/collector.log" "${LOG_DIR}/remote-host.log"
# 3. Native macOS Mach-O victim with DYLD_INSERT_LIBRARIES=libbpftime-agent.dylib.
env BPFTIME_GLOBAL_SHM_NAME="${HOST_SHM}" BPFTIME_SHM_MEMORY_MB=1024 BPFTIME_LOG_OUTPUT="${LOG_DIR}/bpftime-macos-victim.log" SPDLOG_LEVEL=info DYLD_INSERT_LIBRARIES="${AGENT_DYLIB}" "${VICTIM_MACOS}" >"${LOG_DIR}/victim.log" 2>&1 &
VICTIM_PID=$!; echo "native macOS Mach-O victim pid=${VICTIM_PID}" >&2
sleep "${RUN_SECONDS}"
kill -0 "${VICTIM_PID}" 2>/dev/null && kill -TERM "${VICTIM_PID}" 2>/dev/null || true
if wait "${VICTIM_PID}" 2>/dev/null; then victim_rc=0; else victim_rc=$?; fi
[[ "${victim_rc}" -eq 0 || "${victim_rc}" -eq 143 ]] || die "instrumented victim exited unexpectedly with status ${victim_rc}" "${LOG_DIR}/victim.log"; sleep "${FLUSH_WAIT}"
# 4. Assertions.
[[ "$(grep -Ec 'Created uprobe/uretprobe perf event handler, module name .*libsystem_malloc\.dylib' "${LOG_DIR}/remote-host.log" || true)" -ge 2 ]] || die "remote-host did not create both libsystem_malloc.dylib uprobe handlers" "${LOG_DIR}/remote-host.log"
grep -Fq "Attach successfully" "${LOG_DIR}"/bpftime-*log* "${LOG_DIR}/remote-host.log" 2>/dev/null || die "macOS libbpftime-agent.dylib did not attach inside native victim" "${LOG_DIR}/bpftime-macos-victim.log"
grep -Fq "Profiles" "${LOG_DIR}/collector.log" && grep -Fq "process.executable.name: Str(victim-macos)" "${LOG_DIR}/collector.log" && grep -Fq "process.pid: Int(${VICTIM_PID})" "${LOG_DIR}/collector.log" || die "VM OTel collector did not export a profile for native macOS victim (pid=${VICTIM_PID})" "${LOG_DIR}/collector.log" "${LOG_DIR}/remote-host.log"
echo "PASS (macos-cross-end/rootless): OTel collector in ARM64 Linux VM exported profile for native macOS Mach-O victim-macos (pid=${VICTIM_PID})"
