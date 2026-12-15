#!/usr/bin/env bash
# Run example/mixed-kernel-user under bpftime_daemon: an unmodified libbpf
# loader attaches a kernel kprobe (do_unlinkat) and a uprobe (libc malloc)
# that share one hash map and one perf event array. The daemon moves the
# uprobe into bpftime, so a victim started with the bpftime agent must show
# both counters in the same map (unlinks counted by the kernel, mallocs
# counted in userspace) and perf records from both programs in the same
# perf buffer.
# Run as root from the repository root after `cmake --build build --target
# install` (bpftime installed in ~/.bpftime of the invoking user, or
# BPFTIME_INSTALL).
set -u

root=$(pwd)
example="$root/example/mixed-kernel-user"
install_dir=${BPFTIME_INSTALL:-}
if [ -z "$install_dir" ]; then
	home=$(getent passwd "${SUDO_USER:-$(id -un)}" | cut -d: -f6)
	install_dir="$home/.bpftime"
fi
logs=${RUNNER_TEMP:-/tmp}/mixed-kernel-user
mkdir -p "$logs"
rm -f /dev/shm/bpftime*

pids=()
cleanup() {
	for pid in "${pids[@]}"; do
		kill -INT "$pid" 2>/dev/null
	done
	sleep 1
	for pid in "${pids[@]}"; do
		kill -KILL "$pid" 2>/dev/null
	done
}
trap cleanup EXIT

fail() {
	echo "::error title=mixed kernel/user example::$1"
	for f in "$logs"/*.log; do
		echo "::group::$(basename "$f")"
		tail -n 80 "$f"
		echo "::endgroup::"
	done
	exit 1
}

wait_for() { # file pattern seconds
	for _ in $(seq "$3"); do
		grep -Eq -- "$2" "$1" 2>/dev/null && return 0
		sleep 1
	done
	return 1
}

SPDLOG_LEVEL=info "$root/build/daemon/bpftime_daemon" >"$logs/daemon.log" 2>&1 &
pids+=($!)
sleep 3
kill -0 "${pids[0]}" 2>/dev/null || fail "bpftime_daemon exited at start"

(cd "$example" && exec stdbuf -oL ./mixed) >"$logs/mixed.log" 2>&1 &
pids+=($!)
wait_for "$logs/mixed.log" "^attached" 30 || fail "the loader did not attach its probes"

(cd "$example" && exec "$install_dir/bpftime" -i "$install_dir" start ./victim) \
	>"$logs/victim.log" 2>&1 &
pids+=($!)
wait_for "$logs/victim.log" "^pid [0-9]+:" 30 || fail "the victim did not start"
victim=$(grep -Eo '^pid [0-9]+' "$logs/victim.log" | head -n1 | cut -d' ' -f2)

if ! wait_for "$logs/mixed.log" \
	"^pid=$victim kernel unlinks: [1-9][0-9]* user mallocs: [1-9][0-9]* " 30; then
	fail "pid $victim does not have both a kernel and a userspace count in the shared map"
fi
if ! wait_for "$logs/mixed.log" \
	"^pid=$victim .* kernel records: [1-9][0-9]* user records: [1-9]" 30; then
	fail "pid $victim does not have perf records from both the kernel and userspace program"
fi
grep -E "^pid=$victim " "$logs/mixed.log" | tail -n1
echo "kprobe (kernel) and uprobe (bpftime) counted pid $victim in the same map and sent records through the same perf event array"
