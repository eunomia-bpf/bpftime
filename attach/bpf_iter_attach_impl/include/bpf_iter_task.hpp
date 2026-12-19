/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
// Userspace emulation of the kernel SEC("iter/task") iterator: BPF_ITER_CREATE
// runs the linked program once per selected task plus a final task == NULL
// EOF pass into a caller-owned fixed buffer. Syscall-server action only; with
// no fully resolvable vmlinux BTF the sweep fails -EOPNOTSUPP.
#ifndef BPFTIME_BPF_ITER_TASK_HPP
#define BPFTIME_BPF_ITER_TASK_HPP

#if __linux__

#include "bpf_attach_ctx.hpp"
#include "bpftime_prog.hpp"
#include "bpftime_shm_internal.hpp"
#include "handler/link_handler.hpp"
#include "handler/prog_handler.hpp"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <span>
#include <unistd.h>
#include <utility>
#include <vector>
#ifdef BPFTIME_BUILD_WITH_LIBBPF
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#endif

namespace bpftime
{
namespace iter_task
{

// task_struct offsets given to the program. size == 0: no usable BTF.
struct task_layout {
	uint32_t iter_task_func_id = 0; // bpf_iter_task BTF FUNC id, 0 if absent
	size_t size = 0;
	long pid = -1, tgid = -1, state = -1, nvcsw = -1, nivcsw = -1,
	     sum_exec_runtime = -1, comm = -1;
};

#ifdef BPFTIME_BUILD_WITH_LIBBPF
// Byte offset of member `name` below type_id, via anonymous members; -1 absent.
static long btf_member_offset(const struct btf *btf, int type_id,
			      const char *name, int *member_type)
{
	const struct btf_type *t = btf__type_by_id(btf, type_id);
	if (!t || (BTF_INFO_KIND(t->info) != BTF_KIND_STRUCT &&
		   BTF_INFO_KIND(t->info) != BTF_KIND_UNION))
		return -1;
	const struct btf_member *m = (const struct btf_member *)(t + 1);
	for (uint32_t i = 0; i < BTF_INFO_VLEN(t->info); i++, m++) {
		int resolved = btf__resolve_type(btf, m->type);
		const char *mn = btf__name_by_offset(btf, m->name_off);
		long bit = (long)(BTF_INFO_KFLAG(t->info) ?
					  BTF_MEMBER_BIT_OFFSET(m->offset) :
					  m->offset) /
			   8;
		if (mn && *mn && !strcmp(mn, name)) {
			*member_type = resolved;
			return bit;
		}
		long inner = btf_member_offset(btf, resolved, name,
					       member_type);
		if (inner >= 0)
			return bit + inner;
	}
	return -1;
}

static task_layout resolve_layout()
{
	task_layout l;
	const char *path = getenv("BPFTIME_BTF_PATH");
	struct btf *btf = (path && *path) ? btf__parse(path, nullptr) :
					   btf__load_vmlinux_btf();
	if (!btf || libbpf_get_error(btf))
		return l;
	const int func_id =
		btf__find_by_name_kind(btf, "bpf_iter_task", BTF_KIND_FUNC);
	const int id =
		btf__find_by_name_kind(btf, "task_struct", BTF_KIND_STRUCT);
	if (id > 0) {
		int mt = 0;
		const auto off = [&](const char *n) {
			return btf_member_offset(btf, id, n, &mt);
		};
		l.size = (size_t)btf__resolve_size(btf, id);
		l.pid = off("pid");
		l.tgid = off("tgid");
		l.state = off("__state"); // 5.14+: state renamed to __state
		if (l.state < 0)
			l.state = off("state");
		l.nvcsw = off("nvcsw");
		l.nivcsw = off("nivcsw");
		l.comm = off("comm");
		int se_type = 0;
		long se = btf_member_offset(btf, id, "se", &se_type);
		// Validate the inner offset first so a failed lookup stays -1.
		long ser = se < 0 ? -1 :
				    btf_member_offset(btf, se_type,
						      "sum_exec_runtime", &mt);
		l.sum_exec_runtime = (se < 0 || ser < 0) ? -1 : se + ser;
	}
	btf__free(btf);
	// A partial match is unusable for a CO-RE program; keep func_id.
	if (l.size == 0 || l.pid < 0 || l.tgid < 0 || l.state < 0 ||
	    l.nvcsw < 0 || l.nivcsw < 0 || l.sum_exec_runtime < 0 ||
	    l.comm < 0)
		l = task_layout{};
	l.iter_task_func_id = func_id > 0 ? (uint32_t)func_id : 0;
	return l;
}
#else
static task_layout resolve_layout()
{
	return task_layout{};
}
#endif

static const task_layout &layout()
{
	static const task_layout resolved = resolve_layout();
	return resolved;
}

// Read a small procfs file into a NUL-terminated buffer.
static bool read_file(const char *path, char *buf, size_t cap)
{
	FILE *f = fopen(path, "re");
	if (!f)
		return false;
	size_t n = fread(buf, 1, cap - 1, f);
	fclose(f);
	if (!n)
		return false;
	buf[n] = '\0';
	return true;
}

// First whole line starting with `key` (incl. ':'); streamed so a final
// newline-less line cannot overrun.
static unsigned long read_status_field(const char *path, const char *key)
{
	FILE *f = fopen(path, "re");
	if (!f)
		return 0;
	const size_t klen = strlen(key);
	unsigned long value = 0;
	char line[256];
	for (bool at_start = true; fgets(line, sizeof(line), f);) {
		const size_t len = strlen(line);
		const bool whole = len > 0 && line[len - 1] == '\n';
		if (at_start && whole && strncmp(line, key, klen) == 0) {
			sscanf(line + klen, " %lu", &value);
			break;
		}
		at_start = whole;
	}
	fclose(f);
	return value;
}

// task_struct::__state per /proc stat char (include/linux/sched.h).
static uint32_t state_from_char(char c)
{
	static constexpr std::pair<char, uint32_t> states[] = {
		{ 'R', 0x0000 }, { 'S', 0x0001 }, { 'D', 0x0002 },
		{ 'T', 0x0104 }, { 't', 0x0008 }, { 'X', 0x0080 },
		{ 'Z', 0x0080 }, { 'P', 0x0040 }, { 'I', 0x0402 },
	};
	for (const auto &[ch, state] : states)
		if (ch == c)
			return state;
	return 0;
}

// Fill the BTF-shaped task buffer from /proc/<pid>/task/<tid>/{stat,status,
// schedstat}, mirroring pid/tid/comm into the perf-event override.
static bool snapshot_task(int pid, int tid, const task_layout &l,
			  uint8_t *buf, perf_sample_override *ov)
{
	char path[128], file[4096];
	snprintf(path, sizeof(path), "/proc/%d/task/%d/stat", pid, tid);
	if (!read_file(path, file, sizeof(file)))
		return false;
	const char *lp = strchr(file, '(');
	const char *rp = strrchr(file, ')');
	if (!lp || !rp || rp <= lp)
		return false;
	size_t cl = (size_t)(rp - lp - 1);
	if (cl >= 16)
		cl = 15;
	memset(buf, 0, l.size);
	memcpy(buf + l.comm, lp + 1, cl);
	ov->comm = reinterpret_cast<const char *>(buf + l.comm);
	ov->pid = pid;
	ov->tid = tid;
	const auto put = [&](long off, const void *v, size_t n) {
		memcpy(buf + off, v, n);
	};
	const int32_t t = tid, g = pid;
	const uint32_t st = state_from_char(rp[2]);
	put(l.pid, &t, sizeof(t));
	put(l.tgid, &g, sizeof(g));
	put(l.state, &st, sizeof(st));
	snprintf(path, sizeof(path), "/proc/%d/task/%d/status", pid, tid);
	const uint64_t nvcsw = read_status_field(path,
						 "voluntary_ctxt_switches:");
	const uint64_t nivcsw = read_status_field(
		path, "nonvoluntary_ctxt_switches:");
	put(l.nvcsw, &nvcsw, sizeof(nvcsw));
	put(l.nivcsw, &nivcsw, sizeof(nivcsw));
	snprintf(path, sizeof(path), "/proc/%d/task/%d/schedstat", pid, tid);
	unsigned long long runtime = 0;
	if (read_file(path, file, sizeof(file)) &&
	    sscanf(file, "%llu", &runtime) == 1)
		put(l.sum_exec_runtime, &runtime, sizeof(runtime));
	return true;
}

// Numeric entries of a /proc directory.
static std::vector<int> list_numeric(const char *dir_path)
{
	std::vector<int> out;
	DIR *dir = opendir(dir_path);
	if (!dir)
		return out;
	for (struct dirent *e; (e = readdir(dir));) {
		int v = 0;
		if (sscanf(e->d_name, "%d", &v) == 1 && v > 0)
			out.push_back(v);
	}
	closedir(dir);
	return out;
}

// Append all threads of process `pid` as (pid, tid) pairs.
static void append_threads(std::vector<std::pair<int, int>> &targets, int pid)
{
	char task_dir[64];
	snprintf(task_dir, sizeof(task_dir), "/proc/%d/task", pid);
	for (int tid : list_numeric(task_dir))
		targets.emplace_back(pid, tid);
}

// Resolve the link's (pid, tid) pairs. With neither pid nor tid the sweep
// walks the alive-agent processes, or caller-uid processes when none is alive.
static std::vector<std::pair<int, int>>
resolve_targets(uint32_t link_pid, uint32_t link_tid)
{
	std::vector<std::pair<int, int>> targets;
	if (link_tid != 0) {
		int pid = (int)link_pid;
		if (pid == 0) { // tid only: read its leader from
				// /proc/<tid>/status
			char status[64];
			snprintf(status, sizeof(status), "/proc/%u/status",
				 link_tid);
			pid = (int)read_status_field(status, "Tgid:");
		}
		if (pid > 0)
			targets.emplace_back(pid, (int)link_tid);
		return targets;
	}
	if (link_pid != 0) {
		append_threads(targets, (int)link_pid);
		return targets;
	}
	std::vector<int> pids;
	shm_holder.global_shared_memory.iterate_all_pids_in_alive_agent_set(
		[&](int pid) { pids.push_back(pid); });
	if (pids.empty()) {
		const uid_t me = getuid();
		for (int pid : list_numeric("/proc")) {
			char status[64];
			snprintf(status, sizeof(status), "/proc/%d/status",
				 pid);
			if ((uid_t)read_status_field(status, "Uid:") == me)
				pids.push_back(pid);
		}
	}
	for (int pid : pids)
		append_threads(targets, pid);
	return targets;
}

// Kernel UAPI iterator context; layout matches the kernel prefix exactly.
struct bpf_iter_meta {
	uint64_t seq, session_id, seq_num;
};
struct bpf_iter__task {
	bpf_iter_meta *meta;
	void *task;
};

// One BPF_ITER_CREATE sweep; on success output[0..out_len] holds the stream.
static int run_sweep(const bpf_link_handler &link, uint32_t link_pid,
		     uint32_t link_tid, std::span<uint8_t> output,
		     size_t &out_len)
{
	const task_layout &l = layout();
	if (l.size == 0)
		return -EOPNOTSUPP;
	const auto *ph = std::get_if<bpf_prog_handler>(
		&shm_holder.global_shared_memory.get_handler(link.prog_id));
	if (!ph)
		return -ENOENT;
	bpftime_prog prog(ph->insns.data(), ph->insns.size(),
			  ph->name.c_str());
	prog.set_prog_fd(link.prog_id);
	if (load_prog_and_helpers(&prog, bpftime_get_runtime_config()) < 0)
		return -EINVAL;
	std::vector<uint8_t> task_buf(l.size, 0);
	out_len = 0;
	static std::atomic<uint64_t> session_counter{ 1 };
	bpftime_iter_task_ctx state{};
	state.seq_token =
		session_counter.fetch_add(1, std::memory_order_relaxed);
	state.task_buf = task_buf.data();
	state.pid_off = l.pid;
	state.out = output;
	// Restore the thread-local BPF context when the sweep ends.
	struct sweep_guard {
		const perf_sample_override *prev_ov =
			current_perf_sample_override;
		bpftime_iter_task_ctx *prev_iter = current_iter_task_ctx;
		const bool outermost = bpftime_enter_bpf_exec();
		~sweep_guard()
		{
			current_perf_sample_override = prev_ov;
			current_iter_task_ctx = prev_iter;
			if (outermost)
				bpftime_leave_bpf_exec();
		}
	} guard;
	bpf_iter_meta meta{ state.seq_token, state.seq_token, 0 };
	bpf_iter__task iter_ctx{};
	iter_ctx.meta = &meta;
	current_iter_task_ctx = &state;
	auto targets = resolve_targets(link_pid, link_tid);
	targets.emplace_back(-1, -1); // Sentinel: final EOF pass, task == NULL.
	for (auto [pid, tid] : targets) {
		perf_sample_override ov{};
		if (pid > 0) {
			if (!snapshot_task(pid, tid, l, task_buf.data(), &ov))
				continue;
			struct timespec ts;
			clock_gettime(CLOCK_MONOTONIC, &ts);
			ov.ktime_ns = (uint64_t)ts.tv_sec * 1000000000ull +
				      (uint64_t)ts.tv_nsec;
			iter_ctx.task = task_buf.data();
			current_perf_sample_override = &ov;
		} else {
			iter_ctx.task = nullptr;
			current_perf_sample_override = nullptr;
		}
		meta.seq_num++;
		uint64_t retval = 0;
		if (prog.bpftime_prog_exec(&iter_ctx, sizeof(iter_ctx),
					   &retval) < 0)
			return -EINVAL;
	}
	out_len = state.out_len;
	return 0;
}

} // namespace iter_task
} // namespace bpftime

#endif // __linux__
#endif // BPFTIME_BPF_ITER_TASK_HPP
