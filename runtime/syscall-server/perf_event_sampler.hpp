/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_SYSCALL_SERVER_PERF_EVENT_SAMPLER_HPP
#define BPFTIME_SYSCALL_SERVER_PERF_EVENT_SAMPLER_HPP

#include "bpf_attach_ctx.hpp"
#include "bpftime_config.hpp"
#include "bpftime_prog.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "handler/link_handler.hpp"
#include "handler/perf_event_handler.hpp"
#include "seccomp_raw_syscall.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include <asm/perf_regs.h>
#include <linux/bpf_perf_event.h>
#include <linux/perf_event.h>
#endif

namespace bpftime
{

class software_perf_event_sampler {
    public:
	bpf_attach_ctx &attach_ctx() noexcept
	{
		return ctx_;
	}

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
	~software_perf_event_sampler()
	{
		close_all();
	}

	// Lock-free, signal-free, zero-extra-thread poll invoked from the
	// collector's existing epoll_wait loop.
	void poll()
	{
		if (busy_.test_and_set(std::memory_order_acquire))
			return;
		struct clear_guard {
			std::atomic_flag &flag;
			~clear_guard()
			{
				flag.clear(std::memory_order_release);
			}
		} guard{ busy_ };

		const auto now = std::chrono::steady_clock::now();
		if (has_polled_ &&
		    now - last_poll_ < std::chrono::milliseconds(5)) {
			return;
		}
		has_polled_ = true;
		last_poll_ = now;

		const auto *manager =
			shm_holder.global_shared_memory.get_manager();
		if (!manager)
			return;

		// Fast path: collect active deduplicated software perf specs.
		struct active_spec {
			int prog_id;
			int64_t config;
			int target_pid;
			uint64_t sample_period_or_freq;
			bool is_freq;
		};
		std::vector<active_spec> specs;
		for (size_t i = 0; i < manager->size(); ++i) {
			if (!manager->is_allocated(i))
				continue;
			const auto &h = manager->get_handler(i);
			if (!std::holds_alternative<bpf_link_handler>(h))
				continue;
			const auto &link = std::get<bpf_link_handler>(h);
			const int target_id = link.attach_target_id;
			if (target_id < 0 ||
			    static_cast<size_t>(target_id) >= manager->size() ||
			    !manager->is_allocated(target_id))
				continue;
			const auto &th = manager->get_handler(target_id);
			if (!std::holds_alternative<bpf_perf_event_handler>(th))
				continue;
			const auto &pe = std::get<bpf_perf_event_handler>(th);
			if (pe.type !=
				    static_cast<int>(
					    bpf_event_type::PERF_TYPE_SOFTWARE) ||
			    !pe.is_enabled() ||
			    !std::holds_alternative<
				    software_perf_event_shared_ptr>(pe.data))
				continue;
			const auto &sw =
				std::get<software_perf_event_shared_ptr>(
					pe.data);
			if (!sw ||
			    (sw->config != PERF_COUNT_SW_CPU_CLOCK &&
			     sw->config != PERF_COUNT_SW_TASK_CLOCK))
				continue;
			bool dup = false;
			for (const auto &s : specs) {
				if (s.prog_id == link.prog_id &&
				    s.config == sw->config &&
				    s.target_pid == sw->target_pid) {
					dup = true;
					break;
				}
			}
			if (!dup) {
				specs.push_back(active_spec{
					link.prog_id, sw->config,
					sw->target_pid,
					sw->sample_period_or_freq,
					sw->is_freq });
			}
		}

		if (specs.empty()) {
			if (!entries_.empty())
				close_all();
			return;
		}

		if (!has_reconciled_ ||
		    now - last_reconcile_ >= std::chrono::milliseconds(500)) {
			has_reconciled_ = true;
			last_reconcile_ = now;
			(void)ctx_.instantiate_progs_from_handlers(
				bpftime_get_runtime_config());
			reconcile_threads(specs);
		}

		drain_samples();
		if (wall_clock_enabled()) {
			poll_offcpu_wall_clock(specs, now);
		}
	}

	size_t attached_count() const noexcept
	{
		return entries_.size();
	}

	size_t idle_scans_size() const noexcept
	{
		return idle_scans_.size();
	}

	uint64_t lookup_cached_or_scan_tls(int pid, int tid)
	{
		return resolve_thread_tls(pid, tid);
	}

	static bool parse_proc_syscall_sp_pc(const char *buf, uint64_t &sp_out,
					     uint64_t &pc_out) noexcept
	{
		if (!buf || std::strncmp(buf, "running", 7) == 0)
			return false;
		// Format: <nr> <a0> <a1> <a2> <a3> <a4> <a5> <sp> <pc>
		const char *p = buf;
		int field = 0;
		uint64_t sp = 0;
		uint64_t pc = 0;
		while (*p && field < 9) {
			while (*p == ' ' || *p == '\t')
				++p;
			if (!*p || *p == '\n')
				break;
			char *end = nullptr;
			const uint64_t val = std::strtoull(p, &end, 0);
			if (end == p)
				return false;
			if (field == 7)
				sp = val;
			else if (field == 8)
				pc = val;
			p = end;
			++field;
		}
		if (field < 9 || sp == 0 || pc == 0)
			return false;
		sp_out = sp;
		pc_out = pc;
		return true;
	}

	static bool parse_proc_stat_state_and_ticks(const char *buf,
						    char &state_out,
						    uint64_t &ticks_out) noexcept
	{
		if (!buf)
			return false;
		// Fields after the closing ')' of comm:
		// 3:state 4:ppid ... 14:utime 15:stime
		const char *rp = std::strrchr(buf, ')');
		if (!rp)
			return false;
		const char *p = rp + 1;
		int field = 3;
		char st = '?';
		uint64_t utime = 0;
		uint64_t stime = 0;
		while (*p && field <= 15) {
			while (*p == ' ')
				++p;
			if (!*p)
				break;
			if (field == 3) {
				st = *p;
			} else if (field == 14) {
				utime = std::strtoull(p, nullptr, 10);
			} else if (field == 15) {
				stime = std::strtoull(p, nullptr, 10);
				state_out = st;
				ticks_out = utime + stime;
				return true;
			}
			while (*p && *p != ' ')
				++p;
			++field;
		}
		return false;
	}

	static bool parse_proc_stat_cpu_ticks(const char *buf,
					      uint64_t &ticks_out) noexcept
	{
		char st = '?';
		return parse_proc_stat_state_and_ticks(buf, st, ticks_out);
	}

    private:
	static constexpr size_t DATA_PAGES = 16; // 64 KiB SPSC ringbuf per tid (~7x 8 KiB stack samples)
	static constexpr uint32_t STACK_SAMPLE_BYTES = 8192;
	static constexpr size_t MAX_SAMPLES_PER_POLL = 256;

	struct tid_key {
		int prog_id;
		int64_t config;
		int tid;
		bool operator==(const tid_key &o) const noexcept
		{
			return prog_id == o.prog_id && config == o.config &&
			       tid == o.tid;
		}
	};
	struct tid_key_hash {
		size_t operator()(const tid_key &k) const noexcept
		{
			return (static_cast<size_t>(k.prog_id) << 32) ^
			       (static_cast<size_t>(k.config) << 16) ^
			       static_cast<size_t>(k.tid);
		}
	};
	struct perf_tid_entry {
		int fd = -1;
		int pid = 0;
		int tid = 0;
		int prog_id = -1;
		uint64_t sample_period = 0;
		void *mmap_base = MAP_FAILED;
		size_t mmap_len = 0;
		size_t data_size = 0;
		uint64_t tail = 0;
		char comm[16]{};
	};

	static uint64_t arch_user_regs_mask() noexcept
	{
#if defined(__x86_64__)
		return (1ULL << PERF_REG_X86_AX) | (1ULL << PERF_REG_X86_BX) |
		       (1ULL << PERF_REG_X86_CX) | (1ULL << PERF_REG_X86_DX) |
		       (1ULL << PERF_REG_X86_SI) | (1ULL << PERF_REG_X86_DI) |
		       (1ULL << PERF_REG_X86_BP) | (1ULL << PERF_REG_X86_SP) |
		       (1ULL << PERF_REG_X86_IP) |
		       (1ULL << PERF_REG_X86_FLAGS) |
		       (1ULL << PERF_REG_X86_CS) | (1ULL << PERF_REG_X86_SS) |
		       (1ULL << PERF_REG_X86_R8) | (1ULL << PERF_REG_X86_R9) |
		       (1ULL << PERF_REG_X86_R10) | (1ULL << PERF_REG_X86_R11) |
		       (1ULL << PERF_REG_X86_R12) | (1ULL << PERF_REG_X86_R13) |
		       (1ULL << PERF_REG_X86_R14) | (1ULL << PERF_REG_X86_R15);
#elif defined(__aarch64__)
		return ((1ULL << 33) - 1ULL); // X0..X29, LR(30), SP(31), PC(32)
#endif
	}

	static size_t compute_max_fds() noexcept
	{
		struct rlimit rl {};
		if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur > 256) {
			return std::min<size_t>(2048, rl.rlim_cur / 2);
		}
		return 256;
	}

	static void read_comm(int pid, int tid, char out[16]) noexcept
	{
		out[0] = '\0';
		char path[64];
		std::snprintf(path, sizeof(path), "/proc/%d/task/%d/comm", pid,
			      tid);
		FILE *f = std::fopen(path, "r");
		if (!f)
			return;
		if (std::fgets(out, 16, f)) {
			size_t n = std::strlen(out);
			if (n > 0 && out[n - 1] == '\n')
				out[n - 1] = '\0';
		}
		std::fclose(f);
	}

	static bool wall_clock_enabled() noexcept
	{
		const char *v = std::getenv("BPFTIME_PERF_WALL_CLOCK");
		return v && (v[0] == '1' || v[0] == 'y' || v[0] == 'Y' ||
			     v[0] == 't' || v[0] == 'T' || v[0] == 'a' ||
			     v[0] == 'A');
	}

	static bool wall_clock_all_workers() noexcept
	{
		const char *v = std::getenv("BPFTIME_PERF_WALL_CLOCK");
		return v && (v[0] == 'a' || v[0] == 'A');
	}

	static bool raw_vm_read(int pid, uintptr_t remote_addr, void *dst,
				size_t len) noexcept
	{
		if (pid <= 0 || remote_addr == 0 || !dst || len == 0)
			return false;
		struct iovec loc {
			dst, len
		};
		struct iovec rem {
			reinterpret_cast<void *>(remote_addr), len
		};
		return seccomp::raw_syscall(
			       SYS_process_vm_readv, pid,
			       reinterpret_cast<int64_t>(&loc), 1,
			       reinterpret_cast<int64_t>(&rem), 1, 0) ==
		       static_cast<int64_t>(len);
	}

	static int discover_self_tid_offset() noexcept
	{
#if defined(__x86_64__)
		static const int cached = []() -> int {
			uintptr_t base = 0;
			__asm__ volatile("mov %%fs:0, %0" : "=r"(base));
			if (base == 0)
				return -1;
			uint64_t p0 = 0;
			uint64_t p16 = 0;
			std::memcpy(&p0, reinterpret_cast<const void *>(base),
				    8);
			std::memcpy(&p16,
				    reinterpret_cast<const void *>(base + 16),
				    8);
			if (p0 != base || p16 != base)
				return -1;
			const int self_tid = static_cast<int>(
				seccomp::raw_syscall(SYS_gettid, 0, 0, 0, 0, 0,
						     0));
			if (self_tid <= 0)
				return -1;
			// Standard glibc x86_64 struct pthread::tid offset is 0x2d0.
			int v = 0;
			std::memcpy(&v,
				    reinterpret_cast<const void *>(base + 0x2d0),
				    4);
			if (v == self_tid)
				return 0x2d0;
			for (int off = 0x100; off < 0x600; off += 4) {
				std::memcpy(
					&v,
					reinterpret_cast<const void *>(base +
								       off),
					4);
				if (v == self_tid)
					return off;
			}
			return -1;
		}();
		return cached;
#else
		return -1;
#endif
	}

	static uint64_t make_tls_key(int pid, int tid) noexcept
	{
		return (static_cast<uint64_t>(static_cast<uint32_t>(pid))
			<< 32) |
		       static_cast<uint32_t>(tid);
	}

	size_t scan_process_tcb_tls(int pid)
	{
		const int tid_off = discover_self_tid_offset();
		if (tid_off < 0 || pid <= 0)
			return 0;
		// Collect live TIDs of pid so cross-glibc layout mismatches
		// cannot misattribute arbitrary integers as valid TIDs.
		std::vector<std::pair<int, int>> proc_tids;
		collect_proc_tids(pid, proc_tids);
		if (proc_tids.empty())
			return 0;
		std::unordered_set<int> valid_tids;
		valid_tids.reserve(proc_tids.size());
		for (const auto &[_, tid] : proc_tids)
			valid_tids.insert(tid);

		char path[64];
		std::snprintf(path, sizeof(path), "/proc/%d/maps", pid);
		FILE *f = std::fopen(path, "r");
		if (!f)
			return 0;

		std::vector<uint8_t> buf(65536);
		std::vector<uintptr_t> discovered;
		size_t found = 0;
		char line[512];
		while (std::fgets(line, sizeof(line), f)) {
			uintptr_t start = 0;
			uintptr_t end = 0;
			char perms[8] = {};
			if (std::sscanf(line, "%lx-%lx %7s", &start, &end,
					perms) != 3)
				continue;
			if (perms[0] != 'r' || perms[1] != 'w' ||
			    perms[3] != 'p')
				continue;
			// TCB / struct pthread resides in anonymous rw-p VMAs
			// (thread stack tops or ld.so main-thread TLS block).
			if (std::strchr(line, '/') != nullptr)
				continue;
			if (std::strstr(line, "[heap]") != nullptr ||
			    std::strstr(line, "[stack]") != nullptr ||
			    std::strstr(line, "[vvar]") != nullptr ||
			    std::strstr(line, "[vdso]") != nullptr)
				continue;
			if (end <= start)
				continue;
			const size_t sz = end - start;
			if (sz < 4096)
				continue;
			const uintptr_t scan_start =
				(sz <= 131072) ? start : (end - 65536);
			const size_t scan_len = end - scan_start;
			if (buf.size() < scan_len)
				buf.resize(scan_len);
			if (!raw_vm_read(pid, scan_start, buf.data(), scan_len))
				continue;
			const size_t limit =
				scan_len > static_cast<size_t>(tid_off + 4) ?
					(scan_len - tid_off - 4) :
					0;
			for (size_t off = 0; off <= limit; off += 16) {
				const uintptr_t cand = scan_start + off;
				uint64_t p0 = 0;
				std::memcpy(&p0, buf.data() + off, 8);
				if (p0 != cand)
					continue;
				uint64_t p16 = 0;
				std::memcpy(&p16, buf.data() + off + 16, 8);
				if (p16 != cand)
					continue;
				int tid = 0;
				std::memcpy(&tid, buf.data() + off + tid_off,
					    4);
				if (valid_tids.find(tid) != valid_tids.end()) {
					tls_cache_[make_tls_key(pid, tid)] =
						cand;
					discovered.push_back(cand);
					++found;
				}
			}
		}
		std::fclose(f);

		// Follow glibc struct pthread::list (at tid_off - 16) from
		// discovered worker threads so stacks merged below large mmaps
		// are also resolved in O(threads) tiny reads.
		if (tid_off >= 16 && !discovered.empty()) {
			const size_t list_off = static_cast<size_t>(tid_off - 16);
			std::unordered_set<uintptr_t> visited(
				discovered.begin(), discovered.end());
			std::vector<uintptr_t> queue = discovered;
			size_t hops = 0;
			while (!queue.empty() && hops < 4096) {
				const uintptr_t cur = queue.back();
				queue.pop_back();
				uint64_t links[2] = {};
				if (!raw_vm_read(pid, cur + list_off, links,
						 sizeof(links)))
					continue;
				for (uint64_t link_ptr : links) {
					if (link_ptr <= list_off ||
					    (link_ptr & 7u) != 0)
						continue;
					const uintptr_t next_tcb =
						static_cast<uintptr_t>(
							link_ptr - list_off);
					if (!visited.insert(next_tcb).second)
						continue;
					++hops;
					uint64_t hdr[3] = {};
					if (!raw_vm_read(pid, next_tcb, hdr,
							 sizeof(hdr)))
						continue;
					if (hdr[0] != next_tcb ||
					    hdr[2] != next_tcb)
						continue;
					int tid = 0;
					if (raw_vm_read(pid,
							next_tcb + tid_off,
							&tid, sizeof(tid)) &&
					    valid_tids.find(tid) !=
						    valid_tids.end()) {
						tls_cache_[make_tls_key(pid,
									tid)] =
							next_tcb;
						queue.push_back(next_tcb);
						++found;
					}
				}
			}
		}
		return found;
	}

	uint64_t resolve_thread_tls(int pid, int tid)
	{
		if (pid <= 0 || tid <= 0)
			return 0;
		const uint64_t key = make_tls_key(pid, tid);
		if (auto it = tls_cache_.find(key); it != tls_cache_.end())
			return it->second;
		const auto now = std::chrono::steady_clock::now();
		auto scan_it = next_tls_scan_.find(pid);
		if (scan_it != next_tls_scan_.end() && now < scan_it->second) {
			return 0;
		}
		const size_t found = scan_process_tcb_tls(pid);
		next_tls_scan_[pid] =
			now + std::chrono::seconds(found > 0 ? 1 : 30);
		if (auto it = tls_cache_.find(key); it != tls_cache_.end())
			return it->second;
		return 0;
	}

	static bool read_tid_stat(int pid, int tid, char &state_out,
				  uint64_t &ticks_out) noexcept
	{
		char path[64];
		std::snprintf(path, sizeof(path), "/proc/%d/task/%d/stat", pid,
			      tid);
		FILE *f = std::fopen(path, "r");
		if (!f)
			return false;
		char buf[512];
		const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
		std::fclose(f);
		if (n == 0)
			return false;
		buf[n] = '\0';
		return parse_proc_stat_state_and_ticks(buf, state_out,
						       ticks_out);
	}

	static bool read_tid_cpu_ticks(int pid, int tid,
				       uint64_t &ticks_out) noexcept
	{
		char st = '?';
		return read_tid_stat(pid, tid, st, ticks_out);
	}

	static bool read_tid_syscall_sp_pc(int pid, int tid, uint64_t &sp_out,
					   uint64_t &pc_out) noexcept
	{
		char path[64];
		std::snprintf(path, sizeof(path), "/proc/%d/task/%d/syscall",
			      pid, tid);
		FILE *f = std::fopen(path, "r");
		if (!f)
			return false;
		char buf[256];
		const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
		std::fclose(f);
		if (n == 0)
			return false;
		buf[n] = '\0';
		return parse_proc_syscall_sp_pc(buf, sp_out, pc_out);
	}

	static void collect_same_uid_pids(int self_pid,
					  std::unordered_set<int> &out)
	{
		const uid_t self_uid = geteuid();
		DIR *dir = opendir("/proc");
		if (!dir)
			return;
		while (struct dirent *ent = readdir(dir)) {
			if (ent->d_name[0] < '0' || ent->d_name[0] > '9')
				continue;
			int pid = std::atoi(ent->d_name);
			if (pid <= 0 || pid == self_pid)
				continue;
			char path[64];
			std::snprintf(path, sizeof(path), "/proc/%d", pid);
			struct stat st {};
			if (::stat(path, &st) == 0 && st.st_uid == self_uid) {
				out.insert(pid);
			}
		}
		closedir(dir);
	}

	static void collect_proc_tids(int pid,
				      std::vector<std::pair<int, int>> &out)
	{
		char path[64];
		std::snprintf(path, sizeof(path), "/proc/%d/task", pid);
		DIR *dir = opendir(path);
		if (!dir)
			return;
		while (struct dirent *ent = readdir(dir)) {
			if (ent->d_name[0] < '0' || ent->d_name[0] > '9')
				continue;
			int tid = std::atoi(ent->d_name);
			if (tid > 0)
				out.emplace_back(pid, tid);
		}
		closedir(dir);
	}

	void close_entry(perf_tid_entry &e) noexcept
	{
		if (e.mmap_base != MAP_FAILED && e.mmap_base != nullptr) {
			(void)seccomp::raw_syscall(
				SYS_munmap,
				reinterpret_cast<int64_t>(e.mmap_base),
				static_cast<int64_t>(e.mmap_len), 0, 0, 0, 0);
		}
		if (e.fd >= 0) {
			(void)seccomp::raw_syscall(SYS_close, e.fd, 0, 0, 0, 0,
						   0);
		}
	}

	void close_all() noexcept
	{
		for (auto &[_, e] : entries_)
			close_entry(e);
		entries_.clear();
		prev_cpu_ticks_.clear();
		idle_scans_.clear();
		missing_tls_logged_pids_.clear();
		tls_cache_.clear();
		next_tls_scan_.clear();
		wall_main_targets_.clear();
		wall_worker_targets_.clear();
		wall_worker_cursor_ = 0;
		oncpu_seen_tids_.clear();
		has_reconciled_ = false;
	}

	template <typename SpecVec> void reconcile_threads(const SpecVec &specs)
	{
		const int self_pid = getpid();
		const size_t page_size =
			static_cast<size_t>(sysconf(_SC_PAGESIZE));
		const size_t max_fds = compute_max_fds();

		struct candidate {
			size_t spec_idx;
			int pid;
			int tid;
			uint64_t delta_ticks;
		};

		std::unordered_set<tid_key, tid_key_hash> live_keys;
		std::unordered_set<int> live_tids;
		std::unordered_set<int> live_pids;
		std::vector<candidate> candidates;
		std::vector<std::pair<int, int>> pid_tids;
		wall_main_targets_.clear();
		wall_worker_targets_.clear();

		for (size_t si = 0; si < specs.size(); ++si) {
			const auto &spec = specs[si];
			pid_tids.clear();
			if (spec.target_pid > 0) {
				live_pids.insert(spec.target_pid);
				collect_proc_tids(spec.target_pid, pid_tids);
			} else {
				std::unordered_set<int> pids;
				shm_holder.global_shared_memory
					.iterate_all_pids_in_alive_agent_set(
						[&](int pid) {
							if (pid > 0 &&
							    pid != self_pid)
								pids.insert(
									pid);
						});
				collect_same_uid_pids(self_pid, pids);
				for (int pid : pids) {
					live_pids.insert(pid);
					collect_proc_tids(pid, pid_tids);
				}
			}
			for (const auto &[pid, tid] : pid_tids) {
				tid_key key{ spec.prog_id, spec.config, tid };
				live_keys.insert(key);
				live_tids.insert(tid);
				candidates.push_back(
					candidate{ si, pid, tid, 0 });
				wall_target wt{
					spec.prog_id, pid, tid,
					spec.is_freq ?
						0 :
						spec.sample_period_or_freq
				};
				if (tid == pid) {
					wall_main_targets_.push_back(wt);
				} else {
					wall_worker_targets_.push_back(wt);
				}
			}
		}

		// Update per-TID CPU tick deltas so multi-process jobs with
		// thousands of sleeping threads only spend perf FDs and kernel
		// mlock budget on CPU-active threads.
		const bool filter_idle = candidates.size() > 64;
		std::unordered_map<int, uint64_t> tid_delta;
		tid_delta.reserve(live_tids.size());
		for (const auto &c : candidates) {
			if (tid_delta.find(c.tid) != tid_delta.end())
				continue;
			uint64_t ticks = 0;
			uint64_t delta = 0;
			if (read_tid_cpu_ticks(c.pid, c.tid, ticks)) {
				auto it = prev_cpu_ticks_.find(c.tid);
				if (it != prev_cpu_ticks_.end()) {
					delta = ticks >= it->second ?
							(ticks - it->second) :
							0;
					it->second = ticks;
				} else {
					prev_cpu_ticks_.emplace(c.tid, ticks);
					// Newly discovered thread with nonzero
					// CPU already accumulated is eligible.
					delta = ticks > 0 ? 1 : 0;
				}
			}
			tid_delta.emplace(c.tid, delta);
			if (delta > 0) {
				idle_scans_[c.tid] = 0;
			} else {
				idle_scans_[c.tid] += 1;
			}
		}

		// Prune exited TIDs from both tracking maps independently.
		for (auto it = prev_cpu_ticks_.begin();
		     it != prev_cpu_ticks_.end();) {
			if (live_tids.find(it->first) == live_tids.end()) {
				it = prev_cpu_ticks_.erase(it);
			} else {
				++it;
			}
		}
		for (auto it = idle_scans_.begin(); it != idle_scans_.end();) {
			if (live_tids.find(it->first) == live_tids.end()) {
				it = idle_scans_.erase(it);
			} else {
				++it;
			}
		}
		for (auto it = tls_cache_.begin(); it != tls_cache_.end();) {
			const int tid =
				static_cast<int>(static_cast<uint32_t>(it->first));
			if (live_tids.find(tid) == live_tids.end()) {
				it = tls_cache_.erase(it);
			} else {
				++it;
			}
		}
		for (auto it = next_tls_scan_.begin();
		     it != next_tls_scan_.end();) {
			if (live_pids.find(it->first) == live_pids.end()) {
				missing_tls_logged_pids_.erase(it->first);
				it = next_tls_scan_.erase(it);
			} else {
				++it;
			}
		}

		// First reclaim exited and long-idle (3s+ zero CPU ticks) FDs
		// before opening new ones so hot threads never starve.
		for (auto it = entries_.begin(); it != entries_.end();) {
			const bool gone =
				live_keys.find(it->first) == live_keys.end();
			bool idle_evict = false;
			if (!gone && filter_idle) {
				auto is_it = idle_scans_.find(it->first.tid);
				idle_evict = is_it != idle_scans_.end() &&
					     is_it->second >= 6;
			}
			if (gone || idle_evict) {
				close_entry(it->second);
				it = entries_.erase(it);
			} else {
				++it;
			}
		}

		// Attach hottest active threads first.
		for (auto &c : candidates)
			c.delta_ticks = tid_delta[c.tid];
		std::sort(candidates.begin(), candidates.end(),
			  [](const candidate &a, const candidate &b) {
				  return a.delta_ticks > b.delta_ticks;
			  });

		for (const auto &c : candidates) {
			if (filter_idle && c.delta_ticks == 0)
				break;
			const auto &spec = specs[c.spec_idx];
			tid_key key{ spec.prog_id, spec.config, c.tid };
			if (entries_.find(key) != entries_.end())
				continue;
			if (entries_.size() >= max_fds)
				break;

			struct perf_event_attr pe {};
			pe.type = PERF_TYPE_SOFTWARE;
			pe.size = sizeof(pe);
			pe.config = static_cast<uint64_t>(spec.config);
			pe.freq = spec.is_freq ? 1 : 0;
			pe.sample_period =
				spec.sample_period_or_freq > 0 ?
					spec.sample_period_or_freq :
					(spec.is_freq ? 20ULL : 50000000ULL);
			pe.sample_type = PERF_SAMPLE_IP | PERF_SAMPLE_TID |
					 PERF_SAMPLE_TIME |
					 PERF_SAMPLE_REGS_USER |
					 PERF_SAMPLE_STACK_USER;
			pe.exclude_kernel = 1;
			pe.exclude_hv = 1;
			pe.sample_regs_user = arch_user_regs_mask();
			pe.sample_stack_user = STACK_SAMPLE_BYTES;

			int64_t fd = seccomp::raw_syscall(
				SYS_perf_event_open,
				reinterpret_cast<int64_t>(&pe), c.tid, -1, -1,
				PERF_FLAG_FD_CLOEXEC, 0);
			if (fd < 0)
				continue;

			const size_t data_size = DATA_PAGES * page_size;
			const size_t mmap_len = page_size + data_size;
			int64_t map_ret = seccomp::raw_syscall(
				SYS_mmap, 0, static_cast<int64_t>(mmap_len),
				PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
			if (map_ret < 0 && map_ret > -4096) {
				(void)seccomp::raw_syscall(SYS_close, fd, 0, 0,
							   0, 0, 0);
				break; // mlock/memory limit hit; retry next pass
			}
			perf_tid_entry e;
			e.fd = static_cast<int>(fd);
			e.pid = c.pid;
			e.tid = c.tid;
			e.prog_id = spec.prog_id;
			e.sample_period = spec.is_freq ? 0 : pe.sample_period;
			e.mmap_base = reinterpret_cast<void *>(map_ret);
			e.mmap_len = mmap_len;
			e.data_size = data_size;
			read_comm(c.pid, c.tid, e.comm);
			entries_.emplace(key, e);
		}
	}

	static void copy_from_ring(const uint8_t *ring, size_t ring_size,
				   uint64_t offset, uint8_t *dst,
				   size_t len) noexcept
	{
		const size_t mask = ring_size - 1;
		const size_t pos = static_cast<size_t>(offset) & mask;
		const size_t first = std::min(len, ring_size - pos);
		std::memcpy(dst, ring + pos, first);
		if (first < len)
			std::memcpy(dst + first, ring, len - first);
	}

	void handle_sample(const perf_tid_entry &e, const uint8_t *rec,
			   size_t len)
	{
		size_t off = sizeof(struct perf_event_header);
		if (off + 8 + 8 + 8 + 8 > len)
			return;

		uint64_t ip = 0;
		uint32_t sample_pid = 0;
		uint32_t sample_tid = 0;
		uint64_t sample_time = 0;
		uint64_t abi = 0;
		std::memcpy(&ip, rec + off, 8);
		off += 8;
		std::memcpy(&sample_pid, rec + off, 4);
		std::memcpy(&sample_tid, rec + off + 4, 4);
		off += 8;
		std::memcpy(&sample_time, rec + off, 8);
		off += 8;
		(void)sample_time;
		std::memcpy(&abi, rec + off, 8);
		off += 8;

		struct bpf_perf_event_data ctx {};
		ctx.sample_period = e.sample_period;
		ctx.addr = 0;

		uint64_t user_sp = 0;
		if (abi != PERF_SAMPLE_REGS_ABI_NONE) {
			const uint64_t rmask = arch_user_regs_mask();
			const size_t nregs =
				static_cast<size_t>(__builtin_popcountll(rmask));
			if (off + nregs * sizeof(uint64_t) > len)
				return;
			uint64_t regs_vals[36]{};
			std::memcpy(regs_vals, rec + off,
				    nregs * sizeof(uint64_t));
			off += nregs * sizeof(uint64_t);
#if defined(__x86_64__)
			size_t idx = 0;
			auto next_reg = [&]() -> uint64_t {
				return regs_vals[idx++];
			};
			ctx.regs.rax = next_reg();
			ctx.regs.rbx = next_reg();
			ctx.regs.rcx = next_reg();
			ctx.regs.rdx = next_reg();
			ctx.regs.rsi = next_reg();
			ctx.regs.rdi = next_reg();
			ctx.regs.rbp = next_reg();
			ctx.regs.rsp = next_reg();
			ctx.regs.rip = next_reg();
			ctx.regs.eflags = next_reg();
			ctx.regs.cs = next_reg();
			ctx.regs.ss = next_reg();
			ctx.regs.r8 = next_reg();
			ctx.regs.r9 = next_reg();
			ctx.regs.r10 = next_reg();
			ctx.regs.r11 = next_reg();
			ctx.regs.r12 = next_reg();
			ctx.regs.r13 = next_reg();
			ctx.regs.r14 = next_reg();
			ctx.regs.r15 = next_reg();
			if (ctx.regs.cs == 0)
				ctx.regs.cs = 0x33;
			if (ctx.regs.ss == 0)
				ctx.regs.ss = 0x2b;
			if (ctx.regs.rip == 0)
				ctx.regs.rip = ip;
			user_sp = ctx.regs.rsp;
#elif defined(__aarch64__)
			for (int i = 0; i < 31; ++i)
				ctx.regs.regs[i] = regs_vals[i];
			ctx.regs.sp = regs_vals[31];
			ctx.regs.pc = regs_vals[32] ? regs_vals[32] : ip;
			user_sp = ctx.regs.sp;
#endif
		} else {
#if defined(__x86_64__)
			ctx.regs.rip = ip;
			ctx.regs.cs = 0x33;
			ctx.regs.ss = 0x2b;
#elif defined(__aarch64__)
			ctx.regs.pc = ip;
#endif
		}

		const uint8_t *stack_ptr = nullptr;
		size_t dyn_size = 0;
		if (off + sizeof(uint64_t) <= len) {
			uint64_t stack_size = 0;
			std::memcpy(&stack_size, rec + off, 8);
			off += 8;
			if (stack_size > 0 &&
			    off + stack_size + sizeof(uint64_t) <= len) {
				stack_ptr = rec + off;
				uint64_t ds = 0;
				std::memcpy(&ds, rec + off + stack_size, 8);
				dyn_size = static_cast<size_t>(
					std::min<uint64_t>(ds, stack_size));
			}
		}

		bpftime_prog *prog = ctx_.find_instantiated_prog(e.prog_id);
		if (!prog) {
			(void)ctx_.instantiate_progs_from_handlers(
				bpftime_get_runtime_config());
			prog = ctx_.find_instantiated_prog(e.prog_id);
			if (!prog)
				return;
		}

		const int pid = sample_pid ? static_cast<int>(sample_pid) :
					     e.pid;
		const int tid = sample_tid ? static_cast<int>(sample_tid) :
					     e.tid;
		if (wall_clock_enabled())
			oncpu_seen_tids_.insert(tid);
		const uint64_t fsbase = resolve_thread_tls(pid, tid);
		if (fsbase == 0 && missing_tls_logged_pids_.insert(pid).second) {
			SPDLOG_WARN(
				"software_perf_event_sampler: missing thread TLS fsbase for pid={} tid={}",
				pid, tid);
		}

		perf_sample_override ov;
		ov.pid = pid;
		ov.tid = tid;
		ov.fsbase = fsbase;
		ov.stack_rsp = user_sp;
		ov.stack_data = stack_ptr;
		ov.stack_len = dyn_size;
		ov.comm = e.comm[0] ? e.comm : nullptr;

		const auto *prev_ov = current_perf_sample_override;
		current_perf_sample_override = &ov;
		uint64_t ret = 0;
		(void)prog->bpftime_prog_exec(&ctx, sizeof(ctx), &ret);
		current_perf_sample_override = prev_ov;
	}

	void drain_samples()
	{
		const size_t page_size =
			static_cast<size_t>(sysconf(_SC_PAGESIZE));
		size_t processed = 0;
		std::vector<uint8_t> scratch;

		for (auto &[_, e] : entries_) {
			if (processed >= MAX_SAMPLES_PER_POLL)
				break;
			auto *hdr = reinterpret_cast<perf_event_mmap_page *>(
				e.mmap_base);
			const uint8_t *ring =
				reinterpret_cast<const uint8_t *>(e.mmap_base) +
				page_size;
			const uint64_t head = __atomic_load_n(
				&hdr->data_head, __ATOMIC_ACQUIRE);
			uint64_t tail = e.tail;
			while (tail < head && processed < MAX_SAMPLES_PER_POLL) {
				struct perf_event_header rh {};
				copy_from_ring(ring, e.data_size, tail,
					       reinterpret_cast<uint8_t *>(&rh),
					       sizeof(rh));
				if (rh.size < sizeof(rh) ||
				    rh.size > e.data_size ||
				    tail + rh.size > head) {
					tail = head;
					break;
				}
				if (rh.type == PERF_RECORD_SAMPLE) {
					if (scratch.size() < rh.size)
						scratch.resize(rh.size);
					copy_from_ring(ring, e.data_size, tail,
						       scratch.data(), rh.size);
					handle_sample(e, scratch.data(),
						      rh.size);
					++processed;
				}
				tail += rh.size;
			}
			if (tail != e.tail) {
				e.tail = tail;
				__atomic_store_n(&hdr->data_tail, tail,
						 __ATOMIC_RELEASE);
			}
		}
	}

	template <typename SpecVec>
	void poll_offcpu_wall_clock(
		const SpecVec &specs,
		std::chrono::steady_clock::time_point now)
	{
		if (specs.empty() ||
		    (wall_main_targets_.empty() && wall_worker_targets_.empty()))
			return;
		// Derive wall-clock cadence from first spec frequency (default 10 Hz / 100 ms,
		// clamped to [50 ms, 1000 ms]).
		uint64_t hz = 10;
		if (specs[0].is_freq && specs[0].sample_period_or_freq > 0) {
			hz = std::clamp<uint64_t>(
				specs[0].sample_period_or_freq, 1, 20);
		}
		const auto interval = std::chrono::milliseconds(1000 / hz);
		if (has_wall_polled_ && now - last_wall_poll_ < interval)
			return;
		has_wall_polled_ = true;
		last_wall_poll_ = now;

		uint8_t stack_buf[STACK_SAMPLE_BYTES];
		size_t emitted = 0;

		auto sample_one = [&](const wall_target &wt) {
			if (oncpu_seen_tids_.find(wt.tid) !=
			    oncpu_seen_tids_.end())
				return;
			char state = '?';
			uint64_t ticks = 0;
			if (!read_tid_stat(wt.pid, wt.tid, state, ticks))
				return;
			if (state != 'S' && state != 'D')
				return;
			uint64_t sp = 0;
			uint64_t pc = 0;
			if (!read_tid_syscall_sp_pc(wt.pid, wt.tid, sp, pc))
				return;

			// Read stationary user stack from SP in 4 KiB chunks so
			// hitting the top of the stack VMA keeps the valid prefix.
			size_t stack_len = 0;
			while (stack_len < STACK_SAMPLE_BYTES) {
				const uintptr_t addr =
					static_cast<uintptr_t>(sp) + stack_len;
				const size_t page_rem = 4096 - (addr & 4095u);
				const size_t chunk = std::min(
					page_rem,
					STACK_SAMPLE_BYTES - stack_len);
				if (!raw_vm_read(wt.pid, addr,
						 stack_buf + stack_len, chunk))
					break;
				stack_len += chunk;
			}

			bpftime_prog *prog =
				ctx_.find_instantiated_prog(wt.prog_id);
			if (!prog) {
				(void)ctx_.instantiate_progs_from_handlers(
					bpftime_get_runtime_config());
				prog = ctx_.find_instantiated_prog(wt.prog_id);
				if (!prog)
					return;
			}

			struct bpf_perf_event_data ctx {};
			ctx.sample_period = wt.sample_period;
#if defined(__x86_64__)
			ctx.regs.rip = pc;
			ctx.regs.rsp = sp;
			ctx.regs.cs = 0x33;
			ctx.regs.ss = 0x2b;
#elif defined(__aarch64__)
			ctx.regs.pc = pc;
			ctx.regs.sp = sp;
#endif
			char comm[16] = {};
			read_comm(wt.pid, wt.tid, comm);
			const uint64_t fsbase =
				resolve_thread_tls(wt.pid, wt.tid);

			perf_sample_override ov;
			ov.pid = wt.pid;
			ov.tid = wt.tid;
			ov.fsbase = fsbase;
			ov.stack_rsp = sp;
			ov.stack_data = stack_len > 0 ? stack_buf : nullptr;
			ov.stack_len = stack_len;
			ov.comm = comm[0] ? comm : nullptr;

			const auto *prev_ov = current_perf_sample_override;
			current_perf_sample_override = &ov;
			uint64_t ret = 0;
			(void)prog->bpftime_prog_exec(&ctx, sizeof(ctx), &ret);
			current_perf_sample_override = prev_ov;
			++emitted;
		};

		// Sample all process main threads first so coordinator/driver
		// processes are never starved by thousands of sleeping worker
		// threads. For secondary worker threads, default mode (=1)
		// samples only recently-active threads (idle_scans < 6) so
		// thousands of idle runtime/RPC pool threads do not flood the
		// event ring buffer; set BPFTIME_PERF_WALL_CLOCK=all to include
		// permanently idle worker threads as well.
		for (const auto &wt : wall_main_targets_) {
			if (emitted >= MAX_SAMPLES_PER_POLL)
				break;
			sample_one(wt);
		}
		const bool include_idle_workers = wall_clock_all_workers();
		if (!wall_worker_targets_.empty() &&
		    emitted < MAX_SAMPLES_PER_POLL) {
			const size_t n = wall_worker_targets_.size();
			if (wall_worker_cursor_ >= n)
				wall_worker_cursor_ = 0;
			size_t checked = 0;
			while (checked < n && emitted < MAX_SAMPLES_PER_POLL) {
				const auto &wt = wall_worker_targets_
					[wall_worker_cursor_];
				wall_worker_cursor_ =
					(wall_worker_cursor_ + 1) % n;
				++checked;
				if (!include_idle_workers) {
					auto it = idle_scans_.find(wt.tid);
					if (it == idle_scans_.end() ||
					    it->second >= 6)
						continue;
				}
				sample_one(wt);
			}
		}
		oncpu_seen_tids_.clear();
	}

	struct wall_target {
		int prog_id;
		int pid;
		int tid;
		uint64_t sample_period;
	};

	std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
	bpf_attach_ctx ctx_;
	std::unordered_map<tid_key, perf_tid_entry, tid_key_hash> entries_;
	std::unordered_map<int, uint64_t> prev_cpu_ticks_;
	std::unordered_map<int, uint32_t> idle_scans_;
	std::unordered_set<int> missing_tls_logged_pids_;
	std::unordered_map<uint64_t, uint64_t> tls_cache_;
	std::unordered_map<int, std::chrono::steady_clock::time_point>
		next_tls_scan_;
	std::vector<wall_target> wall_main_targets_;
	std::vector<wall_target> wall_worker_targets_;
	size_t wall_worker_cursor_ = 0;
	std::unordered_set<int> oncpu_seen_tids_;
	bool has_polled_ = false;
	bool has_reconciled_ = false;
	bool has_wall_polled_ = false;
	std::chrono::steady_clock::time_point last_poll_{};
	std::chrono::steady_clock::time_point last_reconcile_{};
	std::chrono::steady_clock::time_point last_wall_poll_{};
#else
	void poll() {}

    private:
	bpf_attach_ctx ctx_;
#endif
};

inline software_perf_event_sampler &get_software_perf_sampler()
{
	static software_perf_event_sampler sampler;
	return sampler;
}

} // namespace bpftime

#endif // BPFTIME_SYSCALL_SERVER_PERF_EVENT_SAMPLER_HPP
