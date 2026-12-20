/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_PERF_EVENT_SAMPLER_HPP
#define BPFTIME_PERF_EVENT_SAMPLER_HPP

#include "bpf_attach_ctx.hpp"
#include "bpftime_config.hpp"
#include "bpftime_prog.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "handler/link_handler.hpp"
#include "handler/perf_event_handler.hpp"
#include "raw_syscall.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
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
#include <time.h>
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
	bpf_attach_ctx &attach_ctx() noexcept { return ctx_; }

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
	~software_perf_event_sampler()
	{
		if (bpftime_global_shm_is_initialized()) {
			if (auto *r = shm_holder.global_shared_memory
					      .get_async_tail_call_ring()) {
				const auto enq = r->enqueued.load(std::memory_order_relaxed);
				const auto fb = r->sync_fallbacks.load(std::memory_order_relaxed);
				const auto dead = r->dead_skipped.load(std::memory_order_relaxed);
				if (enq || fb || dead)
					SPDLOG_INFO("Async exec summary: enqueued={}, consumed={}, sync_fallbacks={}, dead_skipped={}",
						    enq, r->consumed.load(std::memory_order_relaxed), fb, dead);
			}
		}
		close_all();
	}

	size_t drain_async_tail_calls()
	{
		if (!bpftime_global_shm_is_initialized() ||
		    !shm_holder.global_shared_memory.has_async_tail_call_ring())
			return 0;
		if (busy_.test_and_set(std::memory_order_acquire))
			return 0;
		busy_clear_guard guard{ busy_ };
		return drain_async_tail_calls_locked();
	}

	// Lock-free, signal-free, zero-extra-thread poll invoked inline from
	// the collector's existing epoll_wait loop.
	void poll()
	{
		if (busy_.test_and_set(std::memory_order_acquire))
			return;
		busy_clear_guard guard{ busy_ };

		(void)drain_async_tail_calls_locked();
		if (!entries_.empty())
			drain_samples();
		const auto now = std::chrono::steady_clock::now();
		if (has_polled_ && now - last_poll_ < std::chrono::milliseconds(5))
			return;
		has_polled_ = true;
		last_poll_ = now;

		const auto *mgr = shm_holder.global_shared_memory.get_manager();
		if (!mgr)
			return;

		struct active_spec {
			int prog_id;
			int64_t config;
			int target_pid;
			uint64_t rate;
			bool is_freq;
		};
		std::vector<active_spec> specs;
		for (size_t i = 0; i < mgr->size(); ++i) {
			if (!mgr->is_allocated(i))
				continue;
			const auto *link = std::get_if<bpf_link_handler>(&mgr->get_handler(i));
			if (!link || link->attach_target_id < 0 ||
			    static_cast<size_t>(link->attach_target_id) >= mgr->size() ||
			    !mgr->is_allocated(link->attach_target_id))
				continue;
			const auto *pe = std::get_if<bpf_perf_event_handler>(&mgr->get_handler(link->attach_target_id));
			if (!pe || !pe->is_enabled() ||
			    pe->type != static_cast<int>(bpf_event_type::PERF_TYPE_SOFTWARE))
				continue;
			const auto *sw_raw = pe->try_get_software_perf_data();
			if (!sw_raw)
				continue;
			const auto &sw = *sw_raw;
			if (sw.config != PERF_COUNT_SW_CPU_CLOCK && sw.config != PERF_COUNT_SW_TASK_CLOCK)
				continue;
			if (std::none_of(specs.begin(), specs.end(), [&](const active_spec &s) {
				    return s.prog_id == link->prog_id && s.config == sw.config &&
					   s.target_pid == sw.target_pid;
			    })) {
				specs.push_back({ link->prog_id, sw.config, sw.target_pid,
						  sw.sample_period_or_freq, sw.is_freq });
			}
		}
		if (specs.empty()) {
			if (!entries_.empty() || wall_target_count_ != 0)
				close_all();
			return;
		}
		if (!has_reconciled_ || now - last_reconcile_ >= std::chrono::milliseconds(500)) {
			has_reconciled_ = true;
			last_reconcile_ = now;
			(void)ctx_.instantiate_progs_from_handlers(bpftime_get_runtime_config());
			reconcile_threads(specs);
		}
		drain_samples();
		sample_wall_clock_threads();
	}

	size_t attached_count() const noexcept { return entries_.size(); }
	size_t idle_scans_size() const noexcept { return tid_activity_.size(); }
	uint64_t lookup_cached_or_scan_tls(int pid, int tid) { return resolve_thread_tls(pid, tid); }

	static bool parse_proc_stat_cpu_ticks(const char *buf, uint64_t &ticks_out) noexcept
	{
		const char *p = buf ? std::strrchr(buf, ')') : nullptr;
		if (!p)
			return false;
		++p;
		uint64_t utime = 0;
		for (int field = 3; *p && field <= 15; ++field) {
			while (*p == ' ')
				++p;
			if (!*p)
				break;
			if (field == 14) {
				utime = std::strtoull(p, nullptr, 10);
			} else if (field == 15) {
				ticks_out = utime + std::strtoull(p, nullptr, 10);
				return true;
			}
			while (*p && *p != ' ')
				++p;
		}
		return false;
	}

	static constexpr size_t DEFAULT_DATA_BYTES = 65536; // 64 KiB SPSC ring per tid (16x4KiB or 1x64KiB)
	static constexpr size_t MIN_DATA_PAGES = 1;
	static constexpr size_t MAX_DATA_PAGES = 1024;
	static constexpr uint32_t DEFAULT_STACK_SAMPLE_BYTES = 8192;
	static constexpr uint32_t MIN_STACK_SAMPLE_BYTES = 1024;
	static constexpr uint32_t MAX_STACK_SAMPLE_BYTES = 65528; // perf_event limit

	static bool parse_env_u64(const char *name, uint64_t &out) noexcept
	{
		const char *raw = std::getenv(name);
		if (!raw || raw[0] < '0' || raw[0] > '9')
			return false;
		const char *end = raw + std::strlen(raw);
		uint64_t val = 0;
		auto [ptr, ec] = std::from_chars(raw, end, val, 10);
		if (ec != std::errc{} || ptr != end)
			return false;
		out = val;
		return true;
	}

	static uint32_t configured_stack_sample_bytes() noexcept
	{
		uint64_t v = 0;
		if (!parse_env_u64("BPFTIME_PERF_STACK_BYTES", v) || v == 0)
			return DEFAULT_STACK_SAMPLE_BYTES;
		const uint64_t clamped = std::clamp<uint64_t>(
			v, MIN_STACK_SAMPLE_BYTES, MAX_STACK_SAMPLE_BYTES);
		return static_cast<uint32_t>(clamped & ~uint64_t{ 7 });
	}

	static size_t configured_ring_data_pages(uint32_t stack_bytes,
						 size_t page_size) noexcept
	{
		const size_t ps = page_size ? page_size : 4096;
		const size_t default_pages = std::max<size_t>(
			MIN_DATA_PAGES, (DEFAULT_DATA_BYTES + ps - 1) / ps);
		uint64_t v = default_pages;
		uint64_t parsed = 0;
		if (parse_env_u64("BPFTIME_PERF_RING_PAGES", parsed) && parsed > 0)
			v = parsed;
		// Leave room for at least two full-size samples (header + regs + stack)
		// without multiplying beyond a 64 KiB page's capacity on 64 KiB kernels.
		const size_t min_for_stack =
			((static_cast<size_t>(stack_bytes) + 4096) * 2 + ps - 1) / ps;
		size_t want = static_cast<size_t>(std::min<uint64_t>(v, MAX_DATA_PAGES));
		want = std::max(want, std::max(MIN_DATA_PAGES, min_for_stack));
		size_t pow2 = MIN_DATA_PAGES;
		while (pow2 < want && pow2 < MAX_DATA_PAGES)
			pow2 <<= 1;
		return std::min(pow2, MAX_DATA_PAGES);
	}

    private:
	static constexpr size_t MAX_SAMPLES_PER_POLL = 256;
	// Combined on-CPU + out-of-process blocked-thread wall-clock sampling
	// uses a fixed, preallocated target table (zero runtime heap storage).
	static constexpr size_t MAX_WALL_TARGETS = 2048;
	static constexpr size_t MAX_WALL_SAMPLES_PER_TICK = 256;
	static constexpr size_t MAX_WALL_BG_SAMPLES_PER_TICK = 16;
	static constexpr uint64_t MAX_WALL_BG_SAMPLES_PER_SEC = 500;
	static constexpr size_t WALL_STACK_BUF_BYTES = 8192;

	struct busy_clear_guard {
		std::atomic_flag &flag;
		~busy_clear_guard() { flag.clear(std::memory_order_release); }
	};
	struct perf_tid_entry {
		int fd = -1, pid = 0, tid = 0, prog_id = -1;
		int64_t config = 0;
		uint64_t sample_period = 0, tail = 0;
		void *mmap_base = MAP_FAILED;
		size_t mmap_len = 0, data_size = 0;
		bool has_monotonic_time = false;
		char comm[16]{};
	};
	struct tid_activity {
		uint64_t ticks = 0, delta = 0, gen = 0;
		uint32_t idle = 0;
	};

	// One blocked-thread wall-clock target. next_due_ns carries the
	// target's own schedule, so mixed-rate specs (e.g. 1 Hz and 20 Hz)
	// each fire at their configured period instead of sharing one global
	// tick. A zero next_due_ns means the target is due immediately.
	struct wall_target {
		int prog_id = -1;
		int64_t config = 0;
		uint64_t period_ns = 50000000ULL, sample_period = 0;
		uint64_t next_due_ns = 0;
		int pid = 0, tid = 0;
	};

	static uint64_t monotonic_now_ns() noexcept
	{
		struct timespec ts {};
		if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
			return 0;
		return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
		       static_cast<uint64_t>(ts.tv_nsec);
	}

	template <typename Spec>
	static uint64_t spec_period_ns(const Spec &spec) noexcept
	{
		uint64_t raw = 50000000ULL;
		if (spec.rate > 0)
			raw = spec.is_freq ?
				1000000000ULL / spec.rate : spec.rate;
		return std::max<uint64_t>(raw, 1000000ULL);
	}

	// /proc/<tid>/syscall is "<nr> <a0>..<a5> <sp> <pc>" with hex (0x)
	// values; a "running", empty or unparseable line has no reliable regs.
	static bool parse_proc_syscall_sp_pc(const char *buf, uint64_t &sp_out,
					     uint64_t &pc_out) noexcept
	{
		if (!buf)
			return false;
		const char *p = buf;
		while (*p == ' ' || *p == '\t')
			++p;
		if (*p == '\0' || *p == 'r') // "running"
			return false;
		long sp = 0, pc = 0; // %i/%li accept decimal and 0x hex.
		// Skip the syscall number and six arguments, then read sp/pc.
		// %*i suppresses without a length modifier to avoid -Wformat.
		static const char syscall_fmt[] =
			"%*i %*i %*i %*i %*i %*i %*i %li %li";
		if (std::sscanf(buf, syscall_fmt, &sp, &pc) != 2 ||
		    sp == 0 || pc == 0)
			return false;
		sp_out = static_cast<uint64_t>(sp);
		pc_out = static_cast<uint64_t>(pc);
		return true;
	}

	template <typename T> static T load_unaligned(const void *p) noexcept
	{
		T v{};
		std::memcpy(&v, p, sizeof(v));
		return v;
	}

	static uint64_t arch_user_regs_mask() noexcept
	{
#if defined(__x86_64__)
		return (1ULL << PERF_REG_X86_AX) | (1ULL << PERF_REG_X86_BX) |
		       (1ULL << PERF_REG_X86_CX) | (1ULL << PERF_REG_X86_DX) |
		       (1ULL << PERF_REG_X86_SI) | (1ULL << PERF_REG_X86_DI) |
		       (1ULL << PERF_REG_X86_BP) | (1ULL << PERF_REG_X86_SP) |
		       (1ULL << PERF_REG_X86_IP) | (1ULL << PERF_REG_X86_FLAGS) |
		       (1ULL << PERF_REG_X86_CS) | (1ULL << PERF_REG_X86_SS) |
		       (1ULL << PERF_REG_X86_R8) | (1ULL << PERF_REG_X86_R9) |
		       (1ULL << PERF_REG_X86_R10) | (1ULL << PERF_REG_X86_R11) |
		       (1ULL << PERF_REG_X86_R12) | (1ULL << PERF_REG_X86_R13) |
		       (1ULL << PERF_REG_X86_R14) | (1ULL << PERF_REG_X86_R15);
#elif defined(__aarch64__)
		return (1ULL << 33) - 1ULL; // X0..X29, LR, SP, PC
#endif
	}

	static size_t compute_max_fds() noexcept
	{
		struct rlimit rl {};
		return (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur > 256) ?
			       std::min<size_t>(2048, rl.rlim_cur / 2) : 256;
	}

	static size_t read_proc_file(const char *path, char *buf, size_t cap) noexcept
	{
		FILE *f = std::fopen(path, "r");
		if (!f)
			return 0;
		const size_t n = std::fread(buf, 1, cap - 1, f);
		std::fclose(f);
		buf[n] = '\0';
		return n;
	}

	static bool raw_vm_read(int pid, uintptr_t addr, void *dst, size_t len) noexcept
	{
		if (pid <= 0 || !addr || !dst || !len)
			return false;
		struct iovec loc{ dst, len }, rem{ reinterpret_cast<void *>(addr), len };
		return raw_syscall(SYS_process_vm_readv, pid, reinterpret_cast<int64_t>(&loc), 1,
			       reinterpret_cast<int64_t>(&rem), 1) == static_cast<int64_t>(len);
	}

	static int discover_self_tid_offset() noexcept
	{
#if defined(__x86_64__)
		static const int cached = []() -> int {
			uintptr_t base = 0;
			__asm__ volatile("mov %%fs:0, %0" : "=r"(base));
			if (!base)
				return -1;
			uint64_t hdr[3] = {};
			std::memcpy(hdr, reinterpret_cast<const void *>(base), sizeof(hdr));
			if (hdr[0] != base || hdr[2] != base)
				return -1;
			const int self_tid = static_cast<int>(raw_syscall(SYS_gettid));
			auto eq = [&](int off) {
				return load_unaligned<int>(reinterpret_cast<const void *>(base + off)) == self_tid;
			};
			if (eq(0x2d0))
				return 0x2d0;
			for (int off = 0x100; off <= 0x600; off += 4)
				if (eq(off))
					return off;
			return -1;
		}();
		return cached;
#else
		return -1;
#endif
	}

	static uint64_t make_tls_key(int pid, int tid) noexcept
	{
		return (static_cast<uint64_t>(static_cast<uint32_t>(pid)) << 32) |
		       static_cast<uint32_t>(tid);
	}

	static uint64_t make_entry_key(int prog_id, int64_t config, int tid) noexcept
	{
		return (static_cast<uint64_t>(static_cast<uint32_t>(prog_id)) << 23) |
		       (static_cast<uint64_t>(config) << 22) |
		       static_cast<uint32_t>(tid);
	}

	static void collect_proc_tids(int pid, std::vector<std::pair<int, int>> &out)
	{
		char path[64];
		std::snprintf(path, sizeof(path), "/proc/%d/task", pid);
		if (DIR *dir = opendir(path)) {
			while (auto *ent = readdir(dir))
				if (ent->d_name[0] >= '0' && ent->d_name[0] <= '9')
					if (int tid = std::atoi(ent->d_name); tid > 0)
						out.emplace_back(pid, tid);
			closedir(dir);
		}
	}

	static void collect_same_uid_pids(int self_pid, std::unordered_set<int> &out)
	{
		const uid_t self_uid = geteuid();
		DIR *dir = opendir("/proc");
		if (!dir)
			return;
		while (auto *ent = readdir(dir)) {
			if (ent->d_name[0] < '0' || ent->d_name[0] > '9')
				continue;
			int pid = std::atoi(ent->d_name);
			if (pid <= 0 || pid == self_pid)
				continue;
			char path[64];
			std::snprintf(path, sizeof(path), "/proc/%d", pid);
			struct stat st {};
			if (::stat(path, &st) == 0 && st.st_uid == self_uid)
				out.insert(pid);
		}
		closedir(dir);
	}

	// Scan anonymous rw-p VMAs for glibc x86_64 tcbhead_t dual self-pointer
	// and walk struct pthread::list (tid_off - 16), validating every TID
	// against /proc/<pid>/task so cross-glibc layouts cannot misattribute.
	size_t scan_process_tcb_tls(int pid)
	{
		const int tid_off = discover_self_tid_offset();
		if (tid_off < 0 || pid <= 0)
			return 0;
		std::vector<std::pair<int, int>> proc_tids;
		collect_proc_tids(pid, proc_tids);
		if (proc_tids.empty())
			return 0;
		std::unordered_set<int> valid_tids;
		for (const auto &[_, tid] : proc_tids)
			valid_tids.insert(tid);

		char path[64], line[512];
		std::snprintf(path, sizeof(path), "/proc/%d/maps", pid);
		FILE *f = std::fopen(path, "r");
		if (!f)
			return 0;

		std::vector<uint8_t> buf(65536);
		std::vector<uintptr_t> queue;
		std::unordered_set<uintptr_t> visited;
		size_t found = 0;
		auto record = [&](uintptr_t tcb, int tid) {
			if (valid_tids.count(tid) && visited.insert(tcb).second) {
				tls_cache_[make_tls_key(pid, tid)] = tcb;
				queue.push_back(tcb);
				++found;
			}
		};

		while (std::fgets(line, sizeof(line), f)) {
			uintptr_t start = 0, end = 0;
			char perms[8] = {};
			if (std::sscanf(line, "%lx-%lx %7s", &start, &end, perms) != 3 ||
			    perms[0] != 'r' || perms[1] != 'w' || perms[3] != 'p' ||
			    end <= start || std::strchr(line, '/') ||
			    std::strstr(line, "[heap]") || std::strstr(line, "[stack]") ||
			    std::strstr(line, "[vvar]") || std::strstr(line, "[vdso]"))
				continue;
			const size_t sz = end - start;
			if (sz < 4096)
				continue;
			const uintptr_t s_addr = (sz <= 131072) ? start : (end - 65536);
			const size_t s_len = end - s_addr;
			if (buf.size() < s_len)
				buf.resize(s_len);
			if (!raw_vm_read(pid, s_addr, buf.data(), s_len))
				continue;
			const size_t lim = s_len > static_cast<size_t>(tid_off + 4) ?
						   (s_len - tid_off - 4) : 0;
			for (size_t off = 0; off <= lim; off += 16) {
				const uintptr_t cand = s_addr + off;
				if (load_unaligned<uint64_t>(buf.data() + off) == cand &&
				    load_unaligned<uint64_t>(buf.data() + off + 16) == cand) {
					record(cand, load_unaligned<int>(buf.data() + off + tid_off));
				}
			}
		}
		std::fclose(f);

		if (tid_off >= 16) {
			const size_t list_off = static_cast<size_t>(tid_off - 16);
			for (size_t hops = 0; !queue.empty() && hops < 4096;) {
				const uintptr_t cur = queue.back();
				queue.pop_back();
				uint64_t links[2] = {};
				if (!raw_vm_read(pid, cur + list_off, links, sizeof(links)))
					continue;
				for (uint64_t lp : links) {
					if (lp <= list_off || (lp & 7u))
						continue;
					const uintptr_t next = static_cast<uintptr_t>(lp - list_off);
					if (visited.count(next))
						continue;
					++hops;
					uint64_t hdr[3] = {};
					int tid = 0;
					if (raw_vm_read(pid, next, hdr, sizeof(hdr)) &&
					    hdr[0] == next && hdr[2] == next &&
					    raw_vm_read(pid, next + tid_off, &tid, 4)) {
						record(next, tid);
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
		if (auto it = next_tls_scan_.find(pid); it != next_tls_scan_.end() && now < it->second)
			return 0;
		const size_t found = scan_process_tcb_tls(pid);
		next_tls_scan_[pid] = now + std::chrono::seconds(found > 0 ? 1 : 30);
		auto it = tls_cache_.find(key);
		return it != tls_cache_.end() ? it->second : 0;
	}

	void close_entry(perf_tid_entry &e) noexcept
	{
		if (e.mmap_base != MAP_FAILED && e.mmap_base != nullptr)
			(void)raw_syscall(SYS_munmap, reinterpret_cast<int64_t>(e.mmap_base),
				      static_cast<int64_t>(e.mmap_len));
		if (e.fd >= 0)
			(void)raw_syscall(SYS_close, e.fd);
	}

	void close_all() noexcept
	{
		for (auto &e : entries_)
			close_entry(e);
		entries_.clear();
		tid_activity_.clear();
		missing_tls_logged_pids_.clear();
		tls_cache_.clear();
		next_tls_scan_.clear();
		drain_cursor_ = 0;
		wall_target_count_ = 0;
		wall_cursor_ = 0;
		has_reconciled_ = false;
		perf_open_err_logged_ = false;
		perf_mmap_err_logged_ = false;
	}

	template <typename SpecVec> void reconcile_threads(const SpecVec &specs)
	{
		const int self_pid = getpid();
		const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
		const size_t max_fds = compute_max_fds();

		struct candidate {
			size_t spec_idx;
			int pid, tid;
			uint64_t delta_ticks;
			// Carries the target's preserved wall-clock due time
			// across a reconcile; unused by the on-CPU path.
			uint64_t wall_due_ns = 0;
		};
		std::unordered_set<uint64_t> live_keys;
		std::unordered_set<int> live_tids, live_pids;
		std::vector<candidate> candidates;
		std::vector<std::pair<int, int>> pid_tids;

		for (size_t si = 0; si < specs.size(); ++si) {
			const auto &spec = specs[si];
			pid_tids.clear();
			if (spec.target_pid > 0) {
				live_pids.insert(spec.target_pid);
				collect_proc_tids(spec.target_pid, pid_tids);
			} else {
				std::unordered_set<int> pids;
				shm_holder.global_shared_memory.iterate_all_pids_in_alive_agent_set(
					[&](int pid) { if (pid > 0 && pid != self_pid) pids.insert(pid); });
				collect_same_uid_pids(self_pid, pids);
				for (int pid : pids) {
					live_pids.insert(pid);
					collect_proc_tids(pid, pid_tids);
				}
			}
			for (const auto &[pid, tid] : pid_tids) {
				live_keys.insert(make_entry_key(spec.prog_id, spec.config, tid));
				live_tids.insert(tid);
				candidates.push_back({ si, pid, tid, 0 });
			}
		}

		const bool filter_idle = candidates.size() > 64;
		const uint64_t gen = ++reconcile_gen_;
		for (auto &c : candidates) {
			auto &act = tid_activity_[c.tid];
			if (act.gen != gen) {
				const bool first = (act.gen == 0);
				act.gen = gen;
				act.delta = 0;
				char path[64], buf[512];
				std::snprintf(path, sizeof(path), "/proc/%d/task/%d/stat", c.pid, c.tid);
				uint64_t ticks = 0;
				if (read_proc_file(path, buf, sizeof(buf)) &&
				    parse_proc_stat_cpu_ticks(buf, ticks)) {
					act.delta = first ? (ticks > 0 ? 1 : 0) :
							    (ticks >= act.ticks ? ticks - act.ticks : 0);
					act.ticks = ticks;
				}
				act.idle = act.delta > 0 ? 0 : (act.idle + 1);
			}
			c.delta_ticks = act.delta;
		}

		std::erase_if(tid_activity_, [&](const auto &kv) { return !live_tids.count(kv.first); });
		std::erase_if(tls_cache_, [&](const auto &kv) {
			const int pid = static_cast<int>(kv.first >> 32);
			const int tid = static_cast<int>(static_cast<uint32_t>(kv.first));
			return !live_pids.count(pid) || !live_tids.count(tid);
		});
		std::erase_if(next_tls_scan_, [&](const auto &kv) {
			if (live_pids.count(kv.first))
				return false;
			missing_tls_logged_pids_.erase(kv.first);
			return true;
		});

		for (auto it = entries_.begin(); it != entries_.end();) {
			auto ait = tid_activity_.find(it->tid);
			const bool evict =
				!live_keys.count(make_entry_key(it->prog_id, it->config, it->tid)) ||
				(filter_idle && ait != tid_activity_.end() && ait->second.idle >= 6);
			if (evict) {
				close_entry(*it);
				it = entries_.erase(it);
			} else {
				++it;
			}
		}

		std::sort(candidates.begin(), candidates.end(),
			  [](const candidate &a, const candidate &b) { return a.delta_ticks > b.delta_ticks; });

		// Reuse live_keys as the set of keys that already have an open entry.
		live_keys.clear();
		for (const auto &e : entries_)
			live_keys.insert(make_entry_key(e.prog_id, e.config, e.tid));
		const uint32_t stack_sample_bytes = configured_stack_sample_bytes();
		const size_t data_pages = configured_ring_data_pages(stack_sample_bytes, page_size);
		for (const auto &c : candidates) {
			if ((filter_idle && c.delta_ticks == 0) || entries_.size() >= max_fds)
				break;
			const auto &spec = specs[c.spec_idx];
			const uint64_t key = make_entry_key(spec.prog_id, spec.config, c.tid);
			if (live_keys.count(key))
				continue;

			struct perf_event_attr pe {};
			pe.type = PERF_TYPE_SOFTWARE;
			pe.size = sizeof(pe);
			pe.config = static_cast<uint64_t>(spec.config);
			pe.freq = spec.is_freq ? 1 : 0;
			pe.sample_period = spec.rate > 0 ? spec.rate : (spec.is_freq ? 20ULL : 50000000ULL);
			pe.sample_type = PERF_SAMPLE_IP | PERF_SAMPLE_TID | PERF_SAMPLE_TIME |
					 PERF_SAMPLE_REGS_USER | PERF_SAMPLE_STACK_USER;
			pe.exclude_kernel = 1;
			pe.exclude_hv = 1;
			pe.sample_regs_user = arch_user_regs_mask();
			pe.sample_stack_user = stack_sample_bytes;
			pe.use_clockid = 1;
			pe.clockid = CLOCK_MONOTONIC;

			int64_t fd = raw_syscall(SYS_perf_event_open, reinterpret_cast<int64_t>(&pe),
					     c.tid, -1, -1, PERF_FLAG_FD_CLOEXEC);
			if (fd == -EINVAL) {
				pe.use_clockid = 0;
				pe.clockid = 0;
				fd = raw_syscall(SYS_perf_event_open, reinterpret_cast<int64_t>(&pe),
					     c.tid, -1, -1, PERF_FLAG_FD_CLOEXEC);
			}
			if (fd < 0) {
				if (!perf_open_err_logged_) {
					perf_open_err_logged_ = true;
					SPDLOG_WARN("software_perf_event_sampler: perf_event_open failed for tid={} (errno={})",
						    c.tid, static_cast<int>(-fd));
				}
				continue;
			}
			size_t min_pages = MIN_DATA_PAGES;
			const size_t min_one_sample =
				(static_cast<size_t>(stack_sample_bytes) + 4096 + page_size - 1) /
				page_size;
			while (min_pages < min_one_sample && min_pages < data_pages)
				min_pages <<= 1;
			size_t cur_pages = data_pages;
			size_t data_size = cur_pages * page_size;
			size_t mmap_len = page_size + data_size;
			int64_t map_ret = raw_syscall(SYS_mmap, 0, static_cast<int64_t>(mmap_len),
						  PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
			while (map_ret == -EPERM && cur_pages > min_pages) {
				cur_pages >>= 1;
				data_size = cur_pages * page_size;
				mmap_len = page_size + data_size;
				map_ret = raw_syscall(SYS_mmap, 0, static_cast<int64_t>(mmap_len),
						  PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
			}
			if (map_ret < 0 && map_ret > -4096) {
				if (!perf_mmap_err_logged_) {
					perf_mmap_err_logged_ = true;
					SPDLOG_WARN("software_perf_event_sampler: perf ring mmap failed for tid={} len={} (errno={}, page_size={})",
						    c.tid, mmap_len, static_cast<int>(-map_ret), page_size);
				}
				(void)raw_syscall(SYS_close, fd);
				if (map_ret == -EPERM)
					break;
				continue;
			}
			perf_tid_entry e{ static_cast<int>(fd), c.pid, c.tid, spec.prog_id, spec.config,
					  spec.is_freq ? 0 : pe.sample_period, 0,
					  reinterpret_cast<void *>(map_ret), mmap_len, data_size,
					  pe.use_clockid != 0, {} };
			char cpath[64];
			std::snprintf(cpath, sizeof(cpath), "/proc/%d/task/%d/comm", c.pid, c.tid);
			if (size_t n = read_proc_file(cpath, e.comm, sizeof(e.comm)); n > 0 && e.comm[n - 1] == '\n')
				e.comm[n - 1] = '\0';
			entries_.push_back(e);
			live_keys.insert(key);
		}
		{
			// Populate fixed preallocated wall-clock target table
			// for blocked-thread sampling alongside kernel on-CPU
			// perf_event_open; running threads are skipped during
			// wall-clock ticks so active threads are never double-sampled.
			std::array<int, MAX_WALL_TARGETS> agent_pids{};
			size_t agent_pid_count = 0;
			auto record_agent = [&](int pid) {
				if (pid <= 0 || pid == self_pid ||
				    agent_pid_count >= MAX_WALL_TARGETS)
					return;
				auto *end = agent_pids.begin() + agent_pid_count;
				if (std::find(agent_pids.begin(), end, pid) ==
				    end)
					agent_pids[agent_pid_count++] = pid;
			};
			shm_holder.global_shared_memory
				.iterate_all_pids_in_alive_agent_set(
					record_agent);
			// Preserve each surviving target's schedule from the
			// previous table before it is overwritten, so
			// mixed-rate due times survive a reconcile. The table
			// is untouched in this pass, which avoids in-place
			// aliasing.
			for (auto &c : candidates) {
				const auto &spec = specs[c.spec_idx];
				for (size_t i = 0; i < wall_target_count_;
				     ++i) {
					const auto &old = wall_targets_[i];
					if (old.prog_id == spec.prog_id &&
					    old.config == spec.config &&
					    old.tid == c.tid) {
						c.wall_due_ns = old.next_due_ns;
						break;
					}
				}
			}
			size_t next = 0;
			auto *const agent_end =
				agent_pids.begin() + agent_pid_count;
			for (int pass = 0; pass < 2 && next < MAX_WALL_TARGETS;
			     ++pass) {
				for (const auto &c : candidates) {
					if (next >= MAX_WALL_TARGETS)
						break;
					const bool is_main = (c.tid == c.pid);
					if ((pass == 0) != is_main)
						continue;
					const auto &spec = specs[c.spec_idx];
					// Without an explicit target PID, only
					// sample agent processes; never walk
					// every host thread when none exist.
					const bool is_agent =
						std::find(agent_pids.begin(),
							  agent_end,
							  c.pid) != agent_end;
					if (spec.target_pid <= 0 &&
					    (agent_pid_count == 0 || !is_agent))
						continue;
					wall_targets_[next++] = {
						spec.prog_id, spec.config,
						spec_period_ns(spec),
						spec.is_freq ? 0 : spec.rate,
						c.wall_due_ns, c.pid, c.tid
					};
				}
			}
			wall_target_count_ = next;
		}
	}

	static void copy_from_ring(const uint8_t *ring, size_t ring_size, uint64_t offset,
				   uint8_t *dst, size_t len) noexcept
	{
		const size_t pos = static_cast<size_t>(offset) & (ring_size - 1);
		const size_t first = std::min(len, ring_size - pos);
		std::memcpy(dst, ring + pos, first);
		if (first < len)
			std::memcpy(dst + first, ring, len - first);
	}

	void handle_sample(const perf_tid_entry &e, const uint8_t *rec, size_t len)
	{
		size_t off = sizeof(struct perf_event_header);
		if (off + 32 > len)
			return;
		const uint64_t ip = load_unaligned<uint64_t>(rec + off);
		const uint32_t sample_pid = load_unaligned<uint32_t>(rec + off + 8);
		const uint32_t sample_tid = load_unaligned<uint32_t>(rec + off + 12);
		const uint64_t sample_time = load_unaligned<uint64_t>(rec + off + 16);
		const uint64_t abi = load_unaligned<uint64_t>(rec + off + 24);
		off += 32;

		struct bpf_perf_event_data ctx {};
		ctx.sample_period = e.sample_period;
		uint64_t user_sp = 0;
		if (abi != PERF_SAMPLE_REGS_ABI_NONE) {
			const size_t nregs = static_cast<size_t>(__builtin_popcountll(arch_user_regs_mask()));
			if (off + nregs * 8 > len)
				return;
			uint64_t rv[36]{};
			std::memcpy(rv, rec + off, nregs * 8);
			off += nregs * 8;
#if defined(__x86_64__)
			ctx.regs.rax = rv[0];  ctx.regs.rbx = rv[1];  ctx.regs.rcx = rv[2];
			ctx.regs.rdx = rv[3];  ctx.regs.rsi = rv[4];  ctx.regs.rdi = rv[5];
			ctx.regs.rbp = rv[6];  ctx.regs.rsp = rv[7];  ctx.regs.rip = rv[8] ? rv[8] : ip;
			ctx.regs.eflags = rv[9];
			ctx.regs.cs = rv[10] ? rv[10] : 0x33;
			ctx.regs.ss = rv[11] ? rv[11] : 0x2b;
			ctx.regs.r8 = rv[12];  ctx.regs.r9 = rv[13];  ctx.regs.r10 = rv[14];
			ctx.regs.r11 = rv[15]; ctx.regs.r12 = rv[16]; ctx.regs.r13 = rv[17];
			ctx.regs.r14 = rv[18]; ctx.regs.r15 = rv[19];
			user_sp = ctx.regs.rsp;
#elif defined(__aarch64__)
			for (int i = 0; i < 31; ++i)
				ctx.regs.regs[i] = rv[i];
			ctx.regs.sp = rv[31];
			ctx.regs.pc = rv[32] ? rv[32] : ip;
			user_sp = ctx.regs.sp;
#endif
		} else {
#if defined(__x86_64__)
			ctx.regs.rip = ip; ctx.regs.cs = 0x33; ctx.regs.ss = 0x2b;
#elif defined(__aarch64__)
			ctx.regs.pc = ip;
#endif
		}

		const uint8_t *stack_ptr = nullptr;
		size_t dyn_size = 0;
		if (off + 8 <= len) {
			const uint64_t stack_size = load_unaligned<uint64_t>(rec + off);
			off += 8;
			if (stack_size > 0 && stack_size <= len - off &&
			    len - off - stack_size >= 8) {
				stack_ptr = rec + off;
				dyn_size = static_cast<size_t>(std::min<uint64_t>(
					load_unaligned<uint64_t>(rec + off + stack_size), stack_size));
			}
		}

		bpftime_prog *prog = ctx_.find_instantiated_prog(e.prog_id);
		if (!prog) {
			(void)ctx_.instantiate_progs_from_handlers(bpftime_get_runtime_config());
			if (!(prog = ctx_.find_instantiated_prog(e.prog_id)))
				return;
		}

		const int pid = sample_pid ? static_cast<int>(sample_pid) : e.pid;
		const int tid = sample_tid ? static_cast<int>(sample_tid) : e.tid;
		const uint64_t fsbase = resolve_thread_tls(pid, tid);
		if (!fsbase && missing_tls_logged_pids_.insert(pid).second) {
			SPDLOG_WARN("software_perf_event_sampler: missing thread TLS fsbase for pid={} tid={}",
				    pid, tid);
		}
		perf_sample_override ov{ pid, tid, fsbase, user_sp, stack_ptr, dyn_size,
					 e.comm[0] ? e.comm : nullptr,
					 e.has_monotonic_time ? sample_time : 0 };
		const auto *prev_ov = current_perf_sample_override;
		current_perf_sample_override = &ov;
		uint64_t ret = 0;
		(void)prog->bpftime_prog_exec(&ctx, sizeof(ctx), &ret);
		current_perf_sample_override = prev_ov;
	}

	// Emit one wall-clock sample. The caller guarantees the target is due;
	// the next slot is scheduled first so every early return keeps the
	// target's own rate instead of re-checking on every poll tick.
	void sample_wall_target(wall_target &t, uint64_t now_ns,
				uint64_t period_ns, uint8_t *stack_buf,
				size_t max_snap) noexcept
	{
		t.next_due_ns = now_ns + period_ns;

		char path[64], sbuf[256];
		std::snprintf(path, sizeof(path), "/proc/%d/task/%d/syscall",
			      t.pid, t.tid);
		uint64_t user_sp = 0, user_pc = 0;
		// A "running" or unreadable/unparseable syscall line has no
		// reliable user context: skip instead of emitting a zero-PC,
		// zero-register sample that profiles as an [unknown] stack.
		if (read_proc_file(path, sbuf, sizeof(sbuf)) == 0 ||
		    !parse_proc_syscall_sp_pc(sbuf, user_sp, user_pc))
			return;

		const uint8_t *stack_ptr = nullptr;
		size_t stack_len = 0;
		if (user_sp != 0 && max_snap > 0) {
			const size_t to_page =
				4096u - (static_cast<size_t>(user_sp) & 4095u);
			const size_t fallback = std::min(max_snap, to_page);
			if (raw_vm_read(t.pid, static_cast<uintptr_t>(user_sp),
					stack_buf, max_snap)) {
				stack_ptr = stack_buf;
				stack_len = max_snap;
			} else if (fallback >= 16 &&
				   raw_vm_read(t.pid,
					       static_cast<uintptr_t>(user_sp),
					       stack_buf, fallback)) {
				stack_ptr = stack_buf;
				stack_len = fallback;
			}
		}

		bpftime_prog *prog = ctx_.find_instantiated_prog(t.prog_id);
		if (!prog) {
			(void)ctx_.instantiate_progs_from_handlers(
				bpftime_get_runtime_config());
			if (!(prog = ctx_.find_instantiated_prog(t.prog_id)))
				return;
		}

		struct bpf_perf_event_data ctx {};
		ctx.sample_period = t.sample_period;
#if defined(__x86_64__)
		ctx.regs.rsp = user_sp;
		ctx.regs.rip = user_pc;
		ctx.regs.cs = 0x33;
		ctx.regs.ss = 0x2b;
#elif defined(__aarch64__)
		ctx.regs.sp = user_sp;
		ctx.regs.pc = user_pc;
#endif
		char comm_buf[16]{};
		std::snprintf(path, sizeof(path), "/proc/%d/task/%d/comm",
			      t.pid, t.tid);
		const char *comm_ptr = nullptr;
		if (size_t cn = read_proc_file(path, comm_buf,
					       sizeof(comm_buf));
		    cn > 0) {
			if (comm_buf[cn - 1] == '\n')
				comm_buf[cn - 1] = '\0';
			comm_ptr = comm_buf[0] ? comm_buf : nullptr;
		}
		perf_sample_override ov{
			t.pid, t.tid, resolve_thread_tls(t.pid, t.tid),
			user_sp, stack_ptr, stack_len, comm_ptr, now_ns
		};
		const auto *prev_ov = current_perf_sample_override;
		current_perf_sample_override = &ov;
		uint64_t ret = 0;
		(void)prog->bpftime_prog_exec(&ctx, sizeof(ctx), &ret);
		current_perf_sample_override = prev_ov;
	}

	void sample_wall_clock_threads()
	{
		const uint64_t now_ns = monotonic_now_ns();
		if (now_ns == 0 || wall_target_count_ == 0)
			return;
		const size_t max_snap = std::min<size_t>(
			configured_stack_sample_bytes(), WALL_STACK_BUF_BYTES);
		std::array<uint8_t, WALL_STACK_BUF_BYTES> stack_buf{};
		size_t sampled = 0, main_targets = 0;
		// Main threads (tid == pid) are the primary profiling targets:
		// visit them first on every tick at their full configured rate
		// so hundreds of background threads cannot starve them.
		for (size_t i = 0; i < wall_target_count_; ++i) {
			wall_target &t = wall_targets_[i];
			if (t.tid != t.pid)
				continue;
			++main_targets;
			if (sampled >= MAX_WALL_SAMPLES_PER_TICK ||
			    (t.next_due_ns != 0 && now_ns < t.next_due_ns))
				continue;
			sample_wall_target(t, now_ns, t.period_ns,
					   stack_buf.data(), max_snap);
			++sampled;
		}
		// Bound total background wall-clock rate and per-tick work so
		// thousands of sleeping worker threads stay within collector
		// CPU and buffer budgets while active threads still get full
		// kernel on-CPU perf sampling.
		const size_t bg_targets = wall_target_count_ - main_targets;
		const uint64_t bg_floor_ns =
			bg_targets *
			(1000000000ULL / MAX_WALL_BG_SAMPLES_PER_SEC);
		size_t bg_sampled = 0;
		for (size_t seen = 0;
		     seen < wall_target_count_ &&
		     sampled < MAX_WALL_SAMPLES_PER_TICK &&
		     bg_sampled < MAX_WALL_BG_SAMPLES_PER_TICK;
		     ++seen) {
			const size_t idx = wall_cursor_ % wall_target_count_;
			wall_cursor_ = (idx + 1) % wall_target_count_;
			wall_target &t = wall_targets_[idx];
			if (t.tid == t.pid ||
			    (t.next_due_ns != 0 && now_ns < t.next_due_ns))
				continue;
			sample_wall_target(t, now_ns,
					   std::max(t.period_ns, bg_floor_ns),
					   stack_buf.data(), max_snap);
			++sampled;
			++bg_sampled;
		}
	}

	size_t drain_async_tail_calls_locked() noexcept
	{
		auto *ring = shm_holder.global_shared_memory.get_async_tail_call_ring();
		if (!ring)
			return 0;
		size_t drained = 0;
		for (uint32_t i = 0; i < ring->capacity; ++i) {
			const uint32_t idx = (atc_cursor_++) & ring->mask;
			auto &slot = ring->slots[idx];
			if (slot.ready.load(std::memory_order_acquire) == 0 ||
			    !slot.lock.try_lock())
				continue;
			if (slot.ready.load(std::memory_order_acquire) == 0) {
				slot.lock.unlock();
				continue;
			}
			if (slot.executing != 0) {
				slot.executing = 0;
				slot.ready.store(0, std::memory_order_release);
				slot.lock.unlock();
				ring->dead_skipped.fetch_add(1, std::memory_order_relaxed);
				continue;
			}
			slot.executing = 1;
			bpftime_prog *prog = ctx_.find_instantiated_prog(slot.target_prog_fd);
			if (!prog) {
				(void)ctx_.instantiate_progs_from_handlers(bpftime_get_runtime_config());
				prog = ctx_.find_instantiated_prog(slot.target_prog_fd);
			}
			if (prog && slot.ctx_len > 0) {
				uint8_t ctx_copy[bpftime_async_tail_call_ring::MAX_CTX_BYTES];
				std::memcpy(ctx_copy, slot.ctx_buf, slot.ctx_len);
				perf_sample_override ov{
					slot.pid, slot.tid, slot.fsbase, slot.stack_rsp,
					slot.stack_len ? ring->stack_buf(idx) : nullptr,
					slot.stack_len, slot.comm[0] ? slot.comm : nullptr,
					slot.ktime_ns, slot.has_cookie != 0,
					slot.attach_cookie, slot.func_ip
				};
				struct ov_guard_t {
					const perf_sample_override *prev;
					explicit ov_guard_t(const perf_sample_override *c) noexcept
						: prev(current_perf_sample_override)
					{ current_perf_sample_override = c; }
					~ov_guard_t() noexcept { current_perf_sample_override = prev; }
				} ov_guard(&ov);
				scoped_async_vcpu_override vcpu_guard(
					slot.tail_call_depth > 0 ?
						static_cast<int>(ring->real_ncpu + idx) : -1);
				scoped_async_tail_call_depth depth_guard(slot.tail_call_depth);
				uint64_t ret = 0;
				(void)prog->bpftime_prog_exec(ctx_copy, slot.ctx_len, &ret);
			}
			slot.executing = 0;
			slot.ready.store(0, std::memory_order_release);
			slot.lock.unlock();
			ring->consumed.fetch_add(1, std::memory_order_relaxed);
			++drained;
		}
		return drained;
	}

	void drain_samples()
	{
		const size_t n_entries = entries_.size();
		if (n_entries == 0)
			return;
		static const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
		const size_t per_entry = std::max<size_t>(4, MAX_SAMPLES_PER_POLL / n_entries);
		const size_t start = drain_cursor_ % n_entries;
		drain_cursor_ = (start + 1) % n_entries;
		size_t processed = 0;
		for (size_t seen = 0; seen < n_entries && processed < MAX_SAMPLES_PER_POLL; ++seen) {
			auto &e = entries_[(start + seen) % n_entries];
			auto *hdr = reinterpret_cast<perf_event_mmap_page *>(e.mmap_base);
			const uint8_t *ring = reinterpret_cast<const uint8_t *>(e.mmap_base) + page_size;
			const uint64_t head = __atomic_load_n(&hdr->data_head, __ATOMIC_ACQUIRE);
			uint64_t tail = e.tail;
			size_t entry_done = 0;
			while (tail < head && processed < MAX_SAMPLES_PER_POLL &&
			       entry_done < per_entry) {
				struct perf_event_header rh {};
				copy_from_ring(ring, e.data_size, tail, reinterpret_cast<uint8_t *>(&rh), sizeof(rh));
				if (rh.size < sizeof(rh) || rh.size > e.data_size || tail + rh.size > head) {
					tail = head;
					break;
				}
				if (rh.type == PERF_RECORD_SAMPLE) {
					if (scratch_.size() < rh.size)
						scratch_.resize(rh.size);
					copy_from_ring(ring, e.data_size, tail, scratch_.data(), rh.size);
					handle_sample(e, scratch_.data(), rh.size);
					++processed;
					++entry_done;
				}
				tail += rh.size;
			}
			if (tail != e.tail) {
				e.tail = tail;
				__atomic_store_n(&hdr->data_tail, tail, __ATOMIC_RELEASE);
			}
		}
	}

	std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
	bpf_attach_ctx ctx_;
	std::vector<perf_tid_entry> entries_;
	std::vector<uint8_t> scratch_;
	std::unordered_map<int, tid_activity> tid_activity_;
	std::unordered_set<int> missing_tls_logged_pids_;
	std::unordered_map<uint64_t, uint64_t> tls_cache_;
	std::unordered_map<int, std::chrono::steady_clock::time_point> next_tls_scan_;
	size_t drain_cursor_ = 0;
	uint64_t reconcile_gen_ = 0;
	bool has_polled_ = false, has_reconciled_ = false;
	bool perf_open_err_logged_ = false, perf_mmap_err_logged_ = false;
	uint32_t atc_cursor_ = 0;
	std::chrono::steady_clock::time_point last_poll_{}, last_reconcile_{};
	// Fixed, preallocated target table for blocked-thread wall-clock
	// sampling paired with kernel on-CPU perf events (zero heap growth).
	std::array<wall_target, MAX_WALL_TARGETS> wall_targets_{};
	size_t wall_target_count_ = 0;
	size_t wall_cursor_ = 0;
#else
	void poll() {}
	size_t drain_async_tail_calls() { return 0; }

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

#endif // BPFTIME_PERF_EVENT_SAMPLER_HPP
