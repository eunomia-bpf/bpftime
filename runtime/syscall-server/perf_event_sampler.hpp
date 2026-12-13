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
#include <mutex>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <thread>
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
	software_perf_event_sampler()
	{
		register_pre_shm_destroy_hook(this, &pre_shm_destroy_cb);
	}

	~software_perf_event_sampler()
	{
		unregister_pre_shm_destroy_hook(this);
		stop_oop_workers();
		if (bpftime_global_shm_is_initialized()) {
			if (auto *ring = shm_holder.global_shared_memory
						 .get_uprobe_oop_ring();
			    ring != nullptr) {
				const uint64_t handled = oop_handled_.load(
					std::memory_order_relaxed);
				if (handled > 0 || ring->dropped() > 0) {
					const uint64_t pushed = ring->pushed();
					const uint64_t avg_sb =
						pushed ?
							(ring->stack_bytes_copied() /
							 pushed) :
							0;
					const uint64_t avg_eb =
						pushed ?
							(ring->extra_bytes_copied() /
							 pushed) :
							0;
					SPDLOG_INFO(
						"Out-of-process uprobe summary: handled={}, dropped={}, pushed={}, zero_stack={}, avg_stack_bytes={}, avg_extra_bytes={}",
						handled, ring->dropped(), pushed,
						ring->zero_stack_pushed(),
						avg_sb, avg_eb);
				}
			}
		}
		close_all();
	}

	// Lock-free, signal-free, zero-extra-thread poll invoked inline from
	// the collector's existing epoll_wait loop.
	void poll()
	{
		if (busy_.test_and_set(std::memory_order_acquire))
			return;
		struct clear_guard {
			std::atomic_flag &f;
			~clear_guard() { f.clear(std::memory_order_release); }
		} guard{ busy_ };

		const auto now = std::chrono::steady_clock::now();
		drain_uprobe_oop_ring();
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
			const auto *sw_ptr = std::get_if<software_perf_event_shared_ptr>(&pe->data);
			if (!sw_ptr || !*sw_ptr)
				continue;
			const auto &sw = **sw_ptr;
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
			if (!entries_.empty())
				close_all();
			return;
		}
		if (!has_reconciled_ || now - last_reconcile_ >= std::chrono::milliseconds(500)) {
			has_reconciled_ = true;
			last_reconcile_ = now;
			{
				std::lock_guard<std::mutex> lk(oop_prog_mu_);
				(void)ctx_.instantiate_progs_from_handlers(bpftime_get_runtime_config());
			}
			reconcile_threads(specs);
		}
		drain_samples();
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

	static constexpr size_t DEFAULT_DATA_PAGES = 16; // 64 KiB SPSC ring per tid
	static constexpr size_t MIN_DATA_PAGES = 4;
	static constexpr size_t MAX_DATA_PAGES = 1024;
	static constexpr uint32_t DEFAULT_STACK_SAMPLE_BYTES = 8192;
	static constexpr uint32_t MIN_STACK_SAMPLE_BYTES = 1024;
	static constexpr uint32_t MAX_STACK_SAMPLE_BYTES = 65528; // perf_event limit

	static bool parse_env_u64(const char *name, uint64_t &out) noexcept
	{
		const char *raw = std::getenv(name);
		if (!raw || raw[0] < '0' || raw[0] > '9')
			return false;
		char *end = nullptr;
		errno = 0;
		unsigned long long val = std::strtoull(raw, &end, 10);
		if (errno != 0 || end == raw || *end != '\0')
			return false;
		out = static_cast<uint64_t>(val);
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
		uint64_t v = DEFAULT_DATA_PAGES;
		uint64_t parsed = 0;
		if (parse_env_u64("BPFTIME_PERF_RING_PAGES", parsed) && parsed > 0)
			v = parsed;
		const size_t ps = page_size ? page_size : 4096;
		// Leave room for at least two full-size samples (header + regs + stack).
		const size_t min_for_stack =
			((static_cast<size_t>(stack_bytes) + 4096 + ps - 1) / ps) * 2;
		size_t want = static_cast<size_t>(std::min<uint64_t>(v, MAX_DATA_PAGES));
		want = std::max(want, std::max(MIN_DATA_PAGES, min_for_stack));
		size_t pow2 = MIN_DATA_PAGES;
		while (pow2 < want && pow2 < MAX_DATA_PAGES)
			pow2 <<= 1;
		return std::min(pow2, MAX_DATA_PAGES);
	}

    private:
	static constexpr size_t MAX_SAMPLES_PER_POLL = 256;

	struct tid_key {
		int prog_id;
		int64_t config;
		int tid;
		bool operator==(const tid_key &) const noexcept = default;
	};
	struct tid_key_hash {
		size_t operator()(const tid_key &k) const noexcept
		{
			return (static_cast<size_t>(k.prog_id) << 32) ^
			       (static_cast<size_t>(k.config) << 16) ^ static_cast<size_t>(k.tid);
		}
	};
	struct perf_tid_entry {
		int fd = -1, pid = 0, tid = 0, prog_id = -1;
		uint64_t sample_period = 0, tail = 0;
		void *mmap_base = MAP_FAILED;
		size_t mmap_len = 0, data_size = 0;
		char comm[16]{};
	};
	struct tid_activity {
		uint64_t ticks = 0;
		uint32_t idle = 0;
	};

	template <typename T> static T load_unaligned(const void *p) noexcept
	{
		T v{};
		std::memcpy(&v, p, sizeof(v));
		return v;
	}

	static int64_t raw_sys(long nr, int64_t a0 = 0, int64_t a1 = 0, int64_t a2 = 0,
			       int64_t a3 = 0, int64_t a4 = 0, int64_t a5 = 0) noexcept
	{
		return seccomp::raw_syscall(nr, a0, a1, a2, a3, a4, a5);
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
		return raw_sys(SYS_process_vm_readv, pid, reinterpret_cast<int64_t>(&loc), 1,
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
			const int self_tid = static_cast<int>(raw_sys(SYS_gettid));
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
			(void)raw_sys(SYS_munmap, reinterpret_cast<int64_t>(e.mmap_base),
				      static_cast<int64_t>(e.mmap_len));
		if (e.fd >= 0)
			(void)raw_sys(SYS_close, e.fd);
	}

	void close_all() noexcept
	{
		for (auto &[_, e] : entries_)
			close_entry(e);
		entries_.clear();
		tid_activity_.clear();
		missing_tls_logged_pids_.clear();
		tls_cache_.clear();
		next_tls_scan_.clear();
		oop_comm_progs_.clear();
		drain_cursor_ = 0;
		has_reconciled_ = false;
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
		};
		std::unordered_set<tid_key, tid_key_hash> live_keys;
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
				live_keys.insert({ spec.prog_id, spec.config, tid });
				live_tids.insert(tid);
				candidates.push_back({ si, pid, tid, 0 });
			}
		}

		const bool filter_idle = candidates.size() > 64;
		std::unordered_map<int, uint64_t> tid_delta;
		for (const auto &c : candidates) {
			if (tid_delta.count(c.tid))
				continue;
			char path[64], buf[512];
			std::snprintf(path, sizeof(path), "/proc/%d/task/%d/stat", c.pid, c.tid);
			uint64_t ticks = 0, delta = 0;
			auto [it, inserted] = tid_activity_.emplace(c.tid, tid_activity{});
			if (read_proc_file(path, buf, sizeof(buf)) &&
			    parse_proc_stat_cpu_ticks(buf, ticks)) {
				delta = inserted ? (ticks > 0 ? 1 : 0) :
						   (ticks >= it->second.ticks ? ticks - it->second.ticks : 0);
				it->second.ticks = ticks;
			}
			tid_delta.emplace(c.tid, delta);
			it->second.idle = delta > 0 ? 0 : (it->second.idle + 1);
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
			auto ait = tid_activity_.find(it->first.tid);
			const bool evict = !live_keys.count(it->first) ||
					   (filter_idle && ait != tid_activity_.end() && ait->second.idle >= 6);
			if (evict) {
				close_entry(it->second);
				it = entries_.erase(it);
			} else {
				++it;
			}
		}

		for (auto &c : candidates)
			c.delta_ticks = tid_delta[c.tid];
		std::sort(candidates.begin(), candidates.end(),
			  [](const candidate &a, const candidate &b) { return a.delta_ticks > b.delta_ticks; });

		const uint32_t stack_sample_bytes = configured_stack_sample_bytes();
		const size_t data_pages = configured_ring_data_pages(stack_sample_bytes, page_size);
		for (const auto &c : candidates) {
			if ((filter_idle && c.delta_ticks == 0) || entries_.size() >= max_fds)
				break;
			const auto &spec = specs[c.spec_idx];
			tid_key key{ spec.prog_id, spec.config, c.tid };
			if (entries_.count(key))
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

			int64_t fd = raw_sys(SYS_perf_event_open, reinterpret_cast<int64_t>(&pe),
					     c.tid, -1, -1, PERF_FLAG_FD_CLOEXEC);
			if (fd < 0)
				continue;
			const size_t data_size = data_pages * page_size;
			const size_t mmap_len = page_size + data_size;
			int64_t map_ret = raw_sys(SYS_mmap, 0, static_cast<int64_t>(mmap_len),
						  PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
			if (map_ret < 0 && map_ret > -4096) {
				(void)raw_sys(SYS_close, fd);
				break;
			}
			perf_tid_entry e{ static_cast<int>(fd), c.pid, c.tid, spec.prog_id,
					  spec.is_freq ? 0 : pe.sample_period, 0,
					  reinterpret_cast<void *>(map_ret), mmap_len, data_size, {} };
			char cpath[64];
			std::snprintf(cpath, sizeof(cpath), "/proc/%d/task/%d/comm", c.pid, c.tid);
			if (size_t n = read_proc_file(cpath, e.comm, sizeof(e.comm)); n > 0 && e.comm[n - 1] == '\n')
				e.comm[n - 1] = '\0';
			entries_.emplace(key, e);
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

		bpftime_prog *prog = nullptr;
		{
			std::lock_guard<std::mutex> lk(oop_prog_mu_);
			prog = ctx_.find_instantiated_prog(e.prog_id);
			if (!prog) {
				(void)ctx_.instantiate_progs_from_handlers(bpftime_get_runtime_config());
				prog = ctx_.find_instantiated_prog(e.prog_id);
			}
		}
		if (!prog)
			return;

		const int pid = sample_pid ? static_cast<int>(sample_pid) : e.pid;
		const int tid = sample_tid ? static_cast<int>(sample_tid) : e.tid;
		const uint64_t fsbase = resolve_thread_tls(pid, tid);
		if (!fsbase && missing_tls_logged_pids_.insert(pid).second) {
			SPDLOG_WARN("software_perf_event_sampler: missing thread TLS fsbase for pid={} tid={}",
				    pid, tid);
		}
		perf_sample_override ov{ pid, tid, fsbase, user_sp, stack_ptr, dyn_size,
					 e.comm[0] ? e.comm : nullptr };
		const auto *prev_ov = current_perf_sample_override;
		current_perf_sample_override = &ov;
		uint64_t ret = 0;
		(void)prog->bpftime_prog_exec(&ctx, sizeof(ctx), &ret);
		current_perf_sample_override = prev_ov;
	}

	static void raw_sleep_us(uint64_t us) noexcept
	{
		struct timespec ts {};
		ts.tv_sec = static_cast<time_t>(us / 1000000ULL);
		ts.tv_nsec = static_cast<long>((us % 1000000ULL) * 1000ULL);
		(void)raw_sys(SYS_nanosleep, reinterpret_cast<int64_t>(&ts), 0);
	}

	struct oop_comm_entry {
		uint64_t key = 0;
		char comm[16]{};
	};

	struct oop_learn_budget_entry {
		uint64_t key = 0;
		uint32_t seen = 0;
	};

	struct oop_worker_scratch {
		oop_read_cache read_cache{};
		oop_comm_entry comm_cache[32]{};
		oop_learn_budget_entry learn_budget[32]{};
	};

	static void pre_shm_destroy_cb(void *owner) noexcept
	{
		auto *self = static_cast<software_perf_event_sampler *>(owner);
		if (bpftime_global_shm_is_initialized()) {
			self->oop_destroyed_ring_.store(
				shm_holder.global_shared_memory
					.get_uprobe_oop_ring(),
				std::memory_order_release);
		}
		self->stop_oop_workers();
	}

	static bool is_canonical_aligned_ptr(uint64_t v) noexcept
	{
		return v >= 0x10000ULL && v < 0x00007ffffffff000ULL &&
		       (v & 7u) == 0;
	}

	// Discover a TLS-rooted pointer chain (1..4 hops) whose terminal pointer
	// anchors a clustered set of non-stack reads (e.g. a thread's ephemeral
	// interpreter frame arena), and publish it to the ring's hint table.
	static void learn_extra_chain(uprobe_oop_ring *ring, int32_t prog_id,
				      int pid, uint64_t fsbase,
				      uint64_t stack_rsp,
				      const oop_read_tracker &tr) noexcept
	{
		if (fsbase == 0 || tr.log_len < 2)
			return;
		struct chain_node {
			uintptr_t ptr = 0;
			uint8_t depth = 0;
			int32_t off[uprobe_oop_ring::MAX_CHAIN_DEPTH]{};
			uint32_t hop_log_idx = 0;
		};
		chain_node nodes[16]{};
		uint32_t n_nodes = 0;
		bool is_hop_read[oop_read_tracker::MAX_LOG]{};
		for (uint32_t i = 0; i < tr.log_len && n_nodes < 16; ++i) {
			const auto &e = tr.log[i];
			if (e.size != 8 || !is_canonical_aligned_ptr(e.val8) ||
			    e.val8 == fsbase)
				continue;
			const bool addr_on_stack =
				stack_rsp != 0 && e.addr >= stack_rsp &&
				e.addr - stack_rsp < 65536;
			const bool val_on_stack =
				stack_rsp != 0 && e.val8 >= stack_rsp &&
				e.val8 - stack_rsp < 65536;
			const bool in_tls =
				!val_on_stack &&
				((e.addr >= fsbase && e.addr - fsbase <= 4096) ||
				 (e.addr < fsbase && fsbase - e.addr <= 4096 &&
				  !addr_on_stack));
			if (in_tls) {
				auto &nd = nodes[n_nodes++];
				nd.ptr = static_cast<uintptr_t>(e.val8);
				nd.depth = 1;
				nd.off[0] = static_cast<int32_t>(
					static_cast<intptr_t>(e.addr) -
					static_cast<intptr_t>(fsbase));
				nd.hop_log_idx = i;
				is_hop_read[i] = true;
				continue;
			}
			for (uint32_t j = 0; j < n_nodes && n_nodes < 16; ++j) {
				const auto &par = nodes[j];
				if (par.depth >=
				    uprobe_oop_ring::MAX_CHAIN_DEPTH)
					continue;
				if (e.addr >= par.ptr &&
				    e.addr - par.ptr < 2048) {
					auto &nd = nodes[n_nodes++];
					nd.ptr = static_cast<uintptr_t>(e.val8);
					nd.depth =
						static_cast<uint8_t>(par.depth +
								     1u);
					for (uint8_t k = 0; k < par.depth; ++k)
						nd.off[k] = par.off[k];
					nd.off[par.depth] =
						static_cast<int32_t>(e.addr -
								     par.ptr);
					nd.hop_log_idx = i;
					is_hop_read[i] = true;
					break;
				}
			}
		}
		if (n_nodes == 0)
			return;
		int best_idx = -1;
		uint32_t best_hits = 0;
		size_t best_back = 0, best_fwd = 0;
		for (uint32_t ni = 0; ni < n_nodes; ++ni) {
			const auto &nd = nodes[ni];
			uintptr_t seen_addrs[16]{};
			uint32_t hits = 0;
			bool has_struct = false;
			size_t max_back = 0, max_fwd = 0;
			for (uint32_t i = 0; i < tr.log_len; ++i) {
				const auto &r = tr.log[i];
				if (r.from_stack || is_hop_read[i])
					continue;
				const bool in_back =
					r.addr < nd.ptr &&
					(nd.ptr - r.addr <= 8192);
				const bool in_fwd =
					r.addr >= nd.ptr &&
					(r.addr - nd.ptr < 4096);
				if (!in_back && !in_fwd)
					continue;
				bool dup = false;
				for (uint32_t s = 0; s < hits && s < 16; ++s) {
					if (seen_addrs[s] == r.addr) {
						dup = true;
						break;
					}
				}
				if (!dup) {
					if (hits < 16)
						seen_addrs[hits] = r.addr;
					++hits;
				}
				if (r.size >= 32)
					has_struct = true;
				if (r.addr < nd.ptr) {
					max_back = std::max<size_t>(
						max_back, nd.ptr - r.addr);
				}
				if (r.addr <= UINTPTR_MAX - r.size &&
				    r.addr + r.size > nd.ptr) {
					max_fwd = std::max<size_t>(
						max_fwd,
						(r.addr + r.size) - nd.ptr);
				}
			}
			const bool ok = (hits >= 2) || (hits >= 1 && has_struct);
			if (!ok)
				continue;
			if (best_idx < 0 ||
			    nd.depth > nodes[best_idx].depth ||
			    (nd.depth == nodes[best_idx].depth &&
			     hits > best_hits)) {
				best_idx = static_cast<int>(ni);
				best_hits = hits;
				best_back = max_back;
				best_fwd = max_fwd;
			}
		}
		if (best_idx < 0)
			return;
		const auto &best = nodes[best_idx];
		const size_t max_stack = ring->max_stack_bytes();
		const size_t back_cap =
			std::min<size_t>(max_stack / 2, 4096u);
		const size_t fwd_cap =
			std::min<size_t>(std::max<size_t>(max_stack / 4, 512u),
					 1024u);
		const uint32_t back_bytes = static_cast<uint32_t>(std::clamp<size_t>(
			(best_back + 1024u + 511u) & ~std::size_t{ 511 },
			std::min<size_t>(1024u, back_cap), back_cap));
		const uint32_t fwd_bytes = static_cast<uint32_t>(std::clamp<size_t>(
			(best_fwd + 256u + 255u) & ~std::size_t{ 255 },
			std::min<size_t>(256u, fwd_cap), fwd_cap));
		if (ring->record_extra_chain_hint(prog_id, pid, best.depth,
						  best.off, back_bytes,
						  fwd_bytes)) {
			SPDLOG_INFO(
				"Out-of-process uprobe learned extra snapshot chain (prog_id={}, pid={}, depth={}, off0={}, back_bytes={}, fwd_bytes={}, hits={})",
				prog_id, pid, best.depth, best.off[0],
				back_bytes, fwd_bytes, best_hits);
		}
	}

	static const char *lookup_cached_comm(oop_comm_entry (&cache)[32],
					      int pid, int tid) noexcept
	{
		const uint64_t key = (static_cast<uint64_t>(
					      static_cast<uint32_t>(pid))
				      << 32) |
				     static_cast<uint32_t>(tid);
		auto &slot = cache[(key * 0x9e3779b97f4a7c15ULL) >> 59];
		if (slot.key != key) {
			slot.key = key;
			slot.comm[0] = '\0';
			char cpath[64];
			std::snprintf(cpath, sizeof(cpath),
				      "/proc/%d/task/%d/comm", pid, tid);
			if (size_t cn = read_proc_file(cpath, slot.comm,
						       sizeof(slot.comm));
			    cn > 0 && slot.comm[cn - 1] == '\n')
				slot.comm[cn - 1] = '\0';
		}
		return slot.comm[0] ? slot.comm : nullptr;
	}

	size_t drain_uprobe_oop_shard(uprobe_oop_ring *ring, size_t shard,
				      uint64_t &local_gen,
				      oop_worker_scratch &scratch)
	{
		if (!ring)
			return 0;
		const size_t shard_cap = ring->shard_capacity();
		const size_t max_stack = ring->max_stack_bytes();
		const bool adaptive = ring->adaptive_stack();
		const bool extra_chain = ring->extra_chain_enabled();
		uint64_t pos = 0;
		size_t drained = 0;
		for (size_t n = 0; n < shard_cap; ++n) {
			auto *s = ring->peek_ready_shard(shard, pos);
			if (!s)
				break;
			++drained;
			bpftime_prog *prog = nullptr;
			bool needs_comm = false;
			{
				std::lock_guard<std::mutex> lk(oop_prog_mu_);
				prog = ctx_.find_instantiated_prog(s->prog_id);
				if (!prog &&
				    ctx_.instantiate_progs_from_handlers(
					    bpftime_get_runtime_config()) == 0)
					prog = ctx_.find_instantiated_prog(
						s->prog_id);
				if (prog) {
					auto [cit, inserted] =
						oop_comm_progs_.emplace(
							s->prog_id, false);
					if (inserted) {
						for (const auto &in :
						     prog->get_insns()) {
							if (in.code == 0x85 &&
							    in.src_reg == 0 &&
							    (in.imm == 16 ||
							     in.imm == 12)) {
								cit->second =
									true;
								break;
							}
						}
					}
					needs_comm = cit->second;
				}
			}
			if (prog) {
				const int pid =
					s->pid.load(std::memory_order_relaxed);
				const uint64_t prev_h = oop_handled_.fetch_add(
					1, std::memory_order_relaxed);
				if (prev_h == 0) {
					SPDLOG_INFO(
						"Out-of-process uprobe ring active (first prog_id={}, pid={}, capacity={}, stack_bytes={}, workers={}, spin_us={}, adaptive={})",
						s->prog_id, pid,
						ring->capacity(), max_stack,
						oop_worker_count_, oop_spin_us_,
						adaptive ? 1 : 0);
				}
				const size_t regs_len = std::min<size_t>(
					s->regs_len,
					uprobe_oop_ring::MAX_REGS_BYTES);
				const size_t stack_len = std::min<size_t>(
					s->stack_len, max_stack);
				const size_t extra_room =
					max_stack > stack_len ?
						(max_stack - stack_len) :
						0;
				const size_t extra_len = std::min<size_t>(
					s->extra_len, extra_room);
				const uint8_t chain_len = std::min<uint8_t>(
					s->chain_len,
					uprobe_oop_ring::MAX_CHAIN_DEPTH);
				const uint8_t *slab =
					ring->slot_stack(shard, pos);
				const char *comm_ptr =
					needs_comm ?
						lookup_cached_comm(
							scratch.comm_cache, pid,
							s->tid) :
						nullptr;
				oop_read_tracker tracker{};
				if (extra_chain && max_stack > 0 &&
				    s->fsbase != 0 && s->extra_len == 0 &&
				    !ring->has_extra_chain_hint(s->prog_id,
								pid)) {
					const uint64_t ckey =
						uprobe_oop_ring::chain_key(
							s->prog_id, pid);
					auto &be =
						scratch.learn_budget[ckey & 31u];
					if (be.key != ckey) {
						be.key = ckey;
						be.seen = 0;
					}
					++be.seen;
					if (be.seen <= 256 ||
					    (be.seen <= 1024 &&
					     (be.seen & 15u) == 0) ||
					    (be.seen & (be.seen - 1u)) == 0) {
						tracker.learn_chain = true;
					}
				}
				perf_sample_override ov{};
				ov.pid = pid;
				ov.tid = s->tid;
				ov.fsbase = s->fsbase;
				ov.stack_rsp = s->user_sp;
				ov.stack_data = (slab && stack_len) ? slab :
								      nullptr;
				ov.stack_len = ov.stack_data ? stack_len : 0;
				ov.comm = comm_ptr;
				ov.event_gen = ++local_gen;
				ov.extra_addr = s->extra_addr;
				ov.extra_anchor = s->extra_anchor;
				ov.extra_data = (slab && extra_len) ?
							(slab + stack_len) :
							nullptr;
				ov.extra_len = ov.extra_data ? extra_len : 0;
				ov.chain_len = chain_len;
				for (uint8_t i = 0; i < chain_len; ++i) {
					ov.chain_addr[i] = s->chain_addr[i];
					ov.chain_val[i] = s->chain_val[i];
				}
				ov.tracker = (adaptive || extra_chain) ?
						     &tracker :
						     nullptr;
				ov.read_cache = &scratch.read_cache;
				const auto *prev_ov =
					current_perf_sample_override;
				const auto prev_cookie =
					current_thread_bpf_cookie;
				current_perf_sample_override = &ov;
				current_thread_bpf_cookie = s->cookie;
				uint64_t ret = 0;
				(void)prog->bpftime_prog_exec(s->regs, regs_len,
							      &ret);
				current_thread_bpf_cookie = prev_cookie;
				current_perf_sample_override = prev_ov;
				if (adaptive) {
					ring->record_site_stack_usage(
						s->prog_id, s->cookie,
						tracker.max_stack_off,
						tracker.stack_overflow);
				}
				if (extra_chain) {
					if (tracker.learn_chain) {
						learn_extra_chain(
							ring, s->prog_id, pid,
							s->fsbase, s->user_sp,
							tracker);
					} else if (ov.extra_anchor != 0) {
						ring->update_extra_chain_bounds(
							s->prog_id, pid,
							tracker.max_extra_back,
							tracker.max_extra_fwd,
							tracker.extra_overflow);
					}
				}
			}
			ring->finish_pop_shard(shard, pos);
		}
		return drained;
	}

	void ensure_oop_workers_started(uprobe_oop_ring *ring)
	{
		if (!ring ||
		    oop_destroyed_ring_.load(std::memory_order_acquire) == ring)
			return;
		if (oop_workers_init_.load(std::memory_order_acquire)) {
			if (oop_owner_pid_ == ::getpid())
				return;
			// Forked child: the parent's workers do not run here.
			stop_oop_workers();
		}
		std::lock_guard<std::mutex> lk(oop_worker_mu_);
		if (oop_workers_init_.load(std::memory_order_relaxed) ||
		    oop_destroyed_ring_.load(std::memory_order_acquire) == ring)
			return;
		oop_spin_us_ = uprobe_oop_ring::configured_spin_us();
		oop_worker_count_ = ring->worker_count();
		oop_owner_pid_ = ::getpid();
		oop_stop_.store(false, std::memory_order_relaxed);
		for (uint32_t sh = 0; sh < oop_worker_count_; ++sh) {
			oop_workers_.emplace_back([this, sh]() {
				uint64_t local_gen =
					static_cast<uint64_t>(sh + 1u) << 48;
				oop_worker_scratch scratch{};
				auto last_active =
					std::chrono::steady_clock::now();
				uint64_t idle_sleep_us = 10;
				while (!oop_stop_.load(
					std::memory_order_acquire)) {
					auto *r = shm_holder.global_shared_memory
							  .get_uprobe_oop_ring();
					if (!r) {
						raw_sleep_us(200);
						continue;
					}
					if (drain_uprobe_oop_shard(
						    r, sh, local_gen,
						    scratch) > 0) {
						last_active =
							std::chrono::steady_clock::now();
						idle_sleep_us = 10;
						continue;
					}
					if (oop_spin_us_ > 0) {
						const auto idle_us =
							static_cast<uint64_t>(
								std::chrono::duration_cast<
									std::chrono::microseconds>(
									std::chrono::steady_clock::now() -
									last_active)
									.count());
						if (idle_us < oop_spin_us_) {
#if defined(__x86_64__)
							__builtin_ia32_pause();
#elif defined(__aarch64__)
							__asm__ volatile(
								"yield");
#endif
							continue;
						}
					}
					raw_sleep_us(idle_sleep_us);
					idle_sleep_us = std::min<uint64_t>(
						idle_sleep_us * 2, 250);
				}
				if (auto *r = shm_holder.global_shared_memory
						      .get_uprobe_oop_ring())
					drain_uprobe_oop_shard(r, sh,
							       local_gen,
							       scratch);
			});
		}
		oop_workers_init_.store(true, std::memory_order_release);
	}

	void stop_oop_workers()
	{
		oop_stop_.store(true, std::memory_order_release);
		std::lock_guard<std::mutex> lk(oop_worker_mu_);
		const bool same_proc =
			(oop_owner_pid_ == 0 || oop_owner_pid_ == ::getpid());
		if (same_proc) {
			for (auto &t : oop_workers_) {
				if (t.joinable())
					t.join();
			}
			oop_workers_.clear();
		} else {
			// In a forked child these are joinable copies of the
			// parent's threads; destroying them calls std::terminate.
			// Leave them unowned instead.
			new std::vector<std::thread>(std::move(oop_workers_));
			oop_workers_.clear();
		}
		oop_owner_pid_ = 0;
		oop_workers_init_.store(false, std::memory_order_release);
	}

	// Run uprobe hits pushed by agents in BPFTIME_UPROBE_OUT_OF_PROCESS mode.
	void drain_uprobe_oop_ring()
	{
		auto *ring = shm_holder.global_shared_memory.get_uprobe_oop_ring();
		if (!ring)
			return;
		ensure_oop_workers_started(ring);
		if (oop_worker_count_ > 0)
			return; // dedicated adaptive-spin workers own the shards
		drain_uprobe_oop_shard(ring, 0, oop_inline_gen_,
				       oop_inline_scratch_);
	}

	void drain_samples()
	{
		const size_t n_entries = entries_.size();
		if (n_entries == 0)
			return;
		const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
		const size_t per_entry = std::max<size_t>(4, MAX_SAMPLES_PER_POLL / n_entries);
		const size_t start = drain_cursor_ % n_entries;
		drain_cursor_ = (start + 1) % n_entries;
		size_t processed = 0;
		std::vector<uint8_t> scratch;
		auto it = entries_.begin();
		std::advance(it, static_cast<std::ptrdiff_t>(start));
		for (size_t seen = 0; seen < n_entries && processed < MAX_SAMPLES_PER_POLL; ++seen) {
			if (it == entries_.end())
				it = entries_.begin();
			auto &e = it->second;
			++it;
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
					if (scratch.size() < rh.size)
						scratch.resize(rh.size);
					copy_from_ring(ring, e.data_size, tail, scratch.data(), rh.size);
					handle_sample(e, scratch.data(), rh.size);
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
	std::unordered_map<tid_key, perf_tid_entry, tid_key_hash> entries_;
	std::unordered_map<int, tid_activity> tid_activity_;
	std::unordered_set<int> missing_tls_logged_pids_;
	std::unordered_map<uint64_t, uint64_t> tls_cache_;
	std::unordered_map<int, std::chrono::steady_clock::time_point> next_tls_scan_;
	std::unordered_map<int, bool> oop_comm_progs_;
	size_t drain_cursor_ = 0;
	std::atomic<uint64_t> oop_handled_{ 0 };
	std::atomic<bool> oop_workers_init_{ false };
	std::atomic<bool> oop_stop_{ false };
	std::mutex oop_worker_mu_;
	std::mutex oop_prog_mu_;
	std::vector<std::thread> oop_workers_;
	pid_t oop_owner_pid_ = 0;
	uint32_t oop_worker_count_ = 0;
	uint64_t oop_spin_us_ = uprobe_oop_ring::DEFAULT_SPIN_US;
	uint64_t oop_inline_gen_ = (1ULL << 56);
	std::atomic<const uprobe_oop_ring *> oop_destroyed_ring_{ nullptr };
	oop_worker_scratch oop_inline_scratch_{};
	bool has_polled_ = false, has_reconciled_ = false;
	std::chrono::steady_clock::time_point last_poll_{}, last_reconcile_{};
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
