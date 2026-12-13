/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "attach_private_data.hpp"
#include "base_attach_impl.hpp"
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
#include "trap_uprobe_attach_impl.hpp"
#endif
#include "bpftime_shm.hpp"

#include "handler/link_handler.hpp"
#include "handler/map_handler.hpp"
#include "handler/prog_handler.hpp"
#include <cstring>
#include <string>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <map>
#include <memory>
#include <bpf_attach_ctx.hpp>
#include <bpftime_shm_internal.hpp>
#include <bpftime_prog.hpp>
#include "bpftime_config.hpp"
#include <spdlog/spdlog.h>
#include <handler/perf_event_handler.hpp>
#include <bpftime_helper_group.hpp>
#include <handler/handler_manager.hpp>
#include <utility>
#include <vector>
#include <variant>
#include <sys/resource.h>
#if defined(__linux__)
#include <atomic>
#include <fcntl.h>
#include <pthread.h>
#include <sys/syscall.h>
#endif
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
#include <cuda.h>
#include "nv_attach_private_data.hpp"
#endif
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
#include "bpf_map/userspace/fix_hash_map.hpp"
#include "rocm_attach_private_data.hpp"
#include <linux/bpf.h>
#endif

extern "C" uint64_t bpftime_set_retval(uint64_t value);
namespace bpftime
{
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#define BPFTIME_UPROBE_OOP 1
// Bumped in fork children so out-of-process uprobe hits re-read pid/tid.
static std::atomic<uint32_t> oop_fork_gen{ 1 };
static const int oop_atfork = pthread_atfork(
	nullptr, nullptr, [] { oop_fork_gen.fetch_add(1); });

static bool parse_hex(const char *&p, uintptr_t &out) noexcept
{
	uintptr_t v = 0;
	const char *s = p;
	for (; (*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f'); ++p)
		v = (v << 4) |
		    (*p <= '9' ? uintptr_t(*p - '0') : uintptr_t(*p - 'a' + 10));
	out = v;
	return p != s;
}

// Raw-syscall /proc/self/maps lookup for sp's readable VMA: no fopen, no
// malloc, no glibc locks (safe even inside malloc/dlopen uprobes).
static bool find_sp_vma(uintptr_t sp, uintptr_t &lo, uintptr_t &hi) noexcept
{
	int fd = (int)syscall(SYS_openat, AT_FDCWD, "/proc/self/maps",
			      O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return false;
	char buf[4096], line[64];
	size_t lp = 0;
	for (ssize_t n; (n = syscall(SYS_read, fd, buf, sizeof(buf))) > 0;) {
		for (ssize_t i = 0; i < n; ++i) {
			if (buf[i] != '\n') {
				if (lp + 1 < sizeof(line))
					line[lp++] = buf[i];
				continue;
			}
			line[lp] = '\0';
			lp = 0;
			const char *p = line;
			uintptr_t s = 0, e = 0;
			if (parse_hex(p, s) && *p++ == '-' && parse_hex(p, e) &&
			    *p++ == ' ' && *p == 'r' && sp >= s && sp < e) {
				lo = s, hi = e;
				syscall(SYS_close, fd);
				return true;
			}
		}
	}
	syscall(SYS_close, fd);
	return false;
}

static bool is_valid_user_ptr(uintptr_t p) noexcept
{
	return p >= 0x10000ULL && p < 0x00007ffffffff000ULL && (p & 7u) == 0;
}

// Out-of-process uprobe hit: hand regs, fsbase, bounded C-stack snapshot and
// (when opted in via BPFTIME_UPROBE_OOP_EXTRA_CHAIN=1 and auto-learned) a
// TLS-rooted extra slab snapshot to the collector.
static void push_uprobe_hit(uprobe_oop_ring *ring, int32_t prog_id,
			    uint64_t cookie, const void *mem, size_t mem_size)
{
	struct thread_info {
		uint32_t gen;
		int pid, tid;
		bool pvmr_denied;
		uintptr_t lo, hi;
		bool vma_failed;
	};
	// initial-exec static TLS avoids __tls_get_addr / malloc / loader locks.
	static __thread thread_info ti __attribute__((tls_model("initial-exec"))) = {};
	static __thread bool in_push __attribute__((tls_model("initial-exec"))) = false;
	if (in_push)
		return;
	in_push = true;
	const int saved_errno = errno;
	const uint32_t gen = oop_fork_gen.load(std::memory_order_relaxed);
	if (oop_atfork != 0 || ti.gen != gen) {
		ti.gen = gen;
		ti.pid = (int)syscall(SYS_getpid);
		ti.tid = (int)syscall(SYS_gettid);
		ti.pvmr_denied = false;
		ti.lo = ti.hi = 0;
		ti.vma_failed = false;
	}
	uint64_t fsbase = 0, sp = 0;
#if defined(__x86_64__)
	__asm__ volatile("mov %%fs:0, %0" : "=r"(fsbase));
	constexpr size_t sp_off = 19 * 8;
#else
	__asm__ volatile("mrs %0, tpidr_el0" : "=r"(fsbase));
	constexpr size_t sp_off = 31 * 8;
#endif
	if (mem && mem_size >= sp_off + 8)
		memcpy(&sp, (const uint8_t *)mem + sp_off, 8);
	const size_t max_stack = ring->max_stack_bytes();
	size_t stack_len = 0;
	if (max_stack > 0 && sp != 0) {
		const size_t limit = ring->hint_stack_limit(prog_id, cookie);
		if (limit > 0) {
			if (sp < ti.lo || sp >= ti.hi) {
				if (!ti.vma_failed &&
				    !find_sp_vma(sp, ti.lo, ti.hi))
					ti.vma_failed = true;
			}
			const size_t avail = (sp >= ti.lo && sp < ti.hi) ?
						     (ti.hi - sp) :
						     (4096 - (sp & 4095));
			stack_len = std::min(avail, limit);
		}
	}
	uint64_t chain_addr[uprobe_oop_ring::MAX_CHAIN_DEPTH]{};
	uint64_t chain_val[uprobe_oop_ring::MAX_CHAIN_DEPTH]{};
	uint8_t chain_len = 0;
	uint64_t extra_addr = 0, extra_anchor = 0;
	size_t extra_len = 0;
	uprobe_oop_ring::extra_chain_hint_data ch{};
	if (ring->extra_chain_enabled() && max_stack > 0 && fsbase != 0 &&
	    !ti.pvmr_denied &&
	    ring->get_extra_chain_hint(prog_id, ti.pid, ch)) {
		uintptr_t cur = static_cast<uintptr_t>(fsbase);
		bool chain_ok = true;
		for (uint8_t d = 0; d < ch.depth; ++d) {
			const uintptr_t ptr_addr = static_cast<uintptr_t>(
				static_cast<intptr_t>(cur) + ch.off[d]);
			if (!is_valid_user_ptr(ptr_addr)) {
				chain_ok = false;
				break;
			}
			uint64_t val = 0;
			errno = 0;
			const ssize_t r = uprobe_oop_ring::safe_copy_from_self(
				ti.pid, ptr_addr, &val, sizeof(val));
			if (r != static_cast<ssize_t>(sizeof(val))) {
				if (r < 0 &&
				    (errno == EPERM || errno == ENOSYS))
					ti.pvmr_denied = true;
				chain_ok = false;
				break;
			}
			chain_addr[d] = ptr_addr;
			chain_val[d] = val;
			chain_len = static_cast<uint8_t>(d + 1u);
			if (!is_valid_user_ptr(static_cast<uintptr_t>(val))) {
				chain_ok = false;
				break;
			}
			cur = static_cast<uintptr_t>(val);
		}
		if (chain_ok && !ti.pvmr_denied) {
			const uintptr_t want_lo =
				cur > ch.back_bytes ? (cur - ch.back_bytes) :
						      0x10000ULL;
			const uintptr_t want_hi =
				cur <= UINTPTR_MAX - ch.fwd_bytes ?
					(cur + ch.fwd_bytes) :
					cur;
			uintptr_t copy_lo = std::max<uintptr_t>(want_lo,
								0x10000ULL);
			uintptr_t copy_hi = want_hi;
			if (copy_hi > copy_lo) {
				size_t extra_want = copy_hi - copy_lo;
				size_t rem = max_stack > stack_len ?
						     (max_stack - stack_len) :
						     0;
				if (extra_want > rem && max_stack >= 4096) {
					const size_t reserve =
						std::min<size_t>(extra_want,
								 max_stack / 2);
					if (reserve > rem &&
					    max_stack - reserve >= 2048) {
						stack_len = max_stack - reserve;
						rem = reserve;
					}
				}
				if (extra_want > rem && rem > 0) {
					const size_t avail_fwd =
						copy_hi > cur ? (copy_hi - cur) :
								0;
					const size_t fwd_keep =
						std::min<size_t>(
							avail_fwd,
							std::max<size_t>(
								std::min<size_t>(
									rem,
									128u),
								rem / 4));
					copy_hi = std::min(copy_hi,
							   cur + fwd_keep);
					copy_lo = (copy_hi > rem) ?
							  std::max(copy_lo,
								   copy_hi - rem) :
							  copy_lo;
				}
				if (copy_hi > copy_lo &&
				    (copy_hi - copy_lo) <= rem) {
					extra_addr = copy_lo;
					extra_anchor = cur;
					extra_len = copy_hi - copy_lo;
				}
			}
		}
	}
#if BPFTIME_ENABLE_MPK
	int saved = shm_holder.global_shared_memory.open_mpk_write_window();
#endif
	ring->try_push(prog_id, ti.pid, ti.tid, cookie, fsbase, sp, mem,
		       mem_size, stack_len ? (const void *)sp : nullptr,
		       stack_len, extra_addr, extra_anchor, nullptr, extra_len,
		       chain_len, chain_addr, chain_val,
		       /*safe_extra_copy=*/true, &ti.pvmr_denied);
#if BPFTIME_ENABLE_MPK
	shm_holder.global_shared_memory.restore_mpk_rights(saved);
#endif
	errno = saved_errno;
	in_push = false;
}
#endif

int load_prog_and_helpers(bpftime_prog *prog, const runtime_config &config)
{
#if defined(__linux__)
	if (config.enable_kernel_helper_group) {
		bpftime_helper_group::get_kernel_utils_helper_group()
			.add_helper_group_to_prog(prog);
	}
#endif
	if (config.enable_ufunc_helper_group) {
		bpftime_helper_group::get_ufunc_helper_group()
			.add_helper_group_to_prog(prog);
	}
	if (config.enable_shm_maps_helper_group) {
		bpftime_helper_group::get_shm_maps_helper_group()
			.add_helper_group_to_prog(prog);
	}
	return prog->bpftime_prog_load(config.jit_enabled);
}

int bpf_attach_ctx::init_attach_ctx_from_handlers(const runtime_config &config,
						  int *failed_count)
{
	const handler_manager *manager =
		shm_holder.global_shared_memory.get_manager();
	if (!manager) {
		if (failed_count)
			*failed_count = 0;
		return -1;
	}
	return init_attach_ctx_from_handlers(manager, config, failed_count);
}

// create a attach context and progs from handlers
int bpf_attach_ctx::init_attach_ctx_from_handlers(
	const handler_manager *manager, const runtime_config &config,
	int *failed_count)
{
	if (failed_count)
		*failed_count = 0;
	std::lock_guard<std::mutex> lock(ctx_mutex);
	for (int attempt = 0; attempt < 3; attempt++) {
		auto seq = shm_holder.global_shared_memory.read_stable_epoch_seq();
		if (seq == BPFTIME_EPOCH_SEQ_MISSING) {
			SPDLOG_WARN(
				"bpftime: shm epoch state missing; session tracking is disabled");
			seq = 0;
		}
		if (seq == BPFTIME_EPOCH_SEQ_UNSTABLE) {
			SPDLOG_INFO(
				"bpftime: shm epoch_seq is unstable before handler scan; retrying");
			continue;
		}
		// Detect shm session switch and rebind.
		if (seq != last_epoch_seq_seen) {
			if (last_epoch_seq_seen != 0) {
				SPDLOG_INFO(
					"bpftime: shm session changed (epoch_seq {} -> {}), rebinding",
					(unsigned long long)last_epoch_seq_seen,
					(unsigned long long)seq);
			} else {
				SPDLOG_INFO("bpftime: shm epoch_seq = {}",
					    (unsigned long long)seq);
			}
			destroy_all_attach_links_unlocked();
			reset_instantiated_state_unlocked();
			last_epoch_seq_seen = seq;
		}
		const std::uint64_t epoch_before = last_epoch_seq_seen;
		// Failed (handler id, first error) pairs of this scan. The
		// vector stays empty on the common success path, so a normal
		// scan performs no heap allocation here.
		std::vector<std::pair<int, int>> failures;
		auto record_failure = [&](int id, int err) {
			for (const auto &[seen_id, _] : failures) {
				if (seen_id == id)
					return;
			}
			failures.emplace_back(id, err);
		};
		for (int i = 0; i < (int)manager->size(); i++) {
			if (manager->is_allocated(i)) {
				std::set<int> stk;
				if (int err = instantiate_handler_at(
					    manager, i, stk, config, false);
				    err < 0) {
					SPDLOG_DEBUG(
						"Failed to instantiate handler {}: {}",
						i, err);
					// Unable to instantiate handler may not be an
					// error. We can continue trying to instantiate
					// other handlers.
					record_failure(i, err);
				}
			}
		}
		SPDLOG_DEBUG(
			"Main initializing for handlers done; initializing CUDA link handles");
		/// Initialize nvda links at the last time, because they require
		/// map_basic_info
		for (int i = 0; i < (int)manager->size(); i++) {
			if (manager->is_allocated(i)) {
				std::set<int> stk;
				if (int err = instantiate_handler_at(
					    manager, i, stk, config, true);
				    err < 0) {
					SPDLOG_DEBUG(
						"Failed to instantiate handler {}: {}",
						i, err);
					record_failure(i, err);
				}
			}
		}
		// Emit the aggregate warning and hand the distinct failed
		// handler count to the caller only when this scan is about
		// to be accepted as stable, so an unstable retry never logs
		// a stale partial result. A handler that failed one pass but
		// succeeded the other is instantiated by the end of the
		// scan, so drop it from the final failure set.
		auto finalize_scan = [&]() {
			if (failures.empty())
				return;
			std::string detail;
			int failed_total = 0;
			for (const auto &[id, err] : failures) {
				if (instantiated_handlers.contains(id))
					continue;
				if (failed_total > 0)
					detail += ", ";
				detail += std::to_string(id) + " (" +
					  std::to_string(err) + ")";
				++failed_total;
			}
			if (failed_total == 0)
				return;
			SPDLOG_WARN(
				"bpftime: {} handler(s) could not be instantiated: {}",
				failed_total, detail);
			if (failed_count)
				*failed_count = failed_total;
		};
		const std::uint64_t epoch_after =
			shm_holder.global_shared_memory.read_stable_epoch_seq();
		if (epoch_after == BPFTIME_EPOCH_SEQ_MISSING) {
			finalize_scan();
			return 0;
		}
		if (epoch_after == BPFTIME_EPOCH_SEQ_UNSTABLE) {
			SPDLOG_INFO(
				"bpftime: shm epoch_seq is unstable after handler scan; retrying");
			destroy_all_attach_links_unlocked();
			reset_instantiated_state_unlocked();
			continue;
		}
		if (epoch_after == epoch_before || epoch_after == last_epoch_seq_seen) {
			finalize_scan();
			return 0;
		}
		SPDLOG_INFO(
			"bpftime: shm epoch_seq changed during handler scan ({} -> {}), retrying",
			(unsigned long long)epoch_before,
			(unsigned long long)epoch_after);
		destroy_all_attach_links_unlocked();
		reset_instantiated_state_unlocked();
		last_epoch_seq_seen = epoch_after;
	}
	return -EAGAIN;
}

int bpf_attach_ctx::attach_uninstantiated_handlers(const runtime_config &config)
{
	std::unique_lock<std::mutex> lock(ctx_mutex, std::try_to_lock);
	const handler_manager *manager =
		lock.owns_lock() ?
			shm_holder.global_shared_memory.get_manager() :
			nullptr;
	if (!manager)
		return 0;
	auto epoch_ok = [&]() noexcept {
		const std::uint64_t s =
			shm_holder.global_shared_memory.read_stable_epoch_seq(1);
		return s != BPFTIME_EPOCH_SEQ_UNSTABLE &&
		       (s == BPFTIME_EPOCH_SEQ_MISSING || s == last_epoch_seq_seen);
	};
	if (!epoch_ok())
		return 0;
	std::optional<shm_lifecycle_lock> shm_lock;
	for (int i = 0; i < (int)manager->size(); i++) {
		if (!manager->is_allocated(i) ||
		    instantiated_handlers.contains(i) ||
		    !std::holds_alternative<bpf_link_handler>(
			    manager->get_handler(i)))
			continue;
		const auto &link_handler =
			std::get<bpf_link_handler>(manager->get_handler(i));
		if (link_handler.attach_target_id < 0 ||
		    (std::size_t)link_handler.attach_target_id >=
			    manager->size() ||
		    !manager->is_allocated(link_handler.attach_target_id) ||
		    !std::holds_alternative<bpf_perf_event_handler>(
			    manager->get_handler(
				    link_handler.attach_target_id)))
			continue;
		const auto &perf_handler = std::get<bpf_perf_event_handler>(
			manager->get_handler(link_handler.attach_target_id));
		if (!std::holds_alternative<uprobe_perf_event_data>(
			    perf_handler.data))
			continue;
		if (!instantiated_handlers.contains(
			    link_handler.attach_target_id)) {
			auto impl_it = attach_impls.find(
				(int)perf_handler.type);
			const auto &uprobe_data =
				std::get<uprobe_perf_event_data>(
					perf_handler.data);
			if (impl_it != attach_impls.end() &&
			    impl_it->second.first != nullptr &&
			    !impl_it->second.first->is_module_mapped(
				    uprobe_data._module_name.c_str()))
				continue;
		}
		if (!shm_lock) {
			shm_lock.emplace(get_global_shm_name(), true);
			if (!shm_lock->owns_lock() || !epoch_ok())
				return 0;
		}
		std::set<int> stk;
		(void)instantiate_handler_at(manager, i, stk, config, false);
	}
	return 0;
}

bpf_attach_ctx::~bpf_attach_ctx()
{
	SPDLOG_INFO("Destructor: bpf_attach_ctx");
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	if (cuda_ctx) {
		stop_cuda_watcher_thread();
	}
#endif
}

// create a probe context
bpf_attach_ctx::bpf_attach_ctx()
{
	SPDLOG_INFO("bpf_attach_ctx constructed");
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	if (auto ctx = cuda::create_cuda_context(); ctx) {
		cuda_ctx = std::move(*ctx);
		start_cuda_watcher_thread();
	} else {
		SPDLOG_WARN(
			"CUDA shared communication memory not available; CUDA attach will be disabled for this process");
	}
#endif
}

bpftime_prog *bpf_attach_ctx::find_instantiated_prog(int handler_id) const
{
	auto program = instantiated_progs.find(handler_id);
	return program == instantiated_progs.end() ? nullptr :
						    program->second.get();
}

int bpf_attach_ctx::instantiate_handler_at(const handler_manager *manager,
					   int id, std::set<int> &stk,
					   const runtime_config &config,
					   bool handle_nv_attach_impl)
{
	SPDLOG_DEBUG("Instantiating handler at {}", id);
	if (instantiated_handlers.contains(id)) {
		SPDLOG_DEBUG("Handler {} already instantiated", id);
		return 0;
	}
	if (stk.contains(id)) {
		SPDLOG_CRITICAL("Loop detected when instantiating handler {}",
				id);
		return -1;
	}
	stk.insert(id);
	auto &handler = manager->get_handler(id);
	if (std::holds_alternative<bpf_prog_handler>(handler)) {
		if (int err = instantiate_prog_handler_at(
			    id, std::get<bpf_prog_handler>(handler), config);
		    err < 0) {
			SPDLOG_ERROR(
				"Unable to instantiate bpf prog handler {}: {}",
				id, err);
			return err;
		}
	} else if (std::holds_alternative<bpf_perf_event_handler>(handler)) {
		if (int err = instantiate_perf_event_handler_at(
			    id, std::get<bpf_perf_event_handler>(handler));
		    err < 0) {
			if (err != -ENOENT)
				SPDLOG_ERROR(
					"Unable to instantiate bpf perf event handler {}: {}",
					id, err);
			return err;
		}
	} else if (std::holds_alternative<bpf_link_handler>(handler)) {
		auto &link_handler = std::get<bpf_link_handler>(handler);
		if (int err = instantiate_handler_at(
			    manager, link_handler.prog_id, stk, config,
			    handle_nv_attach_impl);
		    err < 0) {
			SPDLOG_ERROR(
				"Unable to instantiate prog handler {} when instantiating link handler {}: {}",
				link_handler.prog_id, id, err);
			return err;
		}
		if (int err = instantiate_handler_at(
			    manager, link_handler.attach_target_id, stk, config,
			    handle_nv_attach_impl);
		    err < 0) {
			if (err != -ENOENT)
				SPDLOG_ERROR(
					"Unable to instantiate perf event handler {} when instantiating link handler {}: {}",
					link_handler.attach_target_id, id, err);
			return err;
		}
		if (int err = instantiate_bpf_link_handler_at(
			    id, link_handler, handle_nv_attach_impl);
		    err < 0) {
			SPDLOG_DEBUG(
				"Unable to instantiate bpf link handler {}: {}",
				id, err);
			return err;
		}
	} else {
		SPDLOG_DEBUG("Instantiating type {}", handler.index());
	}
	stk.erase(id);

	SPDLOG_DEBUG("Instantiating done: {}", id);
	return 0;
}

void bpf_attach_ctx::register_attach_impl(
	std::initializer_list<int> &&attach_types,
	std::unique_ptr<attach::base_attach_impl> &&impl,
	std::function<std::unique_ptr<attach::attach_private_data>(
		const std::string_view &, int &)>
		private_data_creator)
{
	impl->register_custom_helpers([&](unsigned int idx, const char *name,
					  void *func) -> int {
		SPDLOG_INFO("Register attach-impl defined helper {}, index {}",
			    name, idx);
		this->helpers[idx] = bpftime_helper_info{ .index = idx,
							  .name = name,
							  .fn = func };
		return 0;
	});
	auto *impl_ptr = impl.get();
	attach_impl_holders.emplace_back(std::move(impl));
	for (auto ty : attach_types) {
		SPDLOG_DEBUG("Register attach type {} with attach impl {}", ty,
			     typeid(impl_ptr).name());
		attach_impls[ty] =
			std::make_pair(impl_ptr, private_data_creator);
	}
}
int bpf_attach_ctx::instantiate_prog_handler_at(int id,
						const bpf_prog_handler &handler,
						const runtime_config &config)
{
	const ebpf_inst *insns = handler.insns.data();
	size_t cnt = handler.insns.size();
	const char *name = handler.name.c_str();
	instantiated_progs[id] =
		std::make_unique<bpftime_prog>(insns, cnt, name);
	bpftime_prog *prog = instantiated_progs[id].get();
	// Attach-impl-defined helpers (e.g. the CUDA/GPU helper group) must be
	// registered into the prog before it is loaded:
	// bpftime_prog_load now rejects programs calling helpers that the VM
	// has not seen, so the load must see the full helper set.
	for (const auto &item : helpers) {
		prog->bpftime_prog_register_raw_helper(item.second);
	}
	if (int err = load_prog_and_helpers(prog, config); err < 0) {
		SPDLOG_ERROR(
			"Failed to load program helpers for prog handler {}: {}",
			id, err);
		return err;
	}
	instantiated_handlers.insert(id);
	return 0;
}
int bpf_attach_ctx::instantiate_bpf_link_handler_at(
	int id, const bpf_link_handler &handler, bool handle_nv_attach_impl)
{
	SPDLOG_DEBUG(
		"Instantiating link handler: prog {} -> perf event {}, cookie {}",
		handler.prog_id, handler.attach_target_id,
		handler.attach_cookie.value_or(0));
	auto &[priv_data, attach_type] =
		instantiated_perf_events[handler.attach_target_id];
	attach::base_attach_impl *attach_impl;
	// Find what kind of attach type it is
	if (auto itr = attach_impls.find(attach_type);
	    itr != attach_impls.end()) {
		attach_impl = itr->second.first;
	} else {
		SPDLOG_ERROR("Attach type {} is not registered", attach_type);
		return -ENOTSUP;
	}
	auto prog = instantiated_progs.at(handler.prog_id).get();
	SPDLOG_DEBUG(
		"Instantiating bpf link {}, bpftime_prog->prog_name() = {}", id,
		prog->prog_name());
	int attach_id;
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
	if (prog->is_rocm()) {
		if (!handle_nv_attach_impl)
			return 0;
		auto &data = dynamic_cast<attach::rocm_attach_private_data &>(
			*priv_data);
		data.instructions = prog->get_insns();
		data.maps.clear();
		for (size_t pc = 0; pc < data.instructions.size(); ++pc) {
			const auto &insn = data.instructions[pc];
			if (insn.code != EBPF_OP_LDDW)
				continue;
			++pc;
			if (insn.src_reg != 1)
				continue;
			if (std::any_of(data.maps.begin(), data.maps.end(),
					[&](const auto &m) {
						return m.fd == insn.imm;
					}))
				continue;
			auto &shm = shm_holder.global_shared_memory;
			auto *map = shm.is_map_fd(insn.imm) ?
					    &std::get<bpf_map_handler>(
						    shm.get_handler(insn.imm)) :
					    nullptr;
			if (!map ||
			    (map->type != bpf_map_type::BPF_MAP_TYPE_ARRAY &&
			     map->type != bpf_map_type::BPF_MAP_TYPE_HASH) ||
			    (map->type == bpf_map_type::BPF_MAP_TYPE_HASH &&
			     (map->attr.flags & BPF_F_NO_PREALLOC)) ||
			    map->get_key_size() != sizeof(uint32_t) ||
			    (map->attr.flags &
			     (BPF_F_RDONLY_PROG | BPF_F_WRONLY_PROG)))
				return -ENOTSUP;
			attach::rocm_map_binding binding{};
			binding.fd = insn.imm;
			binding.info.enabled = true;
			binding.info.key_size = map->get_key_size();
			binding.info.value_size = map->get_value_size();
			binding.info.max_entries = map->get_max_entries();
			binding.info.map_type = (int)map->type;
			std::tie(binding.segment_base, binding.segment_size) =
				shm.mapped_region();
			auto bind = [&](auto impl) {
				if (!impl)
					return false;
				binding.info.extra_buffer = impl.get();
				binding.invoke = [impl](unsigned op, uint32_t key,
							 const void *value,
							 uint64_t flags) -> uint64_t {
					if (op == 1)
						return reinterpret_cast<uint64_t>(
							impl->elem_lookup(&key));
					errno = 0;
					long result;
					if constexpr (std::is_same_v<decltype(impl.get()),
								     fix_size_hash_map_impl *>) {
						// A probe must not wait on a CPU map writer.
						result = op == 2 ?
							impl->elem_update(&key, value, flags, false) :
							impl->elem_delete(&key, false);
					} else {
						result = op == 2 ?
							impl->elem_update(&key, value, flags) :
							impl->elem_delete(&key);
					}
					return result < 0 ?
						       -int64_t(errno ? errno : EIO) :
						       result;
				};
				return true;
			};
			const bool retained = map->type == bpf_map_type::BPF_MAP_TYPE_HASH ?
				bind(shm.retain_hash_map(insn.imm)) :
				bind(shm.retain_array_map(insn.imm));
			if (!retained)
				return -ENOENT;
			data.maps.push_back(std::move(binding));
		}
		attach_id = attach_impl->create_attach_with_ebpf_callback(
			[](void *, size_t, uint64_t *) -> int { return 0; },
			*priv_data, attach_type);
	} else
#endif
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	if (prog->is_cuda()) {
		SPDLOG_INFO(
			"Instantiating bpf link {} and the corresponding program {} is cuda program",
			id, prog->prog_name());
		if (!cuda_ctx) {
			SPDLOG_WARN(
				"CUDA context is not initialized; skipping CUDA attach for link {}",
				id);
			return -ENODEV;
		}
		if (handle_nv_attach_impl) {
			SPDLOG_INFO(
				"Handling link to CUDA program: {}, recording it..",
				id);
			auto &nv_attach_private_data =
				dynamic_cast<attach::nv_attach_private_data &>(
					*priv_data);
			nv_attach_private_data.program_name = prog->prog_name();
			nv_attach_private_data.comm_shared_mem =
				this->cuda_ctx->cuda_shared_mem_device_pointer;
			nv_attach_private_data.instructions = prog->get_insns();
			SPDLOG_INFO(
				"Loaded {} instructions (original) for cuda ebpf program",
				prog->get_insns().size());
			nv_attach_private_data.map_basic_info =
				this->create_map_basic_info(1024);
			attach_id =
				attach_impl->create_attach_with_ebpf_callback(
					[=](void *mem, size_t mem_size,
					    uint64_t *ret) -> int { return 0; },
					*priv_data, attach_type);
		} else {
			SPDLOG_INFO(
				"Skipping nv attach handler {} since we are not handling nv handles",
				id);
			return 0;
		}
	} else
#endif
	{
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
		if (auto p = dynamic_cast<attach::nv_attach_private_data *>(
			    priv_data.get());
		    p) {
			SPDLOG_ERROR(
				"A CUDA attach must be used with a CUDA program (program with name starts with `cuda__`), not {}",
				prog->prog_name());
			return -1;
		}
#endif
		auto cookie = handler.attach_cookie;
#if BPFTIME_UPROBE_OOP
		auto *oop_ring =
			(attach_type == (int)bpf_event_type::BPF_TYPE_UPROBE ||
			 attach_type == (int)bpf_event_type::BPF_TYPE_URETPROBE) ?
				shm_holder.global_shared_memory.get_uprobe_oop_ring() :
				nullptr;
		const int32_t prog_id = handler.prog_id;
#endif
#if BPFTIME_HAVE_TRAP_UPROBE_ATTACH
		if (dynamic_cast<attach::trap::trap_attach_impl *>(attach_impl)) {
#if BPFTIME_UPROBE_OOP
			// Signal-based traps require async-signal-safe callbacks.
			oop_ring = nullptr;
#endif
			if (int err = prog->prepare_for_signal_execution(); err < 0)
				return err;
		}
#endif
		attach_id = attach_impl->create_attach_with_ebpf_callback(
			[=](void *mem, size_t mem_size, uint64_t *ret) -> int {
#if BPFTIME_UPROBE_OOP
				if (oop_ring) {
					push_uprobe_hit(oop_ring, prog_id,
							cookie.value_or(0),
							mem, mem_size);
					if (ret)
						*ret = 0;
					return 0;
				}
#endif
				if (auto *ctx = attach::current_signal_callback)
					ctx->cookie = cookie;
				else
					current_thread_bpf_cookie = cookie;
				int err = prog->bpftime_prog_exec(
					(void *)mem, mem_size, ret);
				return err;
			},
			*priv_data, attach_type);
	}
	if (attach_id < 0) {
		// Since the agent might be attach to a unrelated
		// process Using LD_PRELOAD, it's not an error here.
		SPDLOG_DEBUG("Unable to instantiate bpf link handler {}: {}",
			     id, attach_id);
		return attach_id;
	}
	instantiated_attach_links[id] = std::make_pair(attach_id, attach_impl);
	instantiated_handlers.insert(id);
	return 0;
}
int bpf_attach_ctx::instantiate_perf_event_handler_at(
	int id, const bpf_perf_event_handler &perf_handler)
{
	SPDLOG_DEBUG("Instantiating perf event handler at {}, type {}", id,
		     (int)perf_handler.type);
	if (perf_handler.type == (int)bpf_event_type::PERF_TYPE_SOFTWARE) {
		SPDLOG_DEBUG(
			"Detected software perf event at {}, nothing need to do",
			id);
		return 0;
	}
	std::unique_ptr<attach::attach_private_data> priv_data;

	auto itr = attach_impls.find((int)perf_handler.type);
	if (itr == attach_impls.end()) {
		SPDLOG_ERROR(
			"Unable to lookup attach implementation of attach type {}",
			(int)perf_handler.type);
		return -ENOENT;
	}
	auto &[attach_impl, private_data_gen] = itr->second;
	if (perf_handler.type ==
		    (int)bpf_event_type::BPF_TYPE_UPROBE_OVERRIDE ||
	    perf_handler.type == (int)bpf_event_type::BPF_TYPE_UPROBE ||
	    perf_handler.type == (int)bpf_event_type::BPF_TYPE_URETPROBE ||
	    perf_handler.type == (int)bpf_event_type::BPF_TYPE_UREPLACE) {
		auto &uprobe_data =
			std::get<uprobe_perf_event_data>(perf_handler.data);
		std::string arg_str;
		arg_str += uprobe_data._module_name;
		arg_str += ':';
		arg_str += std::to_string(uprobe_data.offset);
		int err = 0;
		priv_data = private_data_gen(arg_str, err);
		if (err < 0) {
			if (err != -ENOENT)
				SPDLOG_ERROR(
					"Unable to parse private data of uprobe perf handler {}, arg_str `{}`: {}",
					id, arg_str, err);
			return err;
		}
	} else if (perf_handler.type ==
		   (int)bpf_event_type::PERF_TYPE_TRACEPOINT) {
		auto &tracepoint_data =
			std::get<tracepoint_perf_event_data>(perf_handler.data);
		int err = 0;
		priv_data = private_data_gen(
			std::to_string(tracepoint_data.tracepoint_id), err);
		if (err < 0) {
			SPDLOG_ERROR(
				"Unable to parse private data of tracepoint perf handler {}, tp_id `{}`: {}",
				id, tracepoint_data.tracepoint_id, err);
			return err;
		}
	} else if (perf_handler.type == (int)bpf_event_type::BPF_TYPE_KPROBE ||
		   perf_handler.type ==
			   (int)bpf_event_type::BPF_TYPE_KRETPROBE) {
		auto &kprobe_data =
			std::get<kprobe_perf_event_data>(perf_handler.data);
		int err = 0;
		priv_data =
			private_data_gen(kprobe_data.func_name.c_str(), err);
		if (err < 0) {
			SPDLOG_ERROR(
				"Unable to parse private data of kprobe/kretprobe {}, func name {}, err = {}",
				id, kprobe_data.func_name, err);
			return err;
		}
		SPDLOG_DEBUG(
			"Created kprobe/kretprobe private data at id {}, string value {}",
			id, priv_data->to_string());
	} else {
		auto &custom_data =
			std::get<custom_perf_event_data>(perf_handler.data);
		int err = 0;
		priv_data = private_data_gen(
			std::string(custom_data.attach_argument), err);
		if (err < 0) {
			SPDLOG_ERROR(
				"Unable to parse private data of attach type {}, err={}, raw string={}",
				perf_handler.type, err,
				custom_data.attach_argument);
			return err;
		}
	}
	SPDLOG_DEBUG("Instantiated perf event handler {}", id);
	instantiated_handlers.insert(id);
	instantiated_perf_events[id] =
		std::make_pair(std::move(priv_data), (int)perf_handler.type);

	return 0;
}
int bpf_attach_ctx::destroy_instantiated_attach_link(int link_id)
{
	std::lock_guard<std::mutex> lock(ctx_mutex);
	return destroy_instantiated_attach_link_unlocked(link_id);
}

int bpf_attach_ctx::destroy_instantiated_attach_link_unlocked(int link_id)
{
	SPDLOG_DEBUG("Destroy attach link {}", link_id);
	if (auto itr = instantiated_attach_links.find(link_id);
	    itr != instantiated_attach_links.end()) {
		auto [attach_id, impl] = itr->second;
		if (impl == nullptr) {
			SPDLOG_INFO("Detach: Ignore attach with empty impl: {}",
				    link_id);
			return 0;
		}
		if (int err = impl->detach_by_id(attach_id); err < 0) {
			SPDLOG_ERROR(
				"Failed to detach attach link id {}, attach-specified id {}: {}",
				link_id, attach_id, err);
			return err;
		}
		instantiated_attach_links.erase(itr);
		return 0;
	} else {
		SPDLOG_ERROR("Unable to find instantiated attach link id {}",
			     link_id);
		return -ENOENT;
	}
}
int bpf_attach_ctx::destroy_all_attach_links()
{
	std::lock_guard<std::mutex> lock(ctx_mutex);
	return destroy_all_attach_links_unlocked();
}

int bpf_attach_ctx::destroy_all_attach_links_unlocked()
{
	// Avoid modifying along with iterating..
	std::vector<int> to_detach;
	for (const auto &[k, _] : instantiated_attach_links)
		to_detach.push_back(k);
	for (auto k : to_detach) {
		SPDLOG_DEBUG("Destroying attach link {}", k);
		if (int err = destroy_instantiated_attach_link_unlocked(k);
		    err < 0) {
			SPDLOG_ERROR("Unable to destroy attach link {}: {}", k,
				     err);
			return err;
		}
	}
	return 0;
}

void bpf_attach_ctx::reset_instantiated_state()
{
	std::lock_guard<std::mutex> lock(ctx_mutex);
	reset_instantiated_state_unlocked();
}

void bpf_attach_ctx::reset_instantiated_state_unlocked()
{
	instantiated_progs.clear();
	instantiated_attach_links.clear();
	instantiated_perf_events.clear();
	instantiated_handlers.clear();
}

int bpf_attach_ctx::instantiate_progs_from_handlers(
	const runtime_config &config)
{
	const handler_manager *manager =
		shm_holder.global_shared_memory.get_manager();
	if (!manager)
		return -1;
	for (int i = 0; i < (int)manager->size(); i++) {
		if (!manager->is_allocated(i) ||
		    instantiated_handlers.contains(i) ||
		    !std::holds_alternative<bpf_prog_handler>(
			    manager->get_handler(i)))
			continue;
		(void)instantiate_prog_handler_at(
			i, std::get<bpf_prog_handler>(manager->get_handler(i)),
			config);
	}
	return 0;
}

} // namespace bpftime
