/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "attach_private_data.hpp"
#include "base_attach_impl.hpp"
#include "bpftime_shm.hpp"

#include "handler/link_handler.hpp"
#include "handler/map_handler.hpp"
#include "handler/prog_handler.hpp"
#include <string>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <map>
#include <memory>
#include <bpf_attach_ctx.hpp>
#include <bpftime_shm_internal.hpp>
#include <bpftime_gpu_hooks.hpp>
#include <bpftime_prog.hpp>
#include "bpftime_config.hpp"
#include <spdlog/spdlog.h>
#include <handler/perf_event_handler.hpp>
#include <bpftime_helper_group.hpp>
#include <handler/handler_manager.hpp>
#include <utility>
#include <vector>
#include <variant>
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
#include "bpf_map/userspace/fix_hash_map.hpp"
#include "rocm_attach_private_data.hpp"
#include <linux/bpf.h>
#endif

namespace bpftime
{

int load_prog_and_helpers(bpftime_prog *prog, const runtime_config &config)
{
	if (config.enable_kernel_helper_group) {
		bpftime_helper_group::get_kernel_utils_helper_group()
			.add_helper_group_to_prog(prog);
	}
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
	auto seq = shm_holder.global_shared_memory.read_epoch_seq();
	if (seq == BPFTIME_EPOCH_SEQ_MISSING) {
		SPDLOG_WARN(
			"bpftime: shm epoch state missing; session tracking is disabled");
		seq = 0;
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
	auto run_pass = [&](bool handle_gpu_links) {
		for (int i = 0; i < (int)manager->size(); i++) {
			if (!manager->is_allocated(i))
				continue;
			if (int err = instantiate_handler_at(
				    manager, i, 0, config, handle_gpu_links);
			    err < 0) {
				SPDLOG_DEBUG(
					"Failed to instantiate handler {}: {}",
					i, err);
				record_failure(i, err);
			}
		}
	};
	run_pass(false);
#if defined(BPFTIME_ENABLE_CUDA_ATTACH) || defined(BPFTIME_ENABLE_ROCM_ATTACH)
	// Initialize GPU links last because they need map_basic_info from pass 1.
	run_pass(true);
#endif
	// A handler that failed one pass but succeeded the other is
	// instantiated by the end of the scan, so drop it from the final
	// failure set.
	if (!failures.empty()) {
		std::string detail;
		int failed_total = 0;
		for (const auto &[id, err] : failures) {
			if (is_handler_instantiated(id))
				continue;
			if (failed_total > 0)
				detail += ", ";
			detail += std::to_string(id) + " (" +
				  std::to_string(err) + ")";
			++failed_total;
		}
		if (failed_total > 0) {
			SPDLOG_WARN(
				"bpftime: {} handler(s) could not be instantiated: {}",
				failed_total, detail);
			if (failed_count)
				*failed_count = failed_total;
		}
	}
	return 0;
}

void bpf_attach_ctx::record_pending_uprobe(
	int id, int target_id, const bpf_link_handler &link,
	const handler_manager *manager)
{
	const auto *ph = std::get_if<bpf_perf_event_handler>(
		&manager->get_handler(target_id));
	const auto *u = ph ?
		std::get_if<uprobe_perf_event_data>(&ph->data) :
		nullptr;
	if (u == nullptr || !attach_impls.contains((int)ph->type))
		return;
	const std::size_t recorded =
		pending_uprobe_count.load(std::memory_order_acquire);
	for (std::size_t i = 0; i < recorded; i++)
		if (pending_uprobes[i].link_id == id)
			return;
	// Append without interning; a full table/pool or an overlong path
	// fails open. At most 128 paths fit the 16 KiB pool.
	const char *src = u->_module_name;
	const std::size_t len = std::strlen(src);
	if (recorded >= max_pending_uprobes ||
	    len >= pending_module_name_max ||
	    len + 1 > pending_module_paths_capacity -
			     pending_module_paths_len) {
		SPDLOG_WARN(
			"bpftime: pending uprobe link {} skipped (table/pool full or path too long)",
			id);
		return;
	}
	const uint32_t name_off =
		static_cast<uint32_t>(pending_module_paths_len);
	std::memcpy(pending_module_paths + pending_module_paths_len, src,
		    len + 1);
	pending_module_paths_len += len + 1;
	pending_uprobes[recorded] = {
		.link_id = id,
		.target_id = target_id,
		.prog_id = link.prog_id,
		.attach_type = (int)ph->type,
		.module_name_off = name_off,
		.has_attach_cookie = link.attach_cookie.has_value(),
		.attach_cookie = link.attach_cookie.value_or(0),
		.offset = u->offset,
	};
	pending_uprobe_count.store(recorded + 1, std::memory_order_release);
}

int bpf_attach_ctx::attach_pending_uprobes()
{
	if (!has_pending_uprobes())
		return 0;
	std::unique_lock<std::mutex> lock(ctx_mutex, std::try_to_lock);
	if (!lock.owns_lock())
		return 0;
	const std::size_t recorded =
		pending_uprobe_count.load(std::memory_order_acquire);
	std::size_t kept = 0;
	const char *last_missed = nullptr;
	for (std::size_t idx = 0; idx < recorded; idx++) {
		const auto &p = pending_uprobes[idx];
		const char *module_name =
			pending_module_paths + p.module_name_off;
		auto impl_it = attach_impls.find(p.attach_type);
		// Stale entries (link/prog/impl gone) are dropped.
		if (is_handler_instantiated(p.link_id) ||
		    !instantiated_progs.contains(p.prog_id) ||
		    impl_it == attach_impls.end() ||
		    impl_it->second.first == nullptr)
			continue;
		bool retain = false;
		if (!is_handler_instantiated(p.target_id)) {
			// Probe each still-unmapped path once per pass.
			const bool unmapped =
				(last_missed &&
				 std::strcmp(last_missed,
					     module_name) == 0) ||
				!impl_it->second.first->is_module_mapped(
					module_name);
			if (unmapped) {
				last_missed = module_name;
				retain = true;
			} else if (instantiate_uprobe_perf_event(
					   p.target_id, p.attach_type,
					   module_name, p.offset) < 0) {
				retain = true;
			}
		}
		if (!retain) {
			std::optional<uint64_t> cookie;
			if (p.has_attach_cookie)
				cookie = p.attach_cookie;
			bpf_link_handler link(p.prog_id, p.target_id, cookie);
			retain = instantiate_bpf_link_handler_at(
					 p.link_id, link, false) != 0;
		}
		if (retain)
			pending_uprobes[kept++] = p;
	}
	pending_uprobe_count.store(kept, std::memory_order_release);
	return 0;
}

bpf_attach_ctx::~bpf_attach_ctx()
{
	SPDLOG_INFO("Destructor: bpf_attach_ctx");
	if (gpu_attach_state) {
		// Weak no-ops in a CPU-only build; the NVIDIA backend owns the
		// watcher thread teardown and the mailbox destructor.
		bpftime_gpu_stop_watcher(gpu_attach_state);
		bpftime_gpu_destroy_attach_state(gpu_attach_state);
		gpu_attach_state = nullptr;
	}
}

void *bpf_attach_ctx::get_gpu_comm_shared_mem_ptr() const
{
	if (!gpu_attach_state)
		return nullptr;
	return bpftime_gpu_comm_shared_mem(gpu_attach_state);
}

// create a probe context
bpf_attach_ctx::bpf_attach_ctx()
{
	SPDLOG_INFO("bpf_attach_ctx constructed");
	// The weak fallback returns null on CPU-only builds, leaving GPU attach
	// disabled; the NVIDIA backend returns the per-process mailbox state.
	gpu_attach_state = bpftime_gpu_create_attach_state();
	if (gpu_attach_state)
		bpftime_gpu_start_watcher(gpu_attach_state);
	else
		SPDLOG_WARN(
			"GPU shared communication memory not available; the GPU attach will be disabled for this process");
}

bpftime_prog *bpf_attach_ctx::find_instantiated_prog(int handler_id) const
{
	auto program = instantiated_progs.find(handler_id);
	return program == instantiated_progs.end() ? nullptr :
						    program->second.get();
}

int bpf_attach_ctx::instantiate_handler_at(const handler_manager *manager,
					   int id, int depth,
					   const runtime_config &config,
					   bool handle_nv_attach_impl)
{
	SPDLOG_DEBUG("Instantiating handler at {}", id);
	if (is_handler_instantiated(id)) {
		SPDLOG_DEBUG("Handler {} already instantiated", id);
		return 0;
	}
	if (depth >= 16) {
		SPDLOG_CRITICAL("Loop detected when instantiating handler {}",
				id);
		return -1;
	}
	auto &handler = manager->get_handler(id);
	if (const auto *prog_handler =
		    std::get_if<bpf_prog_handler>(&handler)) {
		if (int err = instantiate_prog_handler_at(
			    id, *prog_handler, config);
		    err < 0) {
			SPDLOG_ERROR(
				"Unable to instantiate bpf prog handler {}: {}",
				id, err);
			return err;
		}
	} else if (const auto *perf_ev_handler =
			   std::get_if<bpf_perf_event_handler>(&handler)) {
		if (int err = instantiate_perf_event_handler_at(
			    id, *perf_ev_handler, manager);
		    err < 0) {
			if (err != -ENOENT)
				SPDLOG_ERROR(
					"Unable to instantiate bpf perf event handler {}: {}",
					id, err);
			return err;
		}
	} else if (const auto *link_handler =
			   std::get_if<bpf_link_handler>(&handler)) {
		if (int err = instantiate_handler_at(
			    manager, link_handler->prog_id, depth + 1, config,
			    handle_nv_attach_impl);
		    err < 0) {
			SPDLOG_ERROR(
				"Unable to instantiate prog handler {} when instantiating link handler {}: {}",
				link_handler->prog_id, id, err);
			return err;
		}
		if (int err = instantiate_handler_at(
			    manager, link_handler->attach_target_id, depth + 1,
			    config, handle_nv_attach_impl);
		    err < 0) {
			const int tid = link_handler->attach_target_id;
			if (err == -ENOENT && !handle_nv_attach_impl &&
			    tid >= 0 && (std::size_t)tid < manager->size() &&
			    manager->is_allocated(tid))
				record_pending_uprobe(id, tid, *link_handler,
						      manager);
			if (err != -ENOENT)
				SPDLOG_ERROR(
					"Unable to instantiate perf event handler {} when instantiating link handler {}: {}",
					tid, id, err);
			return err;
		}
		if (int err = instantiate_bpf_link_handler_at(
			    id, *link_handler, handle_nv_attach_impl);
		    err < 0) {
			SPDLOG_DEBUG(
				"Unable to instantiate bpf link handler {}: {}",
				id, err);
			return err;
		}
	} else {
		SPDLOG_DEBUG("Instantiating type {}", handler.index());
	}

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
					  bpftime_helper_fn func) -> int {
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
	const char *name = handler.name;
	auto prog = std::make_unique<bpftime_prog>(insns, cnt, name);
	prog->set_prog_fd(id);
	// Attach-impl-defined helpers (e.g. the CUDA/GPU helper group) must be
	// registered into the prog before it is loaded:
	// bpftime_prog_load now rejects programs calling helpers that the VM
	// has not seen, so the load must see the full helper set.
	for (const auto &item : helpers) {
		prog->bpftime_prog_register_raw_helper(item.second);
	}
	if (int err = load_prog_and_helpers(prog.get(), config); err < 0) {
		SPDLOG_ERROR(
			"Failed to load program helpers for prog handler {}: {}",
			id, err);
		return err;
	}
	instantiated_progs[id] = std::move(prog);
	return 0;
}
int bpf_attach_ctx::instantiate_bpf_link_handler_at(
	int id, const bpf_link_handler &handler, bool handle_nv_attach_impl)
{
	SPDLOG_DEBUG(
		"Instantiating link handler: prog {} -> perf event {}, cookie {}",
		handler.prog_id, handler.attach_target_id,
		handler.attach_cookie.value_or(0));
	auto perf_itr = instantiated_perf_events.find(handler.attach_target_id);
	if (perf_itr == instantiated_perf_events.end()) {
		SPDLOG_ERROR("Perf event handler {} is not instantiated",
			     handler.attach_target_id);
		return -ENOENT;
	}
	auto &[priv_data, attach_type] = perf_itr->second;
	attach::base_attach_impl *attach_impl;
	// Find what kind of attach type it is
	if (auto itr = attach_impls.find(attach_type);
	    itr != attach_impls.end()) {
		attach_impl = itr->second.first;
	} else {
		SPDLOG_ERROR("Attach type {} is not registered", attach_type);
		return -ENOTSUP;
	}
	auto prog_itr = instantiated_progs.find(handler.prog_id);
	if (prog_itr == instantiated_progs.end()) {
		SPDLOG_ERROR("Program handler {} is not instantiated",
			     handler.prog_id);
		return -ENOENT;
	}
	auto prog = prog_itr->second.get();
	SPDLOG_DEBUG(
		"Instantiating bpf link {}, bpftime_prog->prog_name() = {}", id,
		prog->prog_name());
	int attach_id;
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
	if (prog->is_rocm()) {
		if (!handle_nv_attach_impl)
			return 0;
		auto *data = dynamic_cast<attach::rocm_attach_private_data *>(
			priv_data.get());
		if (!data)
			return -EINVAL;
		data->instructions = prog->get_insns();
		data->maps.clear();
		for (size_t pc = 0; pc < data->instructions.size(); ++pc) {
			const auto &insn = data->instructions[pc];
			if (insn.code != EBPF_OP_LDDW)
				continue;
			++pc;
			if (insn.src_reg != 1)
				continue;
			if (std::any_of(data->maps.begin(), data->maps.end(),
					[&](const auto &m) {
						return m.fd == insn.imm;
					}))
				continue;
			auto &shm = shm_holder.global_shared_memory;
			auto *map = shm.is_map_fd(insn.imm) ?
					    std::get_if<bpf_map_handler>(
						    &shm.get_handler(insn.imm)) :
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
					long result;
					if constexpr (std::is_same_v<decltype(impl.get()),
								     hash_map_impl *>) {
						// A probe must not wait on a CPU map writer.
						result = op == 2 ?
							impl->elem_update(&key, value, flags, false) :
							impl->elem_delete(&key, false);
					} else {
						result = op == 2 ?
							impl->elem_update(&key, value, flags) :
							impl->elem_delete(&key);
					}
					if (result < -1)
						return result;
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
			data->maps.push_back(std::move(binding));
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
		if (!gpu_attach_state) {
			SPDLOG_WARN(
				"GPU attach state is not initialized; skipping CUDA attach for link {}",
				id);
			return -ENODEV;
		}
		if (!handle_nv_attach_impl) {
			SPDLOG_INFO(
				"Skipping nv attach handler {} since we are not handling nv handles",
				id);
			return 0;
		}
		const auto &insns = prog->get_insns();
		int new_attach_id = 0;
		int rc = bpftime_gpu_instantiate_link(
			gpu_attach_state, priv_data.get(), attach_impl,
			insns.data(), insns.size(), prog->prog_name(),
			attach_type, &new_attach_id);
		if (rc < 0)
			return rc;
		attach_id = new_attach_id;
	} else
#endif
	{
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
		if (bpftime_gpu_is_nv_attach_private_data(priv_data.get())) {
			SPDLOG_ERROR(
				"A CUDA attach must be used with a CUDA program (program with name starts with `cuda__`), not {}",
				prog->prog_name());
			return -1;
		}
#endif
		auto cookie = handler.attach_cookie;
		if (attach_impl->runs_in_signal_context()) {
			if (int err = prog->prepare_for_signal_execution();
			    err < 0)
				return err;
		}
		attach_id = attach_impl->create_attach_with_ebpf_callback(
			[=](void *mem, size_t mem_size, uint64_t *ret) -> int {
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
	return 0;
}
int bpf_attach_ctx::instantiate_uprobe_perf_event(
	int id, int attach_type, const char *module_name, uint64_t offset)
{
	auto itr = attach_impls.find(attach_type);
	if (itr == attach_impls.end())
		return -ENOENT;
	// Stack-built "module:offset": no heap allocation on dlopen().
	char arg_str[pending_module_name_max + 32];
	const int arg_len = std::snprintf(arg_str, sizeof(arg_str), "%s:%llu",
					  module_name ? module_name : "",
					  (unsigned long long)offset);
	if (arg_len < 0)
		return -EINVAL;
	if (static_cast<std::size_t>(arg_len) >= sizeof(arg_str))
		return -ENAMETOOLONG;
	int err = 0;
	auto priv_data = itr->second.second(std::string_view(arg_str), err);
	if (err < 0) {
		if (err != -ENOENT)
			SPDLOG_ERROR(
				"Unable to parse uprobe private data `{}`: {}",
				arg_str, err);
		return err;
	}
	instantiated_perf_events[id] =
		std::make_pair(std::move(priv_data), attach_type);
	return 0;
}

int bpf_attach_ctx::instantiate_perf_event_handler_at(
	int id, const bpf_perf_event_handler &perf_handler,
	const handler_manager *manager)
{
	SPDLOG_DEBUG("Instantiating perf event handler at {}, type {}", id,
		     (int)perf_handler.type);
	if (perf_handler.type == (int)bpf_event_type::PERF_TYPE_SOFTWARE) {
		SPDLOG_DEBUG(
			"Detected software perf event at {}, nothing need to do",
			id);
		return 0;
	}
	if (perf_handler.type ==
		    (int)bpf_event_type::BPF_TYPE_UPROBE_OVERRIDE ||
	    perf_handler.type == (int)bpf_event_type::BPF_TYPE_UPROBE ||
	    perf_handler.type == (int)bpf_event_type::BPF_TYPE_URETPROBE ||
	    perf_handler.type == (int)bpf_event_type::BPF_TYPE_UREPLACE) {
		const auto *u = std::get_if<uprobe_perf_event_data>(
			&perf_handler.data);
		if (u == nullptr)
			return -EINVAL;
		return instantiate_uprobe_perf_event(
			id, (int)perf_handler.type, u->_module_name,
			u->offset);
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
	// Inline names live in the handler; long names resolve via the pool.
	int err = 0;
	if (perf_handler.type == (int)bpf_event_type::PERF_TYPE_TRACEPOINT) {
		const auto *tp = std::get_if<tracepoint_perf_event_data>(&perf_handler.data);
		if (!tp)
			return -EINVAL;
		priv_data = private_data_gen(std::to_string(tp->tracepoint_id), err);
	} else if (perf_handler.type == (int)bpf_event_type::BPF_TYPE_KPROBE ||
		   perf_handler.type == (int)bpf_event_type::BPF_TYPE_KRETPROBE) {
		const auto *kp = std::get_if<kprobe_perf_event_data>(&perf_handler.data);
		if (!kp)
			return -EINVAL;
		const char *func_name = kp->long_name_idx >= 0 ?
			manager->get_long_name(kp->long_name_idx) :
			kp->func_name;
		if (!func_name)
			return -ENOENT;
		priv_data = private_data_gen(func_name, err);
	} else {
		const auto *cd = std::get_if<custom_perf_event_data>(&perf_handler.data);
		if (!cd)
			return -EINVAL;
		const char *attach_arg = cd->long_name_idx >= 0 ?
			manager->get_long_name(cd->long_name_idx) :
			cd->attach_argument;
		if (!attach_arg)
			return -ENOENT;
		priv_data = private_data_gen(attach_arg, err);
	}
	if (err < 0) {
		if (err != -ENOENT)
			SPDLOG_ERROR("Unable to parse private data of perf handler {} (type {}): {}",
				     id, perf_handler.type, err);
		return err;
	}
	SPDLOG_DEBUG("Instantiated perf event handler {}", id);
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
	for (auto it = instantiated_attach_links.begin();
	     it != instantiated_attach_links.end();) {
		auto [attach_id, impl] = it->second;
		if (!impl) {
			++it;
			continue;
		}
		if (int err = impl->detach_by_id(attach_id); err < 0) {
			SPDLOG_ERROR("Unable to destroy attach link {}: {}",
				     it->first, err);
			return err;
		}
		it = instantiated_attach_links.erase(it);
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
	pending_uprobe_count.store(0, std::memory_order_release);
	pending_module_paths_len = 0;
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
		    is_handler_instantiated(i))
			continue;
		const auto *prog_handler = std::get_if<bpf_prog_handler>(
			&manager->get_handler(i));
		if (!prog_handler)
			continue;
		(void)instantiate_prog_handler_at(i, *prog_handler, config);
	}
	return 0;
}

} // namespace bpftime
