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
#include <climits>
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <bpf_attach_ctx.hpp>
#include <bpftime_shm_internal.hpp>
#include <bpftime_prog.hpp>
#include "bpftime_config.hpp"
#include <spdlog/spdlog.h>
#include <handler/perf_event_handler.hpp>
#include <bpftime_helper_group.hpp>
#include <handler/handler_manager.hpp>
#include <variant>
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
#include <cuda.h>
#include "nv_attach_private_data.hpp"
#endif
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
	// Failed handler ids recorded during this scan. Bounded by the handler
	// table capacity; zero-initialized, so a successful scan only touches
	// stack memory and performs no heap allocation.
	struct scan_failure {
		int id;
		int err;
		bool used;
	};
	scan_failure failures[BPFTIME_MAX_INSTANTIATED_HANDLERS] = {};
	auto record_failure = [&](int id, int err) {
		for (auto &seen : failures) {
			if (!seen.used)
				break;
			if (seen.id == id)
				return;
		}
		for (auto &seen : failures) {
			if (!seen.used) {
				seen = { .id = id, .err = err, .used = true };
				return;
			}
		}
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
	char detail[4096];
	std::size_t detail_used = 0;
	int failed_total = 0;
	for (const auto &seen : failures) {
		if (!seen.used)
			break;
		if (is_handler_instantiated(seen.id))
			continue;
		int written = std::snprintf(
			detail + detail_used, sizeof(detail) - detail_used,
			"%s%d (%d)", failed_total > 0 ? ", " : "", seen.id,
			seen.err);
		if (written < 0 ||
		    (std::size_t)written >= sizeof(detail) - detail_used)
			break;
		detail_used += (std::size_t)written;
		++failed_total;
	}
	if (failed_total > 0) {
		SPDLOG_WARN(
			"bpftime: {} handler(s) could not be instantiated: {}",
			failed_total, detail);
		if (failed_count)
			*failed_count = failed_total;
	}
	return 0;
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
			shm_holder.global_shared_memory.read_epoch_seq();
		return s == BPFTIME_EPOCH_SEQ_MISSING ||
		       s == last_epoch_seq_seen;
	};
	if (!epoch_ok())
		return 0;
	std::optional<shm_lifecycle_lock> shm_lock;
	// Avoid re-scanning the same still-unmapped module path for every
	// pending uprobe link in this single pass (zero allocation, no state
	// retained between passes). Unset until a miss: "" names the main
	// program, which is always mapped.
	std::optional<std::string_view> last_missed;
	for (int i = 0; i < (int)manager->size(); i++) {
		if (!manager->is_allocated(i) ||
		    is_handler_instantiated(i))
			continue;
		const auto *link_handler =
			std::get_if<bpf_link_handler>(&manager->get_handler(i));
		if (!link_handler || link_handler->attach_target_id < 0 ||
		    (std::size_t)link_handler->attach_target_id >=
			    manager->size() ||
		    !manager->is_allocated(link_handler->attach_target_id))
			continue;
		const auto *perf_handler = std::get_if<bpf_perf_event_handler>(
			&manager->get_handler(link_handler->attach_target_id));
		const auto *uprobe_data = perf_handler ?
			std::get_if<uprobe_perf_event_data>(&perf_handler->data) :
			nullptr;
		if (!uprobe_data)
			continue;
		const attach_impl_slot *impl_slot = nullptr;
		for (const auto &slot : attach_impl_table) {
			if (slot.used &&
			    slot.attach_type == (int)perf_handler->type) {
				impl_slot = &slot;
				break;
			}
		}
		if (impl_slot != nullptr && impl_slot->impl != nullptr &&
		    (last_missed == uprobe_data->_module_name ||
		     !impl_slot->impl->is_module_mapped(
			     uprobe_data->_module_name.c_str()))) {
			last_missed = uprobe_data->_module_name;
			continue;
		}
		if (!shm_lock) {
			shm_lock.emplace(get_global_shm_name(), true);
			if (!shm_lock->owns_lock() || !epoch_ok())
				return 0;
		}
		(void)instantiate_handler_at(manager, i, 0, config, false);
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
	if (handler_id < 0 ||
	    (std::size_t)handler_id >= BPFTIME_MAX_INSTANTIATED_HANDLERS)
		return nullptr;
	return prog_slots[handler_id].get();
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
			    id, *perf_ev_handler);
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
			if (err != -ENOENT)
				SPDLOG_ERROR(
					"Unable to instantiate perf event handler {} when instantiating link handler {}: {}",
					link_handler->attach_target_id, id,
					err);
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
	const int *attach_types, std::size_t attach_type_count,
	std::unique_ptr<attach::base_attach_impl> impl,
	attach_private_data_creator private_data_creator)
{
	impl->register_custom_helpers([&](unsigned int idx, const char *name,
					  bpftime_helper_fn func) -> int {
		SPDLOG_INFO("Register attach-impl defined helper {}, index {}",
			    name, idx);
		if (idx >= BPFTIME_MAX_HELPER_IDS)
			return -ENOSPC;
		helper_table[idx] = {
			.info = bpftime_helper_info{ .index = idx,
						    .name = name,
						    .fn = func },
			.used = true,
		};
		return 0;
	});
	if (attach_impl_holder_count >= BPFTIME_MAX_ATTACH_IMPL_TYPES) {
		SPDLOG_ERROR("Attach impl registry is full");
		return;
	}
	auto *impl_ptr = impl.get();
	attach_impl_holders[attach_impl_holder_count++] = std::move(impl);
	for (std::size_t i = 0; i < attach_type_count; i++) {
		int ty = attach_types[i];
		SPDLOG_DEBUG("Register attach type {} with attach impl {}", ty,
			     ty);
		bool stored = false;
		for (auto &slot : attach_impl_table) {
			if (!slot.used) {
				slot = { .attach_type = ty,
					 .impl = impl_ptr,
					 .creator = private_data_creator,
					 .used = true };
				stored = true;
				break;
			}
		}
		if (!stored)
			SPDLOG_ERROR("Attach type {} registry is full", ty);
	}
}

int bpf_attach_ctx::instantiate_prog_handler_at(int id,
						const bpf_prog_handler &handler,
						const runtime_config &config)
{
	if (id < 0 ||
	    (std::size_t)id >= BPFTIME_MAX_INSTANTIATED_HANDLERS)
		return -ENOSPC;
	const ebpf_inst *insns = handler.insns.data();
	size_t cnt = handler.insns.size();
	const char *name = handler.name.c_str();
	auto prog = std::make_unique<bpftime_prog>(insns, cnt, name);
	prog->set_prog_fd(id);
	// Attach-impl-defined helpers (e.g. the CUDA/GPU helper group) must be
	// registered into the prog before it is loaded:
	// bpftime_prog_load now rejects programs calling helpers that the VM
	// has not seen, so the load must see the full helper set.
	for (const auto &slot : helper_table) {
		if (slot.used)
			prog->bpftime_prog_register_raw_helper(slot.info);
	}
	if (int err = load_prog_and_helpers(prog.get(), config); err < 0) {
		SPDLOG_ERROR(
			"Failed to load program helpers for prog handler {}: {}",
			id, err);
		return err;
	}
	prog_slots[id] = std::move(prog);
	return 0;
}
int bpf_attach_ctx::instantiate_bpf_link_handler_at(
	int id, const bpf_link_handler &handler, bool handle_nv_attach_impl)
{
	if (id < 0 ||
	    (std::size_t)id >= BPFTIME_MAX_INSTANTIATED_HANDLERS)
		return -ENOSPC;
	SPDLOG_DEBUG(
		"Instantiating link handler: prog {} -> perf event {}, cookie {}",
		handler.prog_id, handler.attach_target_id,
		handler.attach_cookie.value_or(0));
	const int target_id = handler.attach_target_id;
	if (target_id < 0 ||
	    (std::size_t)target_id >= BPFTIME_MAX_INSTANTIATED_HANDLERS ||
	    !perf_event_slots[target_id].used) {
		SPDLOG_ERROR("Perf event handler {} is not instantiated",
			     target_id);
		return -ENOENT;
	}
	auto &perf_slot = perf_event_slots[target_id];
	attach::base_attach_impl *attach_impl = nullptr;
	// Find what kind of attach type it is
	for (const auto &slot : attach_impl_table) {
		if (slot.used && slot.attach_type == perf_slot.attach_type) {
			attach_impl = slot.impl;
			break;
		}
	}
	if (attach_impl == nullptr) {
		SPDLOG_ERROR("Attach type {} is not registered",
			     perf_slot.attach_type);
		return -ENOTSUP;
	}
	const int prog_id = handler.prog_id;
	if (prog_id < 0 ||
	    (std::size_t)prog_id >= BPFTIME_MAX_INSTANTIATED_HANDLERS ||
	    prog_slots[prog_id] == nullptr) {
		SPDLOG_ERROR("Program handler {} is not instantiated", prog_id);
		return -ENOENT;
	}
	auto *prog = prog_slots[prog_id].get();
	auto &priv_data = perf_slot.priv_data;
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
		data->instructions.assign(prog->get_insns().begin(),
					  prog->get_insns().end());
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
			*priv_data, perf_slot.attach_type);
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
			auto *nv_attach_private_data =
				dynamic_cast<attach::nv_attach_private_data *>(
					priv_data.get());
			if (!nv_attach_private_data)
				return -EINVAL;
			nv_attach_private_data->program_name = prog->prog_name();
			nv_attach_private_data->comm_shared_mem =
				this->cuda_ctx->cuda_shared_mem_device_pointer;
			nv_attach_private_data->map_basic_info.resize(1024);
			create_map_basic_info(std::span(
				nv_attach_private_data->map_basic_info));
			auto insn_span = prog->get_insns();
			nv_attach_private_data->instructions.assign(
				insn_span.begin(), insn_span.end());
			SPDLOG_INFO(
				"Loaded {} instructions (original) for cuda ebpf program",
				insn_span.size());
			attach_id =
				attach_impl->create_attach_with_ebpf_callback(
					[=](void *mem, size_t mem_size,
					    uint64_t *ret) -> int { return 0; },
					*priv_data, perf_slot.attach_type);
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
			*priv_data, perf_slot.attach_type);
	}
	if (attach_id < 0) {
		// Since the agent might be attach to a unrelated
		// process Using LD_PRELOAD, it's not an error here.
		SPDLOG_DEBUG("Unable to instantiate bpf link handler {}: {}",
			     id, attach_id);
		return attach_id;
	}
	attach_link_slots[id] = { .attach_id = attach_id,
				  .impl = attach_impl,
				  .used = true };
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
	const attach_impl_slot *impl_slot = nullptr;
	for (const auto &slot : attach_impl_table) {
		if (slot.used &&
		    slot.attach_type == (int)perf_handler.type) {
			impl_slot = &slot;
			break;
		}
	}
	if (impl_slot == nullptr) {
		SPDLOG_ERROR(
			"Unable to lookup attach implementation of attach type {}",
			(int)perf_handler.type);
		return -ENOENT;
	}
	if (id < 0 ||
	    (std::size_t)id >= BPFTIME_MAX_INSTANTIATED_HANDLERS)
		return -ENOSPC;
	std::unique_ptr<attach::attach_private_data> priv_data;
	auto private_data_gen = impl_slot->creator;
	int err = 0;
	if (perf_handler.type ==
		    (int)bpf_event_type::BPF_TYPE_UPROBE_OVERRIDE ||
	    perf_handler.type == (int)bpf_event_type::BPF_TYPE_UPROBE ||
	    perf_handler.type == (int)bpf_event_type::BPF_TYPE_URETPROBE ||
	    perf_handler.type == (int)bpf_event_type::BPF_TYPE_UREPLACE) {
		const auto *u =
			std::get_if<uprobe_perf_event_data>(&perf_handler.data);
		if (!u)
			return -EINVAL;
		char arg_str[PATH_MAX + 32];
		std::snprintf(arg_str, sizeof(arg_str), "%s:%ld",
			      u->_module_name.c_str(), (long)u->offset);
		priv_data.reset(private_data_gen(arg_str, err));
	} else if (perf_handler.type ==
		   (int)bpf_event_type::PERF_TYPE_TRACEPOINT) {
		const auto *tp =
			std::get_if<tracepoint_perf_event_data>(
				&perf_handler.data);
		if (!tp)
			return -EINVAL;
		char tp_spec[32];
		std::snprintf(tp_spec, sizeof(tp_spec), "%d",
			      tp->tracepoint_id);
		priv_data.reset(private_data_gen(tp_spec, err));
	} else if (perf_handler.type ==
				   (int)bpf_event_type::BPF_TYPE_KPROBE ||
		   perf_handler.type ==
				   (int)bpf_event_type::BPF_TYPE_KRETPROBE) {
		const auto *kp =
			std::get_if<kprobe_perf_event_data>(&perf_handler.data);
		if (!kp)
			return -EINVAL;
		priv_data.reset(private_data_gen(kp->func_name.c_str(), err));
	} else {
		const auto *cd =
			std::get_if<custom_perf_event_data>(&perf_handler.data);
		if (!cd)
			return -EINVAL;
		priv_data.reset(
			private_data_gen(cd->attach_argument.c_str(), err));
	}
	if (err < 0) {
		if (err != -ENOENT)
			SPDLOG_ERROR("Unable to parse private data of perf handler {} (type {}): {}",
				     id, perf_handler.type, err);
		return err;
	}
	SPDLOG_DEBUG("Instantiated perf event handler {}", id);
	perf_event_slots[id] = { .priv_data = std::move(priv_data),
				 .attach_type = (int)perf_handler.type,
				 .used = true };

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
	if (link_id < 0 ||
	    (std::size_t)link_id >= BPFTIME_MAX_INSTANTIATED_HANDLERS ||
	    !attach_link_slots[link_id].used) {
		SPDLOG_ERROR("Unable to find instantiated attach link id {}",
			     link_id);
		return -ENOENT;
	}
	auto &slot = attach_link_slots[link_id];
	if (slot.impl == nullptr) {
		SPDLOG_INFO("Detach: Ignore attach with empty impl: {}",
			    link_id);
		slot.used = false;
		return 0;
	}
	if (int err = slot.impl->detach_by_id(slot.attach_id); err < 0) {
		SPDLOG_ERROR(
			"Failed to detach attach link id {}, attach-specified id {}: {}",
			link_id, slot.attach_id, err);
		return err;
	}
	slot = {};
	return 0;
}
int bpf_attach_ctx::destroy_all_attach_links()
{
	std::lock_guard<std::mutex> lock(ctx_mutex);
	return destroy_all_attach_links_unlocked();
}

int bpf_attach_ctx::destroy_all_attach_links_unlocked()
{
	for (auto &slot : attach_link_slots) {
		if (!slot.used || !slot.impl)
			continue;
		if (int err = slot.impl->detach_by_id(slot.attach_id);
		    err < 0) {
			SPDLOG_ERROR("Unable to destroy attach link: {}", err);
			return err;
		}
		slot = {};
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
	for (auto &slot : prog_slots)
		slot.reset();
	for (auto &slot : attach_link_slots)
		slot = {};
	for (auto &slot : perf_event_slots)
		slot = {};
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
