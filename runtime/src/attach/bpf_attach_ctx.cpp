/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include <bpf_attach_ctx.hpp>
#include <bpftime_gpu_hooks.hpp>
#include <bpftime_prog.hpp>
#include <bpftime_shm_internal.hpp>
#include <handler/handler_manager.hpp>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <string>
#include <variant>
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
#include "rocm_attach_private_data.hpp"
#include <linux/bpf.h>
#endif

namespace bpftime
{

int load_prog_and_helpers(bpftime_prog *prog, const runtime_config &config)
{
	if (config.enable_kernel_helper_group)
		bpftime_helper_group::get_kernel_utils_helper_group()
			.add_helper_group_to_prog(prog);
	if (config.enable_ufunc_helper_group)
		bpftime_helper_group::get_ufunc_helper_group()
			.add_helper_group_to_prog(prog);
	if (config.enable_shm_maps_helper_group)
		bpftime_helper_group::get_shm_maps_helper_group()
			.add_helper_group_to_prog(prog);
	return prog->bpftime_prog_load(config.jit_enabled);
}

int bpf_attach_ctx::init_attach_ctx_from_handlers(const runtime_config &config,
						  int *failed_count)
{
	return init_attach_ctx_from_handlers(
		shm_holder.global_shared_memory.get_manager(), config,
		failed_count);
}

int bpf_attach_ctx::init_attach_ctx_from_handlers(const handler_manager *manager,
						  const runtime_config &config,
						  int *failed_count)
{
	if (failed_count)
		*failed_count = 0;
	if (!manager)
		return -1;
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
	auto run_pass = [&](bool handle_gpu_links) {
		for (int i = 0; i < (int)manager->size(); i++) {
			if (!manager->is_allocated(i))
				continue;
			int err = instantiate_handler_at(manager, i, 0, config,
							 handle_gpu_links);
			if (err >= 0)
				continue;
			// Only the second pass can repeat a failed id.
			if (!handle_gpu_links ||
			    std::none_of(failures.begin(), failures.end(),
					 [i](const auto &f) {
						 return f.first == i;
					 }))
				failures.emplace_back(i, err);
		}
	};
	run_pass(false);
#if defined(BPFTIME_ENABLE_CUDA_ATTACH) || defined(BPFTIME_ENABLE_ROCM_ATTACH)
	// Initialize GPU links last because they need map_basic_info from
	// pass 1.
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

int bpf_attach_ctx::attach_uninstantiated_handlers(const runtime_config &config)
{
	std::unique_lock<std::mutex> lock(ctx_mutex, std::try_to_lock);
	if (!lock.owns_lock())
		return 0;
	auto *manager = shm_holder.global_shared_memory.get_manager();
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
		if (!manager->is_allocated(i) || is_handler_instantiated(i))
			continue;
		const auto *link =
			std::get_if<bpf_link_handler>(&manager->get_handler(i));
		if (!link || !manager->is_allocated(link->attach_target_id))
			continue;
		const auto *event = std::get_if<bpf_perf_event_handler>(
			&manager->get_handler(link->attach_target_id));
		if (!event)
			continue;
		auto *uprobe =
			std::get_if<uprobe_perf_event_data>(&event->data);
		if (!uprobe)
			continue;
		if (!is_handler_instantiated(link->attach_target_id)) {
			auto *impl = get_attach_impl_by_attach_type(event->type)
					     .value_or(nullptr);
			if (impl &&
			    (last_missed == uprobe->_module_name ||
			     !impl->is_module_mapped(uprobe->_module_name))) {
				last_missed = uprobe->_module_name;
				continue;
			}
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
	if (is_handler_instantiated(id))
		return 0;
	if (depth >= 16) {
		SPDLOG_CRITICAL("Loop detected when instantiating handler {}",
				id);
		return -1;
	}
	const auto &handler = manager->get_handler(id);
	if (auto *prog = std::get_if<bpf_prog_handler>(&handler))
		return instantiate_prog_handler_at(id, *prog, config);
	if (auto *event = std::get_if<bpf_perf_event_handler>(&handler))
		return instantiate_perf_event_handler_at(id, *event, manager);
	auto *link = std::get_if<bpf_link_handler>(&handler);
	if (!link)
		return 0;

	// A link needs its program first, then its attach target.
	for (int dep : { link->prog_id, link->attach_target_id }) {
		if (int err = instantiate_handler_at(manager, dep, depth + 1,
						     config,
						     handle_nv_attach_impl);
		    err < 0)
			return err;
	}
	return instantiate_bpf_link_handler_at(id, *link,
					       handle_nv_attach_impl);
}

void bpf_attach_ctx::register_attach_impl(
	std::initializer_list<int> &&attach_types,
	std::unique_ptr<attach::base_attach_impl> &&impl,
	private_data_factory private_data_creator)
{
	impl->register_custom_helpers([&](unsigned int idx, const char *name,
					  bpftime_helper_fn func) -> int {
		SPDLOG_INFO("Register attach-impl defined helper {}, index {}",
			    name, idx);
		helpers[idx] = { .index = idx, .name = name, .fn = func };
		return 0;
	});
	auto *impl_ptr = impl.get();
	attach_impl_holders.emplace_back(std::move(impl));
	for (int type : attach_types)
		attach_impls[type] = { impl_ptr, private_data_creator };
}

int bpf_attach_ctx::instantiate_prog_handler_at(int id,
						const bpf_prog_handler &handler,
						const runtime_config &config)
{
	auto prog = std::make_unique<bpftime_prog>(
		handler.insns.data(), handler.insns.size(), handler.name);
	prog->set_prog_fd(id);
	// Attach-impl-defined helpers (e.g. the CUDA/GPU helper group) must be
	// registered into the prog before it is loaded:
	// bpftime_prog_load now rejects programs calling helpers that the VM
	// has not seen, so the load must see the full helper set.
	for (const auto &[idx, helper] : helpers)
		prog->bpftime_prog_register_raw_helper(helper);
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
	auto *attach_impl =
		get_attach_impl_by_attach_type(attach_type).value_or(nullptr);
	if (!attach_impl) {
		SPDLOG_ERROR("Attach type {} is not registered", attach_type);
		return -ENOTSUP;
	}
	auto *prog = find_instantiated_prog(handler.prog_id);
	if (!prog) {
		SPDLOG_ERROR("Program handler {} is not instantiated",
			     handler.prog_id);
		return -ENOENT;
	}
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
				return prog->bpftime_prog_exec(mem, mem_size,
							       ret);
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
	instantiated_attach_links[id] = { attach_id, attach_impl };
	return 0;
}

int bpf_attach_ctx::instantiate_perf_event_handler_at(
	int id, const bpf_perf_event_handler &perf_handler,
	const handler_manager *manager)
{
	using enum bpf_event_type;
	const auto type = static_cast<bpf_event_type>(perf_handler.type);
	if (type == PERF_TYPE_SOFTWARE)
		return 0;
	auto it = attach_impls.find(perf_handler.type);
	if (it == attach_impls.end()) {
		SPDLOG_ERROR("Attach type {} is not registered",
			     perf_handler.type);
		return -ENOENT;
	}

	// Space for the module name, ':', 20 decimal offset digits and NUL.
	std::array<char, BPFTIME_MODULE_NAME_LEN + 21> buf{};
	const char *arg = buf.data();
	int slot = -1;
	const auto &data = perf_handler.data;
	if (type == BPF_TYPE_UPROBE_OVERRIDE || type == BPF_TYPE_UPROBE ||
	    type == BPF_TYPE_URETPROBE || type == BPF_TYPE_UREPLACE) {
		auto *u = std::get_if<uprobe_perf_event_data>(&data);
		if (!u)
			return -EINVAL;
		auto len = strnlen(u->_module_name, sizeof(u->_module_name));
		if (len == sizeof(u->_module_name))
			return -EINVAL;
		std::memcpy(buf.data(), u->_module_name, len);
		buf[len] = ':';
		std::to_chars(buf.data() + len + 1, buf.data() + buf.size(),
			      u->offset);
	} else if (type == PERF_TYPE_TRACEPOINT) {
		auto *tp = std::get_if<tracepoint_perf_event_data>(&data);
		if (!tp)
			return -EINVAL;
		std::to_chars(buf.data(), buf.data() + buf.size(),
			      tp->tracepoint_id);
	} else if (type == BPF_TYPE_KPROBE || type == BPF_TYPE_KRETPROBE) {
		auto *kp = std::get_if<kprobe_perf_event_data>(&data);
		if (!kp)
			return -EINVAL;
		arg = kp->func_name;
		slot = kp->long_name_idx;
	} else {
		auto *cd = std::get_if<custom_perf_event_data>(&data);
		if (!cd)
			return -EINVAL;
		arg = cd->attach_argument;
		slot = cd->long_name_idx;
	}
	// Inline names live in the handler; long names resolve via the pool.
	if (slot >= 0)
		arg = manager->get_long_name(slot);
	if (!arg)
		return -ENOENT;
	int err = 0;
	auto &[impl, create] = it->second;
	auto priv_data = create(arg, err);
	if (err < 0) {
		if (err != -ENOENT)
			SPDLOG_ERROR(
				"Unable to parse private data of perf handler {} (type {}): {}",
				id, perf_handler.type, err);
		return err;
	}
	instantiated_perf_events[id] = { std::move(priv_data),
					 perf_handler.type };
	return 0;
}

int bpf_attach_ctx::destroy_instantiated_attach_link(int link_id)
{
	std::lock_guard<std::mutex> lock(ctx_mutex);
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
}

int bpf_attach_ctx::instantiate_progs_from_handlers(const runtime_config &config)
{
	auto *manager = shm_holder.global_shared_memory.get_manager();
	if (!manager)
		return -1;
	for (int i = 0; i < (int)manager->size(); i++) {
		if (!manager->is_allocated(i) || is_handler_instantiated(i))
			continue;
		const auto *prog_handler =
			std::get_if<bpf_prog_handler>(&manager->get_handler(i));
		if (prog_handler)
			(void)instantiate_prog_handler_at(i, *prog_handler,
							  config);
	}
	return 0;
}

} // namespace bpftime
