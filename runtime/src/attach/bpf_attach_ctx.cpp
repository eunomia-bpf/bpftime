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
#include <iterator>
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
	std::unique_lock lock(ctx_mutex, std::try_to_lock);
	if (!lock.owns_lock())
		return -EBUSY;
	auto seq = shm_holder.global_shared_memory.read_epoch_seq();
	if (seq == BPFTIME_EPOCH_SEQ_MISSING) {
		SPDLOG_WARN(
			"bpftime: shm epoch state missing; session tracking is disabled");
		seq = 0;
	}
	// Detect shm session switch and rebind.
	if (seq != last_epoch_seq_seen) {
		destroy_all_attach_links_unlocked();
		reset_instantiated_state_unlocked();
		last_epoch_seq_seen = seq;
	}
	// Keep the first error per id, allocating only on failure.
	std::vector<std::pair<int, int>> failures;
	auto run_pass = [&](bool gpu_pass) {
		for (int i = manager->next_live(); i >= 0;
		     i = manager->next_live(i + 1)) {
			int err = instantiate(manager, i, 0, config, gpu_pass);
			if (err >= 0)
				continue;
			auto same_id = [i](const auto &f) {
				return f.first == i;
			};
			if (!gpu_pass || std::none_of(failures.begin(),
						      failures.end(), same_id))
				failures.emplace_back(i, err);
		}
	};
	run_pass(false);
#if defined(BPFTIME_ENABLE_CUDA_ATTACH) || defined(BPFTIME_ENABLE_ROCM_ATTACH)
	// GPU links need map_basic_info from the first pass.
	run_pass(true);
#endif
	// A dependency or a later pass may have recovered a failed handler.
	std::erase_if(failures,
		      [&](const auto &f) { return instantiated(f.first); });
	if (!failures.empty()) {
		spdlog::memory_buf_t detail;
		for (auto [id, err] : failures)
			spdlog::fmt_lib::format_to(std::back_inserter(detail),
						   "{}{} ({})",
						   detail.size() ? ", " : "",
						   id, err);
		SPDLOG_WARN(
			"bpftime: {} handler(s) could not be instantiated: {}",
			failures.size(),
			std::string_view(detail.data(), detail.size()));
		if (failed_count)
			*failed_count = static_cast<int>(failures.size());
	}
	return 0;
}

int bpf_attach_ctx::attach_uninstantiated_handlers(const runtime_config &config)
{
	std::unique_lock lock(ctx_mutex, std::try_to_lock);
	if (!lock.owns_lock())
		return 0;
	auto &shm = shm_holder.global_shared_memory;
	auto *manager = shm.get_manager();
	if (!manager)
		return 0;
	auto epoch_ok = [&]() noexcept {
		const auto s = shm.read_epoch_seq();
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
	for (int i = manager->next_live(); i >= 0;
	     i = manager->next_live(i + 1)) {
		if (instantiated(i))
			continue;
		auto *link =
			std::get_if<bpf_link_handler>(&manager->get_handler(i));
		if (!link || !manager->is_allocated(link->attach_target_id))
			continue;
		auto *event = std::get_if<bpf_perf_event_handler>(
			&manager->get_handler(link->attach_target_id));
		auto *uprobe = std::get_if<uprobe_perf_event_data>(
			event ? &event->data : nullptr);
		if (!uprobe)
			continue;
		if (!instantiated(link->attach_target_id)) {
			auto *impl = get_attach_impl_by_attach_type(event->type)
					     .value_or(nullptr);
			const char *module = manager->module_name(*uprobe);
			if (!module)
				continue;
			if (impl && (last_missed == module ||
				     !impl->is_module_mapped(module))) {
				last_missed = module;
				continue;
			}
		}
		if (!shm_lock) {
			shm_lock.emplace(get_global_shm_name(), true);
			if (!shm_lock->owns_lock() || !epoch_ok())
				return 0;
		}
		(void)instantiate(manager, i, 0, config, false);
	}
	return 0;
}

bpf_attach_ctx::~bpf_attach_ctx()
{
	if (gpu_attach_state) {
		// Stop the watcher before destroying its mailbox.
		bpftime_gpu_stop_watcher(gpu_attach_state);
		bpftime_gpu_destroy_attach_state(gpu_attach_state);
	}
}

void *bpf_attach_ctx::get_gpu_comm_shared_mem_ptr() const
{
	return gpu_attach_state ?
		       bpftime_gpu_comm_shared_mem(gpu_attach_state) :
		       nullptr;
}

// Weak CPU-only hooks return null. The NVIDIA backend owns the mailbox.
bpf_attach_ctx::bpf_attach_ctx()
{
	gpu_attach_state = bpftime_gpu_create_attach_state();
	if (gpu_attach_state)
		bpftime_gpu_start_watcher(gpu_attach_state);
}

bpftime_prog *bpf_attach_ctx::find_instantiated_prog(int handler_id) const
{
	auto program = programs.find(handler_id);
	return program == programs.end() ? nullptr : program->second.get();
}

int bpf_attach_ctx::instantiate(const handler_manager *manager, int id,
				int depth, const runtime_config &config,
				bool gpu_pass)
{
	if (instantiated(id))
		return 0;
	if (depth >= 16) {
		SPDLOG_CRITICAL("Loop detected when instantiating handler {}",
				id);
		return -1;
	}
	const auto &handler = manager->get_handler(id);
	if (auto *prog = std::get_if<bpf_prog_handler>(&handler))
		return load_program(id, *prog, config);
	if (auto *event = std::get_if<bpf_perf_event_handler>(&handler))
		return prepare_event(id, *event, manager);
	auto *link = std::get_if<bpf_link_handler>(&handler);
	if (!link)
		return 0;

	// A link needs its program first, then its attach target.
	for (int dep : { link->prog_id, link->attach_target_id }) {
		if (int err = instantiate(manager, dep, depth + 1, config,
					  gpu_pass);
		    err < 0)
			return err;
	}
	return attach_link(id, *link, gpu_pass);
}

void bpf_attach_ctx::register_attach_impl(
	std::initializer_list<int> &&attach_types, std::unique_ptr<Impl> &&impl,
	private_data_factory private_data_creator)
{
	impl->register_custom_helpers([&](unsigned int idx, const char *name,
					  bpftime_helper_fn func) -> int {
		helpers[idx] = { .index = idx, .name = name, .fn = func };
		return 0;
	});
	auto *impl_ptr = impl.get();
	attach_impl_holders.emplace_back(std::move(impl));
	for (int type : attach_types)
		attach_impls[type] = { impl_ptr, private_data_creator };
}

int bpf_attach_ctx::load_program(int id, const bpf_prog_handler &handler,
				 const runtime_config &config)
{
	auto prog = std::make_unique<bpftime_prog>(
		handler.insns.data(), handler.insns.size(), handler.name);
	prog->set_prog_fd(id);
	// Load rejects unknown helpers, so register backend helpers first.
	for (const auto &[idx, helper] : helpers)
		prog->bpftime_prog_register_raw_helper(helper);
	if (int err = load_prog_and_helpers(prog.get(), config); err < 0)
		return err;
	programs[id] = std::move(prog);
	return 0;
}

#ifdef BPFTIME_ENABLE_ROCM_ATTACH
static bool bind_rocm_map(attach::rocm_map_binding &binding, auto map)
{
	if (!map)
		return false;
	binding.info.extra_buffer = map.get();
	binding.invoke = [map = std::move(map)](unsigned op, uint32_t key,
						const void *value,
						uint64_t flags) -> uint64_t {
		if (op == 1)
			return reinterpret_cast<uint64_t>(
				map->elem_lookup(&key));
		// A probe must not wait on a CPU map writer.
		long rc;
		if (op == 2)
			rc = map->elem_update(&key, value, flags, false);
		else if constexpr (requires { map->elem_delete(&key, false); })
			rc = map->elem_delete(&key, false);
		else
			rc = map->elem_delete(&key);
		return rc == -1 ? -int64_t(errno ? errno : EIO) : rc;
	};
	return true;
}
#endif

int bpf_attach_ctx::attach_link(int id, const bpf_link_handler &handler,
				[[maybe_unused]] bool gpu_pass)
{
	auto it = events.find(handler.attach_target_id);
	if (it == events.end())
		return -ENOENT;
	auto &[priv_data, attach_type] = it->second;
	auto *impl =
		get_attach_impl_by_attach_type(attach_type).value_or(nullptr);
	if (!impl)
		return -ENOTSUP;
	auto *prog = find_instantiated_prog(handler.prog_id);
	if (!prog)
		return -ENOENT;
	int attach_id = 0;
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
	if (prog->is_rocm()) {
		if (!gpu_pass)
			return 0;
		auto *data = dynamic_cast<attach::rocm_attach_private_data *>(
			priv_data.get());
		if (!data)
			return -EINVAL;
		using enum bpf_map_type;
		data->instructions = prog->get_insns();
		data->maps.clear();
		for (size_t pc = 0; pc < data->instructions.size(); ++pc) {
			const auto &insn = data->instructions[pc];
			if (insn.code != EBPF_OP_LDDW)
				continue;
			++pc;
			const int fd = insn.imm;
			if (insn.src_reg != 1 ||
			    std::ranges::find(data->maps, fd,
					      &attach::rocm_map_binding::fd) !=
				    data->maps.end())
				continue;
			auto &shm = shm_holder.global_shared_memory;
			auto *mgr = shm.get_manager();
			auto *map = std::get_if<bpf_map_handler>(
				mgr ? &mgr->get_handler(fd) : nullptr);
			if (!map || map->get_key_size() != sizeof(uint32_t) ||
			    (map->attr.flags &
			     (BPF_F_RDONLY_PROG | BPF_F_WRONLY_PROG)))
				return -ENOTSUP;
			const bool hash = map->type == BPF_MAP_TYPE_HASH;
			if ((!hash && map->type != BPF_MAP_TYPE_ARRAY) ||
			    (hash && (map->attr.flags & BPF_F_NO_PREALLOC)))
				return -ENOTSUP;
			attach::rocm_map_binding binding{};
			binding.fd = fd;
			binding.info.enabled = true;
			binding.info.key_size = map->get_key_size();
			binding.info.value_size = map->get_value_size();
			binding.info.max_entries = map->get_max_entries();
			binding.info.map_type = (int)map->type;
			std::tie(binding.segment_base, binding.segment_size) =
				shm.mapped_region();
			const bool retained =
				hash ? bind_rocm_map(binding,
						     shm.retain_hash_map(fd)) :
				       bind_rocm_map(binding,
						     shm.retain_array_map(fd));
			if (!retained)
				return -ENOENT;
			data->maps.push_back(std::move(binding));
		}
		attach_id = impl->create_attach_with_ebpf_callback(
			[](void *, size_t, uint64_t *) -> int { return 0; },
			*priv_data, attach_type);
	} else
#elif defined(BPFTIME_ENABLE_CUDA_ATTACH)
	if (prog->is_cuda()) {
		if (!gpu_attach_state)
			return -ENODEV;
		if (!gpu_pass)
			return 0;
		const auto &insns = prog->get_insns();
		int rc = bpftime_gpu_instantiate_link(
			gpu_attach_state, priv_data.get(), impl, insns.data(),
			insns.size(), prog->prog_name(), attach_type,
			&attach_id);
		if (rc < 0)
			return rc;
	} else
#endif
	{
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
		if (bpftime_gpu_is_nv_attach_private_data(priv_data.get()))
			return -1;
#endif
		auto cookie = handler.attach_cookie;
		if (impl->runs_in_signal_context()) {
			if (int err = prog->prepare_for_signal_execution();
			    err < 0)
				return err;
		}
		attach_id = impl->create_attach_with_ebpf_callback(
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
	// An unrelated preloaded process may have no matching target.
	if (attach_id < 0)
		return attach_id;
	links[id] = { attach_id, impl };
	return 0;
}

int bpf_attach_ctx::prepare_event(int id, const bpf_perf_event_handler &event,
				  const handler_manager *manager)
{
	using enum bpf_event_type;
	const auto type = static_cast<bpf_event_type>(event.type);
	if (type == PERF_TYPE_SOFTWARE)
		return 0;
	auto it = attach_impls.find(event.type);
	if (it == attach_impls.end())
		return -ENOENT;

	// Space for the module name, ':', 20 decimal offset digits and NUL.
	std::array<char, BPFTIME_LONG_NAME_LEN + 21> buf{};
	const char *arg = buf.data();
	int slot = -1;
	const auto &data = event.data;
	if (type == BPF_TYPE_UPROBE_OVERRIDE || type == BPF_TYPE_UPROBE ||
	    type == BPF_TYPE_URETPROBE || type == BPF_TYPE_UREPLACE) {
		auto *u = std::get_if<uprobe_perf_event_data>(&data);
		if (!u)
			return -EINVAL;
		const char *module = manager->module_name(*u);
		if (!module)
			return -ENOENT;
		const auto cap = u->long_name_idx < 0 ? sizeof(u->_module_name) :
						       BPFTIME_LONG_NAME_LEN;
		const auto len = strnlen(module, cap);
		if (len == cap)
			return -EINVAL;
		std::memcpy(buf.data(), module, len);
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
	if (err < 0)
		return err;
	events[id] = { std::move(priv_data), event.type };
	return 0;
}

int bpf_attach_ctx::destroy_instantiated_attach_link(int link_id)
{
	std::unique_lock lock(ctx_mutex, std::try_to_lock);
	if (!lock.owns_lock())
		return -EBUSY;
	auto it = links.find(link_id);
	return it == links.end() ? -ENOENT : detach(it);
}

int bpf_attach_ctx::detach(Links::iterator link)
{
	// Only a successful backend attach enters links.
	auto [id, impl] = link->second;
	if (int err = impl->detach_by_id(id); err < 0) {
		SPDLOG_ERROR("Unable to destroy attach link {}: {}",
			     link->first, err);
		return err;
	}
	links.erase(link);
	return 0;
}

int bpf_attach_ctx::destroy_all_attach_links()
{
	std::unique_lock lock(ctx_mutex, std::try_to_lock);
	if (!lock.owns_lock())
		return -EBUSY;
	return destroy_all_attach_links_unlocked();
}

int bpf_attach_ctx::destroy_all_attach_links_unlocked()
{
	while (!links.empty()) {
		if (int err = detach(links.begin()); err < 0)
			return err;
	}
	return 0;
}

void bpf_attach_ctx::reset_instantiated_state()
{
	std::unique_lock lock(ctx_mutex, std::try_to_lock);
	if (lock.owns_lock())
		reset_instantiated_state_unlocked();
}

void bpf_attach_ctx::reset_instantiated_state_unlocked()
{
	programs.clear();
	links.clear();
	events.clear();
}

int bpf_attach_ctx::instantiate_progs_from_handlers(const runtime_config &config)
{
	auto *manager = shm_holder.global_shared_memory.get_manager();
	if (!manager)
		return -1;
	for (int i = manager->next_live(); i >= 0;
	     i = manager->next_live(i + 1)) {
		if (instantiated(i))
			continue;
		if (auto *prog = std::get_if<bpf_prog_handler>(
			    &manager->get_handler(i)))
			(void)load_program(i, *prog, config);
	}
	return 0;
}

} // namespace bpftime
