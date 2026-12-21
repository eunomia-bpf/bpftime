// SPDX-License-Identifier: MIT
#include "bpf_attach_ctx.hpp"
#include "bpftime_logger.hpp"
#include <bpftime_gpu_hooks.hpp>
#include <bpftime_shm_internal.hpp>
#include <handler/handler_manager.hpp>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <new>
#include <utility>
#include <variant>
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
#include "rocm_attach_private_data.hpp"
#include <linux/bpf.h>
#endif

namespace bpftime
{
int bpf_attach_ctx::add_backend(std::span<const int> types,
				Backend backend) noexcept
{
	std::lock_guard lock(ctx_mutex);
	for (size_t i = 0; i < backend_count; ++i)
		if (backend.self && backends[i].self == backend.self)
			return -EEXIST;
	if (backend_count == backends.size()) {
		for (int type : types)
			if (backend_for(type))
				return -EEXIST;
		return -ENOMEM;
	}
	auto &slot = backends[backend_count];
	slot = std::move(backend);
	if (slot.impl)
		slot.self = &slot;
	int err = bpftime_rs_attach_publish(&registry, types.data(),
					    types.size(), backend_count);
	if (err < 0) {
		slot = {};
		return err;
	}
	++backend_count;
	return 0;
}

bpf_attach_ctx::Backend *bpf_attach_ctx::backend_for(int type)
{
	int slot = bpftime_rs_attach_lookup(&registry, type);
	return slot < 0 ? nullptr : &backends[slot];
}

std::optional<bpf_attach_ctx::Impl *>
bpf_attach_ctx::get_attach_impl_by_attach_type(int type)
{
	auto *backend = backend_for(type);
	if (!backend || !backend->impl)
		return {};
	return backend->impl.get();
}

int bpf_attach_ctx::register_ops(std::span<const int> types,
				 const bpftime_attach_ops &ops,
				 void *self) noexcept
{
	if (types.empty() || !ops.create_attach_with_ebpf_callback ||
	    !ops.detach_by_id || !ops.parse_private_data ||
	    !ops.free_private_data)
		return -EINVAL;
	if (ops.runs_in_signal_context)
		return -ENOTSUP;
	return add_backend(types, Backend{ ops, self, {}, {} });
}

int bpf_attach_ctx::register_attach_impl(std::initializer_list<int> &&types,
					 std::unique_ptr<Impl> &&impl,
					 private_data_factory factory)
{
	if (!impl || !types.size() || !factory)
		return -EINVAL;
	Backend backend{ {}, nullptr, std::move(impl), std::move(factory) };
	auto &ops = backend.ops;
	using Data = attach::attach_private_data;
	ops.create_attach_with_ebpf_callback = [](void *self,
						  bpftime_attach_run_fn run,
						  void *ctx, const void *data,
						  int type) {
		auto &impl = static_cast<Backend *>(self)->impl;
		auto cb = [run, ctx](void *mem, size_t size, uint64_t *ret) {
			return run(ctx, mem, size, ret);
		};
		return impl->create_attach_with_ebpf_callback(
			cb, *static_cast<const Data *>(data), type);
	};
	ops.detach_by_id = [](void *self, int id) {
		return static_cast<Backend *>(self)->impl->detach_by_id(id);
	};
	ops.parse_private_data = [](void *self, const char *arg, void **out) {
		int err = 0;
		auto data = static_cast<Backend *>(self)->factory(arg, err);
		if (err < 0 || !data)
			return err < 0 ? err : -EINVAL;
		*out = data.release();
		return 0;
	};
	ops.free_private_data = [](void *data) {
		delete static_cast<Data *>(data);
	};
	ops.is_module_mapped = [](void *self, const char *module) {
		return static_cast<Backend *>(self)->impl->is_module_mapped(
			module);
	};
	ops.runs_in_signal_context = backend.impl->runs_in_signal_context();
	return add_backend(types, std::move(backend));
}

int bpf_attach_ctx::Link::run(void *ctx, void *mem, size_t size,
			      uint64_t *ret) noexcept
{
	auto *link = static_cast<const Link *>(ctx);
	return link->prog->exec_with_link(mem, size, ret, link);
}

int bpf_attach_ctx::Link::run_signal(void *ctx, void *mem, size_t size,
				     uint64_t *ret) noexcept
{
	auto *signal = attach::current_signal_callback;
	if (!signal)
		return -EINVAL;
	auto *link = static_cast<const Link *>(ctx);
	auto saved = std::exchange(signal->cookie, link->cookie);
	int rc = run(ctx, mem, size, ret);
	signal->cookie = saved;
	return rc;
}

using K = AttachKind;
using Prog = bpftime_prog;

int load_prog_and_helpers(Prog *p, const runtime_config &c)
{
	using G = bpftime_helper_group;
	if (c.enable_kernel_helper_group)
		G::get_kernel_utils_helper_group().add_helper_group_to_prog(p);
	if (c.enable_ufunc_helper_group)
		G::get_ufunc_helper_group().add_helper_group_to_prog(p);
	if (c.enable_shm_maps_helper_group)
		G::get_shm_maps_helper_group().add_helper_group_to_prog(p);
	return p->bpftime_prog_load(c.jit_enabled);
}

bpf_attach_ctx::bpf_attach_ctx()
{
	gpu_attach_state = bpftime_gpu_create_attach_state();
	if (gpu_attach_state)
		bpftime_gpu_start_watcher(gpu_attach_state);
}

bpf_attach_ctx::~bpf_attach_ctx()
{
	run(K::Close);
}

void *bpf_attach_ctx::get_gpu_comm_shared_mem_ptr() const
{
	return gpu_attach_state ?
		       bpftime_gpu_comm_shared_mem(gpu_attach_state) :
		       nullptr;
}

Prog *bpf_attach_ctx::find_instantiated_prog(int id) const
{
	return size_t(id) < capacity && slots[id].kind == K::Program ?
		       static_cast<Prog *>(slots[id].object) :
		       nullptr;
}

int bpf_attach_ctx::init_attach_ctx_from_handlers(const runtime_config &c,
						  int *failed)
{
	return init_attach_ctx_from_handlers(
		shm_holder.global_shared_memory.get_manager(), c, failed);
}

int bpf_attach_ctx::init_attach_ctx_from_handlers(const handler_manager *m,
						  const runtime_config &c,
						  int *failed)
{
	int rc = m ? run(K::Init, &c, m) : -1;
	if (failed)
		*failed = std::max(0, rc);
	return std::min(0, rc);
}

int bpf_attach_ctx::attach_uninstantiated_handlers(const runtime_config &c)
{
	return run(K::Refresh, &c);
}

int bpf_attach_ctx::instantiate_progs_from_handlers(const runtime_config &c)
{
	return run(K::Programs, &c);
}

int bpf_attach_ctx::destroy_instantiated_attach_link(int id)
{
	return run(K::Detach, nullptr, nullptr, id);
}

int bpf_attach_ctx::destroy_all_attach_links()
{
	return run(K::DetachAll);
}

int bpf_attach_ctx::destroy_all()
{
	return run(K::Reset);
}

#ifdef BPFTIME_ENABLE_ROCM_ATTACH
static int prepare_rocm(attach::rocm_attach_private_data &data, Prog &prog)
{
	using enum bpf_map_type;
	auto &shm = shm_holder.global_shared_memory;
	auto &maps = data.maps;
	maps.clear();
	data.instructions = prog.get_insns();
	auto &code = data.instructions;
	for (size_t pc = 0; pc < code.size(); ++pc) {
		auto i = code[pc];
		if (i.code != EBPF_OP_LDDW)
			continue;
		++pc;
		int fd = i.imm;
		if (i.src_reg != 1 ||
		    std::ranges::find(maps, fd,
				      &attach::rocm_map_binding::fd) !=
			    maps.end())
			continue;
		auto *m = shm.find_handler<bpf_map_handler>(fd);
		if (!m || m->get_key_size() != 4 ||
		    (m->attr.flags & (BPF_F_RDONLY_PROG | BPF_F_WRONLY_PROG)))
			return -ENOTSUP;
		bool hash = m->type == BPF_MAP_TYPE_HASH;
		if (hash ? (m->attr.flags & BPF_F_NO_PREALLOC) :
			   m->type != BPF_MAP_TYPE_ARRAY)
			return -ENOTSUP;
		auto bind = [&](auto map) {
			using Map = decltype(*map);
			if (!map)
				return false;
			auto &b = maps.emplace_back();
			b.fd = fd;
			int size = m->attr.value_size, n = m->attr.max_ents;
			b.info = { true, 4, size, n, int(m->type), map.get() };
			std::tie(b.segment_base, b.segment_size) =
				shm.mapped_region();
			b.invoke = [map](unsigned op, uint32_t k, const void *v,
					 uint64_t f) -> uint64_t {
				if (op == 1)
					return uintptr_t(map->elem_lookup(&k));
				long rc;
				if (op == 2)
					rc = map->elem_update(&k, v, f, false);
				else if constexpr (std::is_same_v<
							   Map, hash_map_impl &>)
					rc = map->elem_delete(&k, false);
				else
					rc = map->elem_delete(&k);
				return rc == -1 ? -long(errno ? errno : EIO) :
						  rc;
			};
			return true;
		};
		if (!(hash ? bind(shm.retain_hash_map(fd)) :
			     bind(shm.retain_array_map(fd))))
			return -ENOENT;
	}
	return 0;
}
#endif

struct bpf_attach_ctx::Pass {
	bpf_attach_ctx &ctx;
	const handler_manager *m;
	const runtime_config *cfg;
	std::unique_lock<std::mutex> &lock;
	std::optional<shm_lifecycle_lock> guard{};
	std::optional<std::string_view> missed{};
	char errors[sizeof(LogRecord::data)];
	size_t used{};

	static int load(void *p, int id, AttachSlot *out)
	{
		auto &s = *static_cast<Pass *>(p);
		auto *h = std::get_if<bpf_prog_handler>(&(*s.m)[id]);
		if (!h)
			return -ENOENT;
		auto &code = h->insns;
		auto prog = std::make_unique<Prog>(code.data(), code.size(),
						   h->name);
		prog->set_prog_fd(id);
		auto reg = [](void *ptr, unsigned i, const char *n,
			      bpftime_attach_helper_fn fn) noexcept {
			if (!n || !fn)
				return -EINVAL;
			auto *p = static_cast<Prog *>(ptr);
			return p->bpftime_prog_register_raw_helper(
				{ i, n, fn });
		};
		auto legacy = [&](auto i, auto n, auto fn) {
			return prog->bpftime_prog_register_raw_helper(
				{ i, n, fn });
		};
		for (size_t i = 0; i < s.ctx.backend_count; ++i) {
			auto &b = s.ctx.backends[i];
			if (b.impl)
				b.impl->register_custom_helpers(legacy);
			else if (auto add = b.ops.register_custom_helpers) {
				if (int rc = add(b.self, reg, prog.get());
				    rc < 0)
					return rc;
			}
		}
		if (int rc = load_prog_and_helpers(prog.get(), *s.cfg); rc < 0)
			return rc;
		out->device = prog->is_cuda() || prog->is_rocm();
		out->object = prog.release();
		return 0;
	}

	const char *name(int idx, const auto &buf) const
	{
		auto *str = idx < 0 ? buf : m->get_long_name(idx);
		auto n = idx < 0 ? sizeof(buf) : BPFTIME_LONG_NAME_LEN;
		return str && memchr(str, 0, n) ? str : nullptr;
	}

	static bool mapped(void *p, int fd, bool ready)
	{
		auto &s = *static_cast<Pass *>(p);
		if (!s.m->is_allocated(fd))
			return false;
		auto *e = std::get_if<bpf_perf_event_handler>(&(*s.m)[fd]);
		auto *u = std::get_if<uprobe_perf_event_data>(e ? &e->data :
								  nullptr);
		if (!u)
			return false;
		if (ready)
			return true;
		auto *b = s.ctx.backend_for(e->type);
		auto *name = s.name(u->long_name_idx, u->_module_name);
		if (!name)
			return false;
		if (!b || !b->ops.is_module_mapped ||
		    (s.missed != name &&
		     b->ops.is_module_mapped(b->self, name)))
			return true;
		s.missed = name;
		return false;
	}

	static int parse(void *p, int id, AttachSlot *out)
	{
		auto &s = *static_cast<Pass *>(p);
		auto *e = std::get_if<bpf_perf_event_handler>(&(*s.m)[id]);
		auto *b = e ? s.ctx.backend_for(e->type) : nullptr;
		if (!b)
			return -ENOENT;
		char buf[BPFTIME_LONG_NAME_LEN + 21]{};
		const char *arg = buf;
		auto *d = &e->data;
		using spdlog::fmt_lib::format_to_n;
		if (auto *u = std::get_if<uprobe_perf_event_data>(d)) {
			auto *mod = s.name(u->long_name_idx, u->_module_name);
			if (!mod)
				return -ENOENT;
			format_to_n(buf, sizeof(buf) - 1, "{}:{}", mod,
				    u->offset);
		} else if (auto *t = std::get_if<tracepoint_perf_event_data>(d))
			format_to_n(buf, sizeof(buf) - 1, "{}",
				    t->tracepoint_id);
		else if (auto *k = std::get_if<kprobe_perf_event_data>(d))
			arg = s.name(k->long_name_idx, k->func_name);
		else if (auto *c = std::get_if<custom_perf_event_data>(d))
			arg = s.name(c->long_name_idx, c->attach_argument);
		else
			return -EINVAL;
		out->object = nullptr;
		out->backend = b;
		out->signal = b->ops.runs_in_signal_context;
		out->value = e->type;
		return arg ? b->ops.parse_private_data(b->self, arg,
						       &out->object) :
			     -ENOENT;
	}

	static int arm(void *p, int id, void *program, AttachSlot *slot)
	{
		auto &s = *static_cast<Pass *>(p);
		auto *h = std::get_if<bpf_link_handler>(&(*s.m)[id]);
		if (!h)
			return -ENOENT;
		auto *prog = static_cast<Prog *>(program);
		auto *b = static_cast<Backend *>(slot->backend);
		auto *data = std::exchange(slot->object, nullptr);
		int type = slot->value;
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
		if (prog->is_rocm()) {
			using Data = attach::attach_private_data;
			using R = attach::rocm_attach_private_data;
			auto *d = b->impl ? dynamic_cast<R *>(
						    static_cast<Data *>(data)) :
					    nullptr;
			if (!d)
				return -EINVAL;
			if (int rc = prepare_rocm(*d, *prog); rc < 0)
				return rc;
			auto noop = [](void *, void *, size_t,
				       uint64_t *) noexcept { return 0; };
			slot->value = b->ops.create_attach_with_ebpf_callback(
				b->self, noop, nullptr, data, type);
			return slot->value;
		}
#elif defined(BPFTIME_ENABLE_CUDA_ATTACH)
		if (prog->is_cuda()) {
			auto *gpu = s.ctx.gpu_attach_state;
			if (!gpu || !b->impl)
				return -ENODEV;
			auto &code = prog->get_insns();
			int rc = bpftime_gpu_instantiate_link(
				gpu, data, b->impl.get(), code.data(),
				code.size(), prog->prog_name(), type,
				&slot->value);
			return rc < 0 ? rc : slot->value;
		}
		if (b->impl && bpftime_gpu_is_nv_attach_private_data(data))
			return -1;
#endif
		// Stable through callback quiescence, even if slots grow.
		std::unique_ptr<Link> link(
			new (std::nothrow) Link{ b, prog, h->attach_cookie });
		if (!link)
			return -ENOMEM;
		auto run = slot->signal ? Link::run_signal : Link::run;
		slot->value = b->ops.create_attach_with_ebpf_callback(
			b->self, run, link.get(), data, type);
		if (slot->value >= 0)
			slot->object = link.release();
		return slot->value;
	}
};

int bpf_attach_ctx::run(K action, const runtime_config *cfg,
			const handler_manager *m, int fd)
{
	std::unique_lock lock(ctx_mutex, std::defer_lock);
	if (action == K::Refresh) {
		if (!lock.try_lock())
			return 0;
	} else
		lock.lock();
	auto &shm = shm_holder.global_shared_memory;
	if (cfg && !m && !(m = shm.get_manager()))
		return action == K::Refresh ? 0 : -1;
	if (m && m->size() > capacity) {
		decltype(slots) fresh(new (std::nothrow)
					      AttachSlot[m->size()]{});
		if (!fresh)
			return -ENOMEM;
		std::copy_n(slots.get(), capacity, fresh.get());
		slots = std::move(fresh);
		capacity = m->size();
	}
	Pass pass{ *this, m, cfg, lock };
	auto seq = m && action != K::Programs ? shm.read_epoch_seq() : 0;
	AttachOps ops{ &pass, action, fd, seq,
		       seq == BPFTIME_EPOCH_SEQ_MISSING };
	if (action == K::Init && ops.missing)
		BPFTIME_LOG_WARN(
			"bpftime: shm epoch state missing; session tracking is disabled");
#if defined(BPFTIME_ENABLE_CUDA_ATTACH) || defined(BPFTIME_ENABLE_ROCM_ATTACH)
	ops.gpu = true;
#endif
	ops.next = [](void *p, int id) {
		return static_cast<Pass *>(p)->m->next_live(id);
	};
	ops.node = [](void *p, int id) -> AttachNode {
		auto &h = (*static_cast<Pass *>(p)->m)[id];
		if (auto *l = std::get_if<bpf_link_handler>(&h))
			return { K::Link, l->prog_id, l->attach_target_id };
		if (std::get_if<bpf_prog_handler>(&h))
			return { K::Program };
		auto *e = std::get_if<bpf_perf_event_handler>(&h);
		bool event =
			e && e->type != int(bpf_event_type::PERF_TYPE_SOFTWARE);
		return { event ? K::Event : K::Empty };
	};
	ops.lock = [](void *p, uint64_t seen) {
		auto &guard = static_cast<Pass *>(p)->guard;
		if (!guard.emplace(get_global_shm_name(), true).owns_lock())
			return false;
		auto now = shm_holder.global_shared_memory.read_epoch_seq();
		return now == BPFTIME_EPOCH_SEQ_MISSING || now == seen;
	};
	ops.mapped = Pass::mapped;
	ops.load = Pass::load;
	ops.parse = Pass::parse;
	ops.prepare = [](void *p) {
		return static_cast<Prog *>(p)->prepare_for_signal_execution();
	};
	ops.arm = Pass::arm;
	ops.detach = [](AttachSlot s) {
		auto *b = static_cast<Backend *>(s.backend);
		if (b->impl && s.object && current_link() == s.object)
			return -EBUSY;
		int rc = b->ops.detach_by_id(b->self, s.value);
		if (rc < 0)
			BPFTIME_LOG_ERROR("Unable to destroy attach link {}: {}",
					  s.value, rc);
		return rc;
	};
	ops.release = [](AttachSlot s) {
		if (s.kind == K::Link)
			delete static_cast<Link *>(s.object);
		else if (s.kind == K::Program)
			delete static_cast<Prog *>(s.object);
		else if (s.object)
			static_cast<Backend *>(s.backend)->ops.free_private_data(
				s.object);
	};
	ops.close = [](void *p) {
		auto &pass = *static_cast<Pass *>(p);
		pass.lock.unlock(); // Backends may wait for callbacks to
				    // finish.
		auto &ctx = pass.ctx;
		if (ctx.gpu_attach_state)
			bpftime_gpu_stop_watcher(ctx.gpu_attach_state);
		for (auto &b :
		     std::span(ctx.backends).first(ctx.backend_count)) {
			b.impl.reset();
			if (b.ops.destroy)
				b.ops.destroy(b.self);
		}
		if (ctx.gpu_attach_state)
			bpftime_gpu_destroy_attach_state(ctx.gpu_attach_state);
	};
	ops.warn = [](void *p, int id, int rc) {
		auto &s = *static_cast<Pass *>(p);
		if (s.used < sizeof(s.errors))
			s.used = spdlog::fmt_lib::format_to_n(
					 s.errors + s.used, sizeof(s.errors) - s.used,
					 "{}{} ({})", s.used ? ", " : "", id, rc)
					 .out - s.errors;
	};
	int rc = bpftime_rs_attach(&ops, slots.get(), capacity, &epoch);
	if (rc > 0)
		BPFTIME_LOG_WARN(
			"bpftime: {} handler(s) could not be instantiated: {}",
			rc, std::string_view(pass.errors, pass.used));
	return rc;
}

extern "C" {
bpf_attach_ctx *bpftime_ctx_create() noexcept
{
	alignas(bpf_attach_ctx) static unsigned char
		storage[sizeof(bpf_attach_ctx)];
	return new (storage) bpf_attach_ctx;
}

void bpftime_ctx_destroy(bpf_attach_ctx *ctx) noexcept
{
	ctx->~bpf_attach_ctx();
}

attach::base_attach_impl *
bpftime_ctx_register(bpf_attach_ctx *ctx,
		     const attach::attach_factory *factory) noexcept
{
	if (!ctx || !factory)
		return nullptr;
	auto *impl = factory->create(
		bpftime_get_runtime_config().enable_frida_fuzzy_backtracer);
	if (!impl)
		return nullptr;
	int rc = ctx->register_attach_impl(
		std::initializer_list<int>(factory->types),
		std::unique_ptr<attach::base_attach_impl>(impl),
		[factory](std::string_view spec, int &err) {
			std::unique_ptr<attach::attach_private_data> p(
				factory->data());
			err = p ? p->initialize_from_string(spec) : -ENOMEM;
			return err < 0 ? nullptr : std::move(p);
		});
	return rc < 0 ? nullptr : impl;
}

int bpftime_ctx_attach(bpf_attach_ctx *ctx, bool late) noexcept
{
	if (!ctx)
		return -EINVAL;
	attach::attach_callback_suppression_scope suppress;
	const auto &cfg = bpftime_get_runtime_config();
	if (late)
		return ctx->attach_uninstantiated_handlers(cfg);
	bpftime_set_probe_read_window_config(cfg);
	return ctx->init_attach_ctx_from_handlers(cfg);
}

int bpftime_ctx_detach(bpf_attach_ctx *ctx) noexcept
{
	if (!ctx)
		return -EINVAL;
	attach::attach_callback_suppression_scope suppress;
	int rc = ctx->destroy_all_attach_links();
	if (!rc)
		rc = ctx->destroy_all();
	return rc;
}
}
} // namespace bpftime

bpftime_attach_ctx *bpftime_attach_ctx_create(void) noexcept
{
	return new (std::nothrow) bpftime_attach_ctx;
}

int bpftime_attach_ctx_destroy(bpftime_attach_ctx *ctx) noexcept
{
	if (!ctx)
		return 0;
	if (int err = ctx->destroy_all(); err < 0)
		return err;
	delete ctx;
	return 0;
}

int bpftime_attach_ctx_register_ops(bpftime_attach_ctx *ctx, const int *types,
				    size_t count, const bpftime_attach_ops *ops,
				    void *self) noexcept
{
	if (!ctx || !types || !ops)
		return -EINVAL;
	if (count > std::extent_v<decltype(AttachRegistry::types)>)
		return -ENOMEM;
	return ctx->register_ops({ types, count }, *ops, self);
}

int bpftime_attach_ctx_init_from_handlers(bpftime_attach_ctx *ctx,
					  int *failed_count) noexcept
{
	if (!ctx || !bpftime_global_shm_is_initialized()) {
		if (failed_count)
			*failed_count = 0;
		return ctx ? -ENOENT : -EINVAL;
	}
	return ctx->init_attach_ctx_from_handlers(
		bpftime::bpftime_get_runtime_config(), failed_count);
}

int bpftime_attach_ctx_attach_uninstantiated(bpftime_attach_ctx *ctx) noexcept
{
	if (!ctx || !bpftime_global_shm_is_initialized())
		return ctx ? -ENOENT : -EINVAL;
	return ctx->attach_uninstantiated_handlers(
		bpftime::bpftime_get_runtime_config());
}

int bpftime_attach_ctx_detach_all(bpftime_attach_ctx *ctx) noexcept
{
	return ctx ? ctx->destroy_all_attach_links() : -EINVAL;
}

int bpftime_attach_ctx_destroy_all(bpftime_attach_ctx *ctx) noexcept
{
	return ctx ? ctx->destroy_all() : -EINVAL;
}
