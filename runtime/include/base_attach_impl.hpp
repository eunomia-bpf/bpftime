#ifndef _BPFTIME_BASE_ATTACH_IMPL_HPP
#define _BPFTIME_BASE_ATTACH_IMPL_HPP

#include "spdlog/spdlog.h"
#include "attach_callback.h"
#include "bpftime_attach_ops.h"
#include "bpftime_runtime_rs.h"
#include <memory>
#include <cstdint>
#include <cerrno>
#include <functional>
#include <new>
#include <optional>
#include <type_traits>
#include "attach_private_data.hpp"
namespace bpftime
{
// Compile-time noexcept gate for BPF helpers invoked across uBPF/LLVM JIT
// frames (which lack DWARF .eh_frame unwind info).
class bpftime_helper_fn {
	void *raw = nullptr;

    public:
	constexpr bpftime_helper_fn() noexcept = default;
	template <typename R, typename... Args>
	constexpr bpftime_helper_fn(R (*f)(Args...) noexcept) noexcept
		: raw(reinterpret_cast<void *>(f)) {}
	template <typename R, typename... Args>
	constexpr bpftime_helper_fn(R (*f)(Args..., ...) noexcept) noexcept
		: raw(reinterpret_cast<void *>(f)) {}
	constexpr operator void *() const noexcept { return raw; }
	constexpr bool
	operator==(const bpftime_helper_fn &) const noexcept = default;
};

namespace attach
{
struct MapBasicInfo {
	bool enabled;
	int key_size;
	int value_size;
	int max_entries;
	int map_type;
	void *extra_buffer;
	uint64_t max_thread_count;
};
static_assert(std::is_trivially_destructible_v<override_return_set_callback>);

class attach_callback_scope {
    public:
	~attach_callback_scope()
	{
		if (active)
			current_thread_attach_callback_depth--;
	}
	bool entered() const
	{
		return active;
	}

    private:
	bool active = bpftime_enter_callback();
};

// A signal backend supplies already allocated callback state. Keep only a
// trivially initialized pointer in static TLS: accessing this path must not
// call __tls_get_addr or register a TLS destructor after late dlopen.
struct signal_callback_context {
	uintptr_t function_ip = 0;
	std::optional<uint64_t> cookie;
	void (*override_return)(uint64_t, uint64_t) noexcept = nullptr;
};
BPFTIME_ATTACH_TLS_IE
inline thread_local signal_callback_context *current_signal_callback = nullptr;
BPFTIME_ATTACH_TLS_IE
inline thread_local unsigned signal_handler_depth = 0;
#undef BPFTIME_ATTACH_TLS_IE

class attach_callback_suppression_scope {
    public:
	attach_callback_suppression_scope()
		: previous(current_thread_attach_callbacks_suppressed)
	{
		current_thread_attach_callbacks_suppressed = true;
	}
	~attach_callback_suppression_scope()
	{
		current_thread_attach_callbacks_suppressed = previous;
	}

    private:
	bool previous;
};

struct stack_walk_data {
	static constexpr size_t max_frames = 127;
	size_t count = 0;
	uint64_t frames[max_frames] = {};
};

// A wrapper function for an entry function of an ebpf program
using ebpf_run_callback = std::function<int(void *memory, size_t memory_size,
					    uint64_t *return_value)>;

// A callback to register bpf helpers
using ebpf_helper_register_callback = std::function<int(
	unsigned index, const char *name, bpftime_helper_fn func)>;
// The base of all attach implementations
class base_attach_impl {
    public:
	// Detach a certain attach entry by a local attach id
	virtual int detach_by_id(int id) = 0;

	// Create an attach entry with an ebpf callback. To avoid messing up the
	// code base, we don't use bpftime_prog here, instead, we require a
	// callback accept the same argument as bpftime_prog::run The callback
	// would be called if the attach entry is triggered. The specific attach
	// impl will be responsible for preparing arguments to the ebpf program.
	virtual int create_attach_with_ebpf_callback(
		ebpf_run_callback &&cb, const attach_private_data &private_data,
		int attach_type) = 0;

	// Allocate a new attach entry id
	int allocate_id()
	{
		return next_id++;
	}

	// Attach manager will call this function, so that attach impls could
	// register their custom helpers
	virtual void
	register_custom_helpers(ebpf_helper_register_callback register_callback)
	{
	}

	// True when this backend runs links inside a signal-handler frame.
	virtual bool runs_in_signal_context() const
	{
		return false;
	}

	/// Call some features provide by specified attach implementation.
	virtual void *call_attach_specific_function(const std::string &name,
						    void *data)
	{
		// Runtime stack helpers also reach this fallback outside a hook.
		return nullptr;
	}

	virtual bool is_module_mapped(const char *module_name) const
	{
		(void)module_name;
		return true;
	}

	virtual ~base_attach_impl(){};

    private:
	int next_id = 1;
};

// The factory exports a C registration function for each concrete backend.
using attach_factory = base_attach_impl *(*)(bpftime_attach_ctx *);
template<class Impl,class Data,int... Types>
base_attach_impl *register_backend(bpftime_attach_ctx *ctx,std::unique_ptr<Impl> impl){
 if(!impl)return nullptr;
 constexpr int types[]={Types...};
 bpftime_attach_ops ops{
 .create_attach_with_ebpf_callback=[](void *p,bpftime_attach_run_fn run,void *user,const void *arg,int type){
 return static_cast<base_attach_impl*>(p)->create_attach_with_ebpf_callback([run,user](void *mem,size_t n,uint64_t *out){return run(user,mem,n,out);},*static_cast<const Data*>(arg),type);},
 .detach_by_id=[](void *p,int id){return static_cast<Impl*>(p)->detach_by_id(id);},
 .parse_private_data=[](void*,const char *arg,void **out){auto d=std::make_unique<Data>();int rc=d->initialize_from_string(arg);if(rc>=0)*out=d.release();return rc;},
 .free_private_data=[](void *d){delete static_cast<Data*>(d);},
 .is_module_mapped=[](void *p,const char *path){return static_cast<base_attach_impl*>(p)->is_module_mapped(path);},
 .destroy=[](void *p){delete static_cast<Impl*>(p);},
 .runs_in_signal_context=impl->runs_in_signal_context(),
 .register_custom_helpers=[](void *p,bpftime_helper_register_fn add,void *state){int rc=0;static_cast<base_attach_impl*>(p)->register_custom_helpers([&](unsigned id,const char *name,bpftime_helper_fn fn){if(!rc)rc=add(state,id,name,reinterpret_cast<bpftime_attach_helper_fn>(static_cast<void *>(fn)));return rc;});return rc;},
 .generate_stack=[](void *p,uint64_t *out,size_t n){stack_walk_data walk{};if(!static_cast<base_attach_impl*>(p)->call_attach_specific_function("generate_stack",&walk))return 0;if(walk.count>n)return -EFAULT;std::copy_n(walk.frames,walk.count,out);return int(walk.count);}
 };
 if(bpftime_register_backend(ctx,types,std::size(types),&ops,impl.get())<0)return nullptr;
 return impl.release();
}
template<class Impl,class Data,int... Types>
inline constexpr attach_factory backend=+[](bpftime_attach_ctx *ctx)->base_attach_impl *{
 std::unique_ptr<Impl> impl;
 if constexpr(std::is_constructible_v<Impl,bool>)impl.reset(new(std::nothrow) Impl(bpftime_config()->enable_frida_fuzzy_backtracer));
 else impl.reset(new(std::nothrow) Impl);
 return register_backend<Impl,Data,Types...>(ctx,std::move(impl));
};
} // namespace attach
} // namespace bpftime

// The use of extern "C" allows the function to be called from C code
extern "C" {

inline uint64_t bpftime_override_return(uint64_t ctx, uint64_t value) noexcept
{
	using namespace bpftime::attach;
	if (auto *signal = current_signal_callback) {
		if (!signal->override_return)
			return -EINVAL;
		signal->override_return(ctx, value);
	} else if (curr_thread_override_return_callback)
		curr_thread_override_return_callback(ctx, value);
	else
		return -EINVAL;
	return 0;
}

inline uint64_t bpftime_set_retval(uint64_t value) noexcept
{
	return bpftime_override_return(0, value);
}

} // extern "C"
namespace bpftime::attach {
inline const bool published=[]{
 static struct {bool (*active)();uint64_t (*generation)();uint64_t (*ip)(bool*);uint64_t (*set)(uint64_t,uint64_t);} callbacks{
 []{return current_thread_attach_callback_depth!=0;},
 []{return uint64_t(current_thread_attach_event_generation);},
 [](bool *signal) -> uint64_t { *signal=current_signal_callback!=nullptr;return *signal?current_signal_callback->function_ip:current_thread_attach_func_ip;},
 bpftime_override_return};
 bpftime_set_hooks(3,&callbacks);return true;
}();
}
#endif
