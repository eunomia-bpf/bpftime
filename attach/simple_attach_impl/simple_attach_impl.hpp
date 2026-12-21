#ifndef _SIMPLE_ATTACH_IMPL
#define _SIMPLE_ATTACH_IMPL

#include "attach_private_data.hpp"
#include "base_attach_impl.hpp"
#include <functional>
#include <memory>
#include <utility>
#include <string>
#include <string_view>
namespace bpftime::simple_attach
{

// Attach argument, trigger argument and program callback.
using callback_type =
	std::function<int(const std::string &, const std::string &,
			  const attach::ebpf_run_callback &)>;
// One active attachment per instance.
class simple_attach_impl : public attach::base_attach_impl {
    public:
	int create_attach_with_ebpf_callback(
		attach::ebpf_run_callback &&cb,
		const attach::attach_private_data &private_data,
		int attach_type);
	int trigger(const std::string &);
	int detach_by_id(int id);
	bool is_attached() const
	{
		return usable_id != -1;
	}

	simple_attach_impl(callback_type &&callback, int attach_type)
		: callback(std::move(callback)), predefined_attach_type(attach_type)
	{
	}

    private:
	callback_type callback;
	int predefined_attach_type;

	attach::ebpf_run_callback ebpf_callback;
	int usable_id = -1;
	std::string argument;
};

struct simple_attach_private_data : public attach::attach_private_data {
	std::string data;
	simple_attach_private_data(const std::string_view &data) : data(data)
	{
	}
	int initialize_from_string(const std::string_view &sv) override
	{
		data = sv;
		return 0;
	}
};

// The trigger borrows the implementation owned by the context.
template <class Context>
inline std::function<int(const std::string &)>
add_simple_attach_impl_to_attach_ctx(int attach_type, callback_type &&callback,
				     Context &attach_ctx)
{
	auto impl = std::make_unique<simple_attach_impl>(
		std::move(callback), attach_type);
	auto impl_ptr = impl.get();
	int rc = attach_ctx.register_attach_impl(
		{ attach_type }, std::move(impl),
		[](std::string_view arg, int &err) {
			err = 0;
			return std::make_unique<simple_attach_private_data>(arg);
		});
	if (rc < 0)
		return [rc](const std::string &) { return rc; };
	return [impl_ptr](const std::string &s) { return impl_ptr->trigger(s); };
}

} // namespace bpftime::simple_attach

#endif
