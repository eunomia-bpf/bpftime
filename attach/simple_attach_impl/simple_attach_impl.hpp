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
	simple_attach_private_data(const std::string_view &data={}) : data(data)
	{
	}
	int initialize_from_string(const std::string_view &sv) override
	{
		data = sv;
		return 0;
	}
};

} // namespace bpftime::simple_attach

#endif
