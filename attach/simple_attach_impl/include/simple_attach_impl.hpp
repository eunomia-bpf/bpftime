// SPDX-License-Identifier: MIT
#pragma once
#include "base_attach_impl.hpp"
#include "attach_private_data.hpp"

namespace bpftime::simple_attach {
extern "C" int bpftime_simple_check(int, int, int, bool);
extern "C" int bpftime_simple_detach(int *, int);
extern "C" bool bpftime_simple_attached(int);

struct simple_attach_private_data : attach::attach_private_data {
	std::string data;
	simple_attach_private_data(std::string_view value = {}) : data(value) {}
	int initialize_from_string(const std::string_view &sv) override
	{
		data = sv;
		return 0;
	}
};

using callback_type = std::function<int(const std::string &, const std::string &,
					const attach::ebpf_run_callback &)>;
class simple_attach_impl : public attach::base_attach_impl {
	callback_type callback;
	int type, id = -1;
	attach::ebpf_run_callback run;
	std::string argument;

    public:
	simple_attach_impl(callback_type &&cb, int kind)
		: callback(std::move(cb)), type(kind) {}
	int create_attach_with_ebpf_callback(attach::ebpf_run_callback &&cb,
		const attach::attach_private_data &arg, int kind) override
	{
		auto *p = dynamic_cast<const simple_attach_private_data *>(&arg);
		if (int rc = bpftime_simple_check(id, type, kind, p != nullptr))
			return rc;
		argument = p->data;
		run = cb;
		return id = allocate_id();
	}
	int detach_by_id(int value) override { return bpftime_simple_detach(&id, value); }
	bool is_attached() const { return bpftime_simple_attached(id); }
	int trigger(const std::string &s) { return is_attached() ? callback(argument, s, run) : 1; }
};
} // namespace bpftime::simple_attach
