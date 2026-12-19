#ifndef _BPFTIME_ATTACH_PRIVATE_DATA_HPP
#define _BPFTIME_ATTACH_PRIVATE_DATA_HPP

#include <cerrno>
#include <new>
#include <string_view>
#include "spdlog/spdlog.h"
namespace bpftime
{
namespace attach
{
// A base class for all attach-independent private data
struct attach_private_data {
	// RTTI-free identity tag for backends built with -fno-rtti; 0 means the
	// backend provides none, keeping the default not-supported contract.
	virtual int private_data_kind() const
	{
		return 0;
	}
	virtual ~attach_private_data() {};
	// Initialize this private data structure from a string.
	// This function should be implemented by things like
	// `uprobe_attach_private_data` or `syscall_attach_private_data` or
	// other ones. In this way, we provide a unified interface to create
	// private data for different attaches.
	virtual int initialize_from_string(const std::string_view &sv)
	{
		SPDLOG_ERROR(
			"Not implemented: attach_private_data::initialize_from_string");
		return -ENOTSUP;
	}
	virtual std::string to_string() const
	{
		SPDLOG_ERROR("Not implemented: attach_private_data::to_string");
		return "";
	};
};
// Cold-path function-pointer factory for attach registration.
template <class T>
attach_private_data *make_attach_private_data(const std::string_view &sv,
					      int &err)
{
	auto *data = new (std::nothrow) T();
	if (data == nullptr) {
		err = -ENOMEM;
		return nullptr;
	}
	if (int e = data->initialize_from_string(sv); e < 0) {
		err = e;
		delete data;
		return nullptr;
	}
	err = 0;
	return data;
}

// Factory for backends (or mocks) that never instantiate private data.
inline attach_private_data *
null_attach_private_data(const std::string_view &, int &err)
{
	err = 0;
	return nullptr;
}
} // namespace attach
} // namespace bpftime
#endif
