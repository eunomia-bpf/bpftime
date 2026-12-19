#ifndef _BPFTIME_ATTACH_PRIVATE_DATA_HPP
#define _BPFTIME_ATTACH_PRIVATE_DATA_HPP

#include <cerrno>
#include <string_view>
#include "spdlog/spdlog.h"
namespace bpftime
{
namespace attach
{
// A base class for all attach-independent private data
struct attach_private_data {
	// RTTI-free identity tag. Backends compiled with -fno-rtti identify
	// their own private data type through this tag instead of
	// dynamic_cast/typeid. 0 means the concrete backend does not provide
	// one, so unknown data keeps the original not-supported contract.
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
} // namespace attach
} // namespace bpftime
#endif
