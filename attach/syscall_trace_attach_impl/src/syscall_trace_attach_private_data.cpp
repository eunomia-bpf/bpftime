#include "spdlog/spdlog.h"
#include "syscall_table.hpp"
#include <bpftime_attach_rs.h>
#include <cstring>
#include <syscall_trace_attach_private_data.hpp>
using namespace bpftime::attach;
static int32_t lookup_syscall(int32_t op, int32_t id, const uint8_t *text, char *out, size_t cap)
{
	const auto &ids = get_global_syscall_id_table();
	if (op == 0) {
		auto it = ids.first.find(std::string(reinterpret_cast<const char *>(text)));
		return it == ids.first.end() ? -1 : it->second;
	}
	if (op == 2) return ids.second.contains(id);
	auto it = get_global_syscall_tracepoint_name_table().find(id);
	if (it == get_global_syscall_tracepoint_name_table().end()) return 0;
	if (!out) return static_cast<int32_t>(it->second.size() + 1);
	if (it->second.size() + 1 > cap) return 0;
	std::memcpy(out, it->second.c_str(), it->second.size() + 1);
	return 1;
}
int32_t syscall_trace_attach_private_data::synthetic_id_for_event(const std::string_view &event)
{
	return bpftime_attach_rs_synthetic_id_for_event(reinterpret_cast<const uint8_t *>(event.data()), event.size(), lookup_syscall);
}
int syscall_trace_attach_private_data::initialize_from_string(const std::string_view &sv)
{
	int32_t v[4];
	int result = bpftime_attach_rs_parse_syscall(reinterpret_cast<const uint8_t *>(sv.data()), sv.size(), lookup_syscall, v);
	sys_nr = v[0]; is_enter = v[1];
	event = static_cast<syscall_trace_event>(v[2]);
	kprobe_abi = static_cast<syscall_kprobe_abi>(v[3]);
	if (result < 0) SPDLOG_ERROR("Unable to parse syscall event {}: {}", std::string(sv), result);
	return result;
}
