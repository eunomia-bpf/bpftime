#ifndef BPFTIME_AGENT_PROCESS_FILTER_HPP
#define BPFTIME_AGENT_PROCESS_FILTER_HPP
extern "C" {
bool bpftime_agent_process_name_in_list(const char *, const char *) noexcept;
void bpftime_agent_strip_deleted_marker(char *) noexcept;
bool bpftime_agent_process_filter_skips(const char *, const char *, const char *, const char *) noexcept;
bool bpftime_agent_should_skip_process(bool, const char *, const char *, const char *) noexcept;
}
#include "bpftime_config.hpp"
namespace bpftime::agent {
inline bool process_name_in_list(const char *n, const char *l) noexcept
{ return bpftime_agent_process_name_in_list(n, l); }
inline void strip_deleted_marker(char *b) noexcept
{ bpftime_agent_strip_deleted_marker(b); }
inline bool process_filter_skips(const char *d, const char *a, const char *v, const char *e) noexcept
{ return bpftime_agent_process_filter_skips(d, a, v, e); }
inline bool should_skip_agent_process(const char *argv0 = nullptr) noexcept
{
	const auto &c = get_agent_bootstrap_config();
	return bpftime_agent_should_skip_process(c.invalid_process_filter,
		c.deny_process, c.allow_process, argv0);
}
}
#endif
