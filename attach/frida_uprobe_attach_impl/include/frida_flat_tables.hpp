#ifndef _BPFTIME_FRIDA_FLAT_TABLES_HPP
#define _BPFTIME_FRIDA_FLAT_TABLES_HPP
#include <cstddef>
namespace bpftime
{
namespace attach
{
// Process-local, allocation-free bounds for the frida attach registry.
inline constexpr std::size_t FRIDA_MAX_ATTACH_ENTRIES = 1024;
inline constexpr std::size_t FRIDA_MAX_USER_ATTACHES_PER_FUNC = 64;
} // namespace attach
} // namespace bpftime
#endif
