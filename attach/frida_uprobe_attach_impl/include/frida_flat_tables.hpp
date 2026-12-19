#ifndef _BPFTIME_FRIDA_FLAT_TABLES_HPP
#define _BPFTIME_FRIDA_FLAT_TABLES_HPP
#include <climits>
#include <cstddef>
namespace bpftime
{
namespace attach
{
// Process-local, allocation-free bounds for the frida attach registry.
inline constexpr std::size_t FRIDA_MAX_ATTACH_ENTRIES = 1024;
inline constexpr std::size_t FRIDA_MAX_USER_ATTACHES_PER_FUNC = 64;
inline constexpr std::size_t FRIDA_MAX_MODULE_PATH = PATH_MAX;
inline constexpr std::size_t FRIDA_MAX_DIAGNOSTIC = 1024;
// RTTI-free identity tag for frida_attach_private_data.
inline constexpr int FRIDA_ATTACH_PRIVATE_DATA_KIND = 1;
} // namespace attach
} // namespace bpftime
#endif
