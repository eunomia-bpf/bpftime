#ifndef _BPFTIME_FRIDA_FLAT_TABLES_HPP
#define _BPFTIME_FRIDA_FLAT_TABLES_HPP
#include <climits>
#include <cstddef>
#include <cstdint>
namespace bpftime
{
namespace attach
{
// Process-local, allocation-free bounds for the frida attach registry.
// Attach and detach are cold control paths, so a request beyond capacity
// fails with an explicit error code instead of growing a heap container.
inline constexpr std::size_t FRIDA_MAX_ATTACH_ENTRIES = 1024;
inline constexpr std::size_t FRIDA_MAX_USER_ATTACHES_PER_FUNC = 64;
inline constexpr std::size_t FRIDA_MAX_MODULE_PATH = PATH_MAX;
// RTTI-free identity tag for frida_attach_private_data.
inline constexpr int FRIDA_ATTACH_PRIVATE_DATA_KIND = 1;

// Diagnostic strings are rendered through snprintf into fixed buffers.
inline constexpr std::size_t FRIDA_MAX_DIAGNOSTIC = 1024;
} // namespace attach
} // namespace bpftime
#endif
