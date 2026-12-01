/* SPDX-License-Identifier: MIT */
#ifndef BPFTIME_FILE_VIEW_HPP
#define BPFTIME_FILE_VIEW_HPP
#if defined(__linux__)
#include <cstddef>
#include <cstdint>
namespace bpftime {
// Transient collector-prepared objects; native descriptors stay in the server.
struct socket_file_view {
    const void *file = nullptr;
    void *socket = nullptr;
    const void *sock = nullptr;
    uint64_t cookie = 0;
    const int *maps = nullptr;
    size_t map_count = 0;
    void *scratch = nullptr;
    size_t scratch_size = 0;
};
extern thread_local socket_file_view current_socket_file_view;
struct socket_file_scope {
    socket_file_view saved;
    explicit socket_file_scope(socket_file_view view) noexcept
        : saved(current_socket_file_view) { current_socket_file_view = view; }
    socket_file_scope(const void *file, void *socket) noexcept
        : socket_file_scope(socket_file_view{.file = file, .socket = socket}) {}
    ~socket_file_scope() { current_socket_file_view = saved; }
};
}
#endif
#endif
