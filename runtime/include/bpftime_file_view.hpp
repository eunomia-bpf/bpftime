/* SPDX-License-Identifier: MIT */
#ifndef BPFTIME_FILE_VIEW_HPP
#define BPFTIME_FILE_VIEW_HPP
#if defined(__linux__)
namespace bpftime {
// Transient collector-prepared objects; native descriptors stay in the server.
struct socket_file_view { const void *file; void *socket; };
extern thread_local socket_file_view current_socket_file_view;
struct socket_file_scope {
    socket_file_view saved;
    socket_file_scope(const void *file, void *socket) noexcept
        : saved(current_socket_file_view) { current_socket_file_view = {file, socket}; }
    ~socket_file_scope() { current_socket_file_view = saved; }
};
}
#endif
#endif
