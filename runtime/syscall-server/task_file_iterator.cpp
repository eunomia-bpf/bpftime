/* SPDX-License-Identifier: MIT */
#include "syscall_context.hpp"
#include "bpftime_shm_internal.hpp"
#include "bpftime_prog.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_file_view.hpp"
#include "platform_utils.hpp"
#include "syscall_server_utils.hpp"
#include "seccomp_raw_syscall.hpp"
#include <algorithm>
#include <climits>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>
#include <linux/bpf.h>
#include <linux/kcmp.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <fcntl.h>
#include <unistd.h>
#ifdef BPFTIME_BUILD_WITH_LIBBPF
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#endif
using namespace bpftime;
namespace {
struct native_fd {
    int value;
    explicit native_fd(int fd) : value(fd) {}
    native_fd(const native_fd &) = delete;
    ~native_fd() { if (value >= 0) seccomp::raw_syscall(SYS_close, value, 0, 0, 0, 0, 0); }
};
using syscall_fn = long (*)(long, ...);
bool copy_input(syscall_fn call, void *out, const void *in, size_t bytes)
{
    if (!bytes) return true;
    iovec local{out, bytes}, remote{const_cast<void *>(in), bytes};
    if (call(SYS_process_vm_readv, getpid(), &local, 1UL, &remote, 1UL, 0UL) == static_cast<long>(bytes))
        return true;
    errno = EFAULT;
    return false;
}
std::vector<int> numeric_entries(const std::string &path)
{
    std::vector<int> result;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
        std::string text = it->path().filename().string();
        char *tail;
        long number = strtol(text.c_str(), &tail, 10);
        if (!text.empty() && !*tail && number >= 0 && number <= INT_MAX)
            result.push_back(static_cast<int>(number));
    }
    std::sort(result.begin(), result.end());
    return result;
}
int task_tgid(int tid)
{
    std::ifstream input("/proc/" + std::to_string(tid) + "/status");
    std::string key, line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        int tgid;
        if (fields >> key >> tgid && key == "Tgid:") return tgid;
    }
    return 0;
}
// A missing selector layout identifies the metadata prerequisite explicitly.
template<class Program>
std::pair<uint32_t, int> iterator_binding(const Program &program)
{
    if constexpr (requires { program.expected_attach_type; program.attach_btf_id; }) {
        if (static_cast<int>(program.type) != BPF_PROG_TYPE_TRACING ||
            program.expected_attach_type != BPF_TRACE_ITER)
            return {0, EINVAL};
        return {program.attach_btf_id, 0};
    }
    return {0, EOPNOTSUPP};
}
#ifdef BPFTIME_BUILD_WITH_LIBBPF
struct kernel_views {
    enum object { context, meta, task, file, socket, sock, count };
    std::unique_ptr<btf, decltype(&btf__free)> types{nullptr, btf__free};
    std::array<int, count> ids{};
    std::array<size_t, count> offsets{}, sizes{};
    size_t total = 0;
    explicit kernel_views(uint32_t target) {
        auto path = resolve_redirected_path(std::filesystem::path("/sys/kernel/btf/vmlinux"));
        auto *raw = btf__parse_raw(path ? path->c_str() : "/sys/kernel/btf/vmlinux");
        if (!raw || libbpf_get_error(raw)) throw std::system_error(EOPNOTSUPP, std::generic_category());
        types.reset(raw);
        const auto *type = btf__type_by_id(raw, target);
        const char *name = type ? btf__name_by_offset(raw, type->name_off) : nullptr;
        if (!type || BTF_INFO_KIND(type->info) != BTF_KIND_FUNC || !name || strcmp(name, "bpf_iter_task_file"))
            throw std::system_error(ENOENT, std::generic_category());
        const char *names[] = {"bpf_iter__task_file", "bpf_iter_meta", "task_struct", "file", "socket", "sock"};
        for (size_t i = 0; i < count; ++i) {
            ids[i] = btf__find_by_name_kind(raw, names[i], BTF_KIND_STRUCT);
            long bytes = ids[i] > 0 ? btf__resolve_size(raw, ids[i]) : -1;
            if (bytes <= 0 || bytes > 16 * 1024 * 1024)
                throw std::system_error(EOPNOTSUPP, std::generic_category());
            total = (total + 7) & ~size_t(7);
            offsets[i] = total; sizes[i] = bytes; total += bytes;
        }
    }
    size_t member(object region, std::initializer_list<const char *> path) const {
        int id = ids[region]; size_t offset = 0;
        for (auto *name : path) {
            long next = bpftime_btf_member_offset(types.get(), id, name, &id);
            if (next < 0) throw std::system_error(EOPNOTSUPP, std::generic_category());
            offset += next;
        }
        return offset;
    }
    void put(std::vector<uint64_t> &arena, object region,
             std::initializer_list<const char *> path, const void *value, size_t bytes) const {
        size_t offset = member(region, path);
        if (offset > sizes[region] || bytes > sizes[region] - offset)
            throw std::system_error(EOPNOTSUPP, std::generic_category());
        memcpy(reinterpret_cast<char *>(arena.data()) + offsets[region] + offset, value, bytes);
    }
    template<class T> void put(std::vector<uint64_t> &arena, object region,
                               std::initializer_list<const char *> path, T value) const {
        put(arena, region, path, &value, sizeof(value));
    }
    void *address(std::vector<uint64_t> &arena, object region) const {
        return reinterpret_cast<char *>(arena.data()) + offsets[region];
    }
};
#endif
} // namespace
struct task_file_program {
    int fd;
    std::vector<ebpf_inst> instructions;
    std::vector<int> maps;
    bool uses_socket_storage = false;
    std::string name;
    uint32_t target;
    std::unique_ptr<bpftime_prog> vm;
    std::once_flag preparation;
#ifdef BPFTIME_BUILD_WITH_LIBBPF
    std::unique_ptr<kernel_views> views;
#endif
    task_file_program(int descriptor, const bpf_prog_handler &handler, uint32_t target_id)
        : fd(descriptor), instructions(handler.insns.begin(), handler.insns.end()),
          name(handler.name.c_str()), target(target_id) {
        for (size_t i = 0; i < instructions.size(); ++i) {
            const auto &insn = instructions[i];
            if (insn.code == 0x18) { ++i; continue; }
            uses_socket_storage |= insn.code == 0x85 && insn.src_reg == 0 && insn.imm == 107;
        }
        if (uses_socket_storage) {
            for (size_t i = 0; i < instructions.size(); ++i) {
                const auto &insn = instructions[i];
                if (insn.code != 0x18) continue;
                if (insn.src_reg == 1 || insn.src_reg == 2) maps.push_back(insn.imm);
                ++i;
            }
            std::sort(maps.begin(), maps.end());
            maps.erase(std::unique(maps.begin(), maps.end()), maps.end());
        }
    }
    int prepare() {
#ifdef BPFTIME_BUILD_WITH_LIBBPF
        std::call_once(preparation, [&] {
        views = std::make_unique<kernel_views>(target);
        auto program = std::make_unique<bpftime_prog>(instructions.data(), instructions.size(), name.c_str());
        const auto &config = bpftime_get_runtime_config();
        if (config.enable_kernel_helper_group)
            bpftime_helper_group::get_kernel_utils_helper_group().add_helper_group_to_prog(program.get());
        if (config.enable_shm_maps_helper_group)
            bpftime_helper_group::get_shm_maps_helper_group().add_helper_group_to_prog(program.get());
        if (config.enable_ufunc_helper_group)
            bpftime_helper_group::get_ufunc_helper_group().add_helper_group_to_prog(program.get());
        if (program->bpftime_prog_load(config.jit_enabled) < 0)
            throw std::system_error(EINVAL, std::generic_category());
        vm = std::move(program);
        });
        return 0;
#else
        errno = EOPNOTSUPP; return -1;
#endif
    }
};
struct task_file_cursor {
    std::mutex read_mutex; // Collector-only serialization shared by descriptor aliases.
    std::vector<int> tids, descriptors;
    size_t task_index = 0, fd_index = 0;
    int current_tid = 0, current_tgid = 0;
    uint64_t session, sequence = 0;
    bool started = false, finished = false;
    std::vector<uint64_t> arena;
    std::vector<unsigned char> storage_scratch;
    explicit task_file_cursor(uint64_t id) : session(id) {}
#ifdef BPFTIME_BUILD_WITH_LIBBPF
    template<class Server>
    int run(Server &server, task_file_program &program, int tid, int tgid, int fd, int native) {
        auto &view = *program.views;
        arena.assign((view.total + 7) / 8, 0);
        auto address = [&](kernel_views::object object) { return reinterpret_cast<uintptr_t>(view.address(arena, object)); };
        view.put(arena, kernel_views::context, {"meta"}, address(kernel_views::meta));
        view.put(arena, kernel_views::context, {"task"}, tid ? address(kernel_views::task) : uintptr_t(0));
        view.put(arena, kernel_views::context, {"fd"}, static_cast<uint32_t>(fd));
        view.put(arena, kernel_views::context, {"file"}, native >= 0 ? address(kernel_views::file) : uintptr_t(0));
        view.put(arena, kernel_views::meta, {"session_id"}, session);
        view.put(arena, kernel_views::meta, {"seq_num"}, sequence);
        void *socket = nullptr;
        if (native >= 0) {
            view.put(arena, kernel_views::task, {"pid"}, tid);
            view.put(arena, kernel_views::task, {"tgid"}, tgid);
            std::ifstream comm("/proc/" + std::to_string(tid) + "/comm"); std::string text;
            if (std::getline(comm, text)) { char name[16]{}; memcpy(name, text.data(), std::min(text.size(), sizeof(name)-1)); view.put(arena, kernel_views::task, {"comm"}, name, sizeof(name)); }
            std::ifstream stat("/proc/" + std::to_string(tid) + "/stat");
            if (std::getline(stat, text)) {
                auto close = text.rfind(')');
                if (close != std::string::npos) {
                    std::istringstream fields(text.substr(close + 1)); std::string value;
                    for (int i = 0; i < 7 && fields >> value; ++i)
                        if (i == 6) view.put(arena, kernel_views::task, {"flags"}, static_cast<uint32_t>(strtoul(value.c_str(), nullptr, 10)));
                }
            }
            int type = 0; socklen_t length = sizeof(type);
            if (getsockopt(native, SOL_SOCKET, SO_TYPE, &type, &length) == 0) {
                socket = view.address(arena, kernel_views::socket);
                view.put(arena, kernel_views::file, {"private_data"}, reinterpret_cast<uintptr_t>(socket));
                view.put(arena, kernel_views::socket, {"type"}, static_cast<short>(type));
                view.put(arena, kernel_views::socket, {"sk"}, address(kernel_views::sock));
                sockaddr_storage local{}, peer{}; socklen_t local_size = sizeof(local), peer_size = sizeof(peer);
                if (getsockname(native, reinterpret_cast<sockaddr *>(&local), &local_size) == 0)
                    view.put(arena, kernel_views::sock, {"__sk_common", "skc_family"}, local.ss_family);
                if (getpeername(native, reinterpret_cast<sockaddr *>(&peer), &peer_size) == 0) {
                    if (peer.ss_family == AF_INET)
                        view.put(arena, kernel_views::sock, {"__sk_common", "skc_daddr"}, reinterpret_cast<sockaddr_in *>(&peer)->sin_addr.s_addr);
                    else if (peer.ss_family == AF_INET6)
                        view.put(arena, kernel_views::sock, {"__sk_common", "skc_v6_daddr"}, &reinterpret_cast<sockaddr_in6 *>(&peer)->sin6_addr, sizeof(in6_addr));
                }
            }
        }
        socket_file_view prepared{.file = native >= 0 ? view.address(arena, kernel_views::file) : nullptr,
                                  .socket = socket};
        if (program.uses_socket_storage && socket) {
            socklen_t length = sizeof(prepared.cookie);
            if (getsockopt(native, SOL_SOCKET, SO_COOKIE, &prepared.cookie, &length) < 0)
                return -1;
            size_t capacity = 0;
            if constexpr (requires { server.prepare_socket_storage_owner(0, 0, uint64_t(0)); }) {
                for (int map : program.maps) {
                    long bytes = server.prepare_socket_storage_owner(map, native, prepared.cookie);
                    if (bytes < 0) return -1;
                    capacity = std::max(capacity, static_cast<size_t>(bytes));
                }
            } else { errno = EOPNOTSUPP; return -1; }
            storage_scratch.resize(capacity);
            prepared.sock = view.address(arena, kernel_views::sock);
            prepared.maps = program.maps.data(); prepared.map_count = program.maps.size();
            prepared.scratch = storage_scratch.data(); prepared.scratch_size = storage_scratch.size();
        }
        socket_file_scope scope(prepared);
        uint64_t result = 0;
        if (program.vm->bpftime_prog_exec(arena.data(), arena.size() * sizeof(uint64_t), &result) < 0) { errno = EIO; return -1; }
        if (result) { errno = EAGAIN; return -1; }
        return 0;
    }
#endif
};
struct task_file_handle {
    std::shared_ptr<task_file_program> program;
    union bpf_iter_link_info filter{};
    std::shared_ptr<task_file_cursor> cursor;
};
long syscall_context::create_task_file_link(const union bpf_attr *attr)
{
    if (attr->link_create.flags || attr->link_create.target_fd) { errno = EINVAL; return -1; }
    union bpf_iter_link_info filter{};
    auto length = attr->link_create.iter_info_len;
    auto pointer = attr->link_create.iter_info;
    if ((!pointer) != (!length)) { errno = EINVAL; return -1; }
    if (length > static_cast<unsigned long>(getpagesize())) { errno = E2BIG; return -1; }
    if (!copy_input(orig_syscall_fn, &filter, reinterpret_cast<const void *>(pointer), std::min<size_t>(length, sizeof(filter)))) return -1;
    for (size_t offset = sizeof(filter); offset < length;) {
        std::array<unsigned char, 64> tail{}; size_t bytes = std::min<size_t>(tail.size(), length - offset);
        if (!copy_input(orig_syscall_fn, tail.data(), reinterpret_cast<const void *>(pointer + offset), bytes)) return -1;
        if (std::any_of(tail.begin(), tail.begin() + bytes, [](auto byte) { return byte != 0; })) { errno = E2BIG; return -1; }
        offset += bytes;
    }
    if ((!!filter.task.tid + !!filter.task.pid + !!filter.task.pid_fd) > 1) { errno = EINVAL; return -1; }
    if (filter.task.pid_fd) {
        if (orig_syscall_fn(SYS_fcntl, filter.task.pid_fd, F_GETFD) < 0) return -1;
        std::ifstream input("/proc/self/fdinfo/" + std::to_string(filter.task.pid_fd));
        std::string line; bool found = false;
        while (std::getline(input, line)) { int pid; if (sscanf(line.c_str(), "Pid: %d", &pid) == 1) { filter.task.pid = pid > 0 ? pid : UINT32_MAX; found = true; break; } }
        if (!found) { errno = EINVAL; return -1; }
        filter.task.pid_fd = 0;
    }
    std::shared_ptr<task_file_program> program;
    {
        std::lock_guard lock(deferred_map_close_mutex);
        int fd = attr->link_create.prog_fd;
        if (deferred_iterator_programs.count(fd) || !bpftime_is_prog_fd(fd)) { errno = EBADF; return -1; }
        const auto &handler = std::get<bpf_prog_handler>(shm_holder.global_shared_memory.get_handler(fd));
        auto [target, error] = iterator_binding(handler);
        if (error) { errno = error; return -1; }
        program = iterator_programs[fd].lock();
        if (!program) { program = std::make_shared<task_file_program>(fd, handler, target); iterator_programs[fd] = program; }
    }
#ifdef BPFTIME_BUILD_WITH_LIBBPF
    // Resolve admission before publishing a link; this is a cold collector operation.
    try { kernel_views validated(program->target); }
    catch (const std::system_error &error) { errno = error.code().value(); return -1; }
#else
    errno = EOPNOTSUPP; return -1;
#endif
    int fd = reserve_handle_fd(true);
    if (fd < 0) return -1;
    try {
        auto handle = std::make_shared<task_file_handle>(); handle->program = program; handle->filter = filter;
        bpf_link_create_args args{}; memcpy(&args, &attr->link_create, sizeof(args));
        args.iter_info = 0; args.iter_info_len = 0; // Native user pointers stay process-local.
        int result;
        {
            std::lock_guard lock(deferred_map_close_mutex);
            result = bpftime_link_create(fd, &args);
            if (result >= 0) iterator_handles.emplace(fd, std::move(handle));
        }
        if (result < 0) { int saved = errno; orig_close_fn(fd); errno = saved; return -1; }
    } catch (...) { bpftime_close(fd); orig_close_fn(fd); throw; }
    return fd;
}
long syscall_context::create_task_file_reader(const union bpf_attr *attr)
{
    std::shared_ptr<task_file_handle> link;
    {
        std::lock_guard lock(deferred_map_close_mutex);
        auto it = iterator_handles.find(attr->iter_create.link_fd);
        if (it != iterator_handles.end() && !it->second->cursor) link = it->second;
    }
    if (!link) return orig_syscall_fn(SYS_bpf, BPF_ITER_CREATE, attr, sizeof(*attr));
    if (attr->iter_create.flags) { errno = EINVAL; return -1; }
    int fd = reserve_handle_fd(true); if (fd < 0) return -1;
    try {
        auto reader = std::make_shared<task_file_handle>(*link);
        std::lock_guard lock(deferred_map_close_mutex);
        reader->cursor = std::make_shared<task_file_cursor>((uint64_t(getpid()) << 32) | ++iterator_session);
        iterator_handles.emplace(fd, std::move(reader));
    } catch (...) { orig_close_fn(fd); throw; }
    return fd;
}
long syscall_context::read_task_file_handle_locked(const std::shared_ptr<task_file_handle> &handle, void *, size_t size)
{
    if (!handle->cursor) { errno = EINVAL; return -1; }
    auto &cursor = *handle->cursor;
    std::lock_guard read_lock(cursor.read_mutex);
    if (!size || cursor.finished) return 0;
    auto &program = *handle->program;
    if (program.prepare() < 0) return -1;
#ifdef BPFTIME_BUILD_WITH_LIBBPF
    if (!cursor.started) {
        if (handle->filter.task.tid) cursor.tids.push_back(handle->filter.task.tid);
        else {
            auto leaders = handle->filter.task.pid ? std::vector<int>{static_cast<int>(handle->filter.task.pid)} : numeric_entries("/proc");
            for (int leader : leaders)
                for (int tid : numeric_entries("/proc/" + std::to_string(leader) + "/task")) {
                    long same = tid == leader ? 1 : orig_syscall_fn(SYS_kcmp, leader, tid, KCMP_FILES, 0UL, 0UL);
                    if (same > 0) cursor.tids.push_back(tid);
                }
        }
        cursor.started = true;
    }
    unsigned visited = 0;
    while (cursor.task_index < cursor.tids.size()) {
        if (cursor.descriptors.empty()) {
            cursor.current_tid = cursor.tids[cursor.task_index]; cursor.current_tgid = task_tgid(cursor.current_tid);
            cursor.descriptors = numeric_entries("/proc/" + std::to_string(cursor.current_tid) + "/fd"); cursor.fd_index = 0;
        }
        while (cursor.fd_index < cursor.descriptors.size()) {
            int descriptor = cursor.descriptors[cursor.fd_index];
            bool local_files = cursor.current_tgid == getpid() &&
                orig_syscall_fn(SYS_kcmp, syscall(SYS_gettid), cursor.current_tid, KCMP_FILES, 0UL, 0UL) == 0;
            native_fd owner(local_files ? orig_syscall_fn(SYS_fcntl, descriptor, F_DUPFD_CLOEXEC, 3) : -1);
            // A failed local duplication means that entry has closed. Opening
            // a pidfd here could itself reuse the just-observed descriptor.
            if (owner.value < 0 && !local_files) {
                native_fd pidfd(orig_syscall_fn(SYS_pidfd_open, cursor.current_tid, cursor.current_tid == cursor.current_tgid ? 0 : O_EXCL));
                if (pidfd.value >= 0) owner.value = orig_syscall_fn(SYS_pidfd_getfd, pidfd.value, descriptor, 0UL);
            }
            if (owner.value >= 0) {
                if (cursor.run(*this, program, cursor.current_tid, cursor.current_tgid, descriptor, owner.value) < 0) return -1;
                ++cursor.sequence;
            }
            ++cursor.fd_index;
            if (++visited == 1000000) { errno = EAGAIN; return -1; }
        }
        cursor.descriptors.clear(); ++cursor.task_index;
    }
    if (cursor.run(*this, program, 0, 0, 0, -1) < 0) return -1;
    cursor.finished = true;
    return 0;
#else
    errno = EOPNOTSUPP; return -1;
#endif
}
void syscall_context::collect_iterator_programs_locked(std::vector<int> &released)
{
    for (auto it = deferred_iterator_programs.begin(); it != deferred_iterator_programs.end();) {
        if (iterator_programs[*it].expired()) {
            bpftime_close(*it); released.push_back(*it); iterator_programs.erase(*it);
            it = deferred_iterator_programs.erase(it);
        } else ++it;
    }
}
std::optional<int> syscall_context::close_task_file_handle_locked(int fd, std::vector<int> &released, bool release_descriptor)
{
    if (deferred_iterator_programs.count(fd)) { errno = EBADF; return -1; }
    auto it = iterator_handles.find(fd);
    if (it != iterator_handles.end()) {
        iterator_handles.erase(it);
        auto *manager = shm_holder.global_shared_memory.get_manager();
        auto *link = manager && manager->is_allocated(fd) ? std::get_if<bpf_link_handler>(&manager->get_handler(fd)) : nullptr;
        if (link && link->args.attach_type == BPF_TRACE_ITER) bpftime_close(fd);
        if (release_descriptor) released.push_back(fd);
        collect_iterator_programs_locked(released);
        return 0;
    }
    auto program = iterator_programs.find(fd);
    if (program != iterator_programs.end() && !program->second.expired()) { deferred_iterator_programs.insert(fd); return 0; }
    return {};
}
std::optional<long> syscall_context::duplicate_task_file_handle(int oldfd, int newfd, int command, unsigned long argument)
{
    std::shared_ptr<task_file_handle> source;
    bool replacing_iterator;
    {
        std::lock_guard lock(deferred_map_close_mutex);
        auto it = iterator_handles.find(oldfd);
        if (it != iterator_handles.end()) source = it->second;
        replacing_iterator = command < 0 && iterator_handles.count(newfd);
    }
    if (!source && (!replacing_iterator || bpftime_is_map_fd(oldfd))) return {};
    long result = command < 0 ? orig_syscall_fn(SYS_dup3, oldfd, newfd, argument) : orig_syscall_fn(SYS_fcntl, oldfd, command, argument);
    if (result < 0) return result;
    int saved = errno;
    std::vector<int> released;
    {
        std::lock_guard lock(deferred_map_close_mutex);
        auto destination = iterator_handles.find(newfd);
        if (command < 0 && destination != iterator_handles.end() && destination->second != source)
            close_task_file_handle_locked(newfd, released, false);
        if (source) iterator_handles[static_cast<int>(result)] = std::move(source);
    }
    // dup3 already installed the replacement; retire only its old ledger entry.
    for (int fd : released) orig_close_fn(fd);
    if (!released.empty()) release_unreferenced_deferred_maps();
    errno = saved;
    return result;
}
