/* SPDX-License-Identifier: MIT */
#include "syscall_context.hpp"
#if defined(__linux__)
#include "bpftime_shm_internal.hpp"
#include "bpf_map/userspace/fix_hash_map.hpp"
#include <linux/bpf.h>
#include <linux/btf.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <fcntl.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace bpftime;
namespace
{
// The only byte copies here are collector control operations.
bool user_copy(long (*syscall_fn)(long, ...), void *local, uint64_t remote,
	       size_t size, bool output)
{
	if (!size)
		return true;
	iovec a{ local, size }, b{ reinterpret_cast<void *>(remote), size };
	if (syscall_fn(output ? SYS_process_vm_writev : SYS_process_vm_readv,
		       getpid(), &a, 1UL, &b, 1UL,
		       0UL) == static_cast<long>(size))
		return true;
	errno = EFAULT;
	return false;
}

// BTF bytes remain immutable. Walk bounded native records for map-type checks;
// the loader's semantic type-graph verifier remains a separate capability.
std::vector<const btf_type *> btf_types(const std::vector<uint8_t> &bytes)
{
	std::vector<const btf_type *> types{ nullptr };
	if (bytes.size() < sizeof(btf_header))
		return {};
	auto *h = reinterpret_cast<const btf_header *>(bytes.data());
	uint64_t start = uint64_t(h->hdr_len) + h->type_off,
		 end = start + h->type_len;
	if (h->magic != BTF_MAGIC || h->version != BTF_VERSION ||
	    end > bytes.size() || (start & 3))
		return {};
	while (start < end) {
		if (end - start < sizeof(btf_type))
			return {};
		auto *t = reinterpret_cast<const btf_type *>(bytes.data() +
							     start);
		uint32_t kind = BTF_INFO_KIND(t->info),
			 n = BTF_INFO_VLEN(t->info);
		uint64_t extra = 0;
		switch (kind) {
		case BTF_KIND_INT:
		case BTF_KIND_VAR:
		case BTF_KIND_DECL_TAG:
			extra = 4;
			break;
		case BTF_KIND_ARRAY:
			extra = 12;
			break;
		case BTF_KIND_STRUCT:
		case BTF_KIND_UNION:
		case BTF_KIND_DATASEC:
		case BTF_KIND_ENUM64:
			extra = uint64_t(n) * 12;
			break;
		case BTF_KIND_ENUM:
		case BTF_KIND_FUNC_PROTO:
			extra = uint64_t(n) * 8;
			break;
		case BTF_KIND_PTR:
		case BTF_KIND_FWD:
		case BTF_KIND_TYPEDEF:
		case BTF_KIND_VOLATILE:
		case BTF_KIND_CONST:
		case BTF_KIND_RESTRICT:
		case BTF_KIND_FUNC:
		case BTF_KIND_FLOAT:
		case BTF_KIND_TYPE_TAG:
			break;
		default:
			return {};
		}
		if (sizeof(*t) + extra > end - start)
			return {};
		types.push_back(t);
		start += sizeof(*t) + extra;
	}
	return types;
}
uint64_t type_size(const std::vector<const btf_type *> &types, uint32_t id,
		   unsigned depth = 0)
{
	if (!id || id >= types.size() || depth > 32)
		return 0;
	auto *t = types[id];
	switch (BTF_INFO_KIND(t->info)) {
	case BTF_KIND_TYPEDEF:
	case BTF_KIND_CONST:
	case BTF_KIND_VOLATILE:
	case BTF_KIND_RESTRICT:
	case BTF_KIND_TYPE_TAG:
		return type_size(types, t->type, depth + 1);
	case BTF_KIND_PTR:
		return sizeof(uint64_t);
	case BTF_KIND_ARRAY: {
		auto *a = reinterpret_cast<const btf_array *>(t + 1);
		auto size = type_size(types, a->type, depth + 1);
		return size && a->nelems <= UINT64_MAX / size ?
			       size * a->nelems :
			       0;
	}
	case BTF_KIND_INT:
	case BTF_KIND_ENUM:
	case BTF_KIND_ENUM64:
	case BTF_KIND_FLOAT:
	case BTF_KIND_STRUCT:
	case BTF_KIND_UNION:
		return t->size;
	default:
		return 0;
	}
}
bool numeric_value(const std::vector<const btf_type *> &types, uint32_t id,
		   unsigned depth = 0)
{
	if (!id || id >= types.size() || depth > 32)
		return false;
	auto *type = types[id];
	switch (BTF_INFO_KIND(type->info)) {
	case BTF_KIND_INT:
	case BTF_KIND_FLOAT:
	case BTF_KIND_ENUM:
	case BTF_KIND_ENUM64:
		return true;
	case BTF_KIND_TYPEDEF:
	case BTF_KIND_CONST:
	case BTF_KIND_VOLATILE:
	case BTF_KIND_RESTRICT:
		return numeric_value(types, type->type, depth + 1);
	case BTF_KIND_ARRAY:
		return numeric_value(
			types,
			reinterpret_cast<const btf_array *>(type + 1)->type,
			depth + 1);
	default:
		return false;
	}
}
bool flat_numeric_value(const std::vector<const btf_type *> &types, uint32_t id)
{
	for (unsigned depth = 0; id && id < types.size() && depth < 32;
	     ++depth) {
		auto *type = types[id];
		auto kind = BTF_INFO_KIND(type->info);
		if (kind == BTF_KIND_TYPEDEF || kind == BTF_KIND_CONST ||
		    kind == BTF_KIND_VOLATILE || kind == BTF_KIND_RESTRICT) {
			id = type->type;
			continue;
		}
		if (kind != BTF_KIND_STRUCT && kind != BTF_KIND_UNION)
			return numeric_value(types, id);
		auto *members = reinterpret_cast<const btf_member *>(type + 1);
		for (uint32_t i = 0; i < BTF_INFO_VLEN(type->info); ++i)
			if (!numeric_value(types, members[i].type))
				return false;
		return true;
	}
	return false;
}
} // namespace

bool syscall_context::is_socket_storage_fd(int fd) const
{
	auto *manager = shm_holder.global_shared_memory.get_manager();
	auto *map = manager ? std::get_if<bpf_map_handler>(
				      &manager->get_handler(fd)) :
			      nullptr;
	return map &&
	       map->type == bpftime::bpf_map_type::BPF_MAP_TYPE_SK_STORAGE;
}

bool syscall_context::validate_socket_storage(const union bpf_attr *a)
{
	if (a->map_flags & ~(BPF_F_NO_PREALLOC | BPF_F_CLONE) ||
	    !(a->map_flags & BPF_F_NO_PREALLOC) || a->key_size != 4 ||
	    !a->value_size || a->max_entries || !a->btf_key_type_id ||
	    !a->btf_value_type_id) {
		errno = EINVAL;
		return false;
	}
	// Clone delivery requires its actual socket producer. Keep admission
	// explicit.
	if (a->map_flags & BPF_F_CLONE) {
		errno = EOPNOTSUPP;
		return false;
	}
	if (a->value_size > 65535) {
		errno = E2BIG;
		return false;
	}
	if (a->value_size > 32768) {
		errno = EOPNOTSUPP;
		return false;
	}
	if (orig_syscall_fn(SYS_fcntl, a->btf_fd, F_GETFD) < 0) {
		errno = EBADF;
		return false;
	}
	// A union also accommodates an ordinary map/program FD's info
	// structure.
	union {
		bpf_btf_info btf;
		bpf_map_info map;
		bpf_prog_info prog;
	} info{};
	union bpf_attr query{};
	query.info.bpf_fd = a->btf_fd;
	query.info.info = reinterpret_cast<uint64_t>(&info);
	query.info.info_len = sizeof(info);
	if (handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &query, sizeof(query)) < 0)
		return false;
	if (query.info.info_len != sizeof(info.btf)) {
		errno = EINVAL;
		return false;
	}
	if (info.btf.btf_size < sizeof(btf_header) ||
	    info.btf.btf_size > 16 * 1024 * 1024) {
		errno = EINVAL;
		return false;
	}
	std::vector<uint8_t> bytes(info.btf.btf_size);
	info.btf.btf = reinterpret_cast<uint64_t>(bytes.data());
	query.info.info_len = sizeof(info.btf);
	if (handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &query, sizeof(query)) < 0)
		return false;
	auto types = btf_types(bytes);
	uint32_t key = a->btf_key_type_id;
	for (unsigned depth = 0; key && key < types.size() && depth < 32;
	     ++depth) {
		uint32_t kind = BTF_INFO_KIND(types[key]->info);
		if (kind != BTF_KIND_TYPEDEF && kind != BTF_KIND_VOLATILE &&
		    kind != BTF_KIND_CONST && kind != BTF_KIND_RESTRICT &&
		    kind != BTF_KIND_TYPE_TAG)
			break;
		key = types[key]->type;
	}
	if (!key || key >= types.size() ||
	    BTF_INFO_KIND(types[key]->info) != BTF_KIND_INT ||
	    type_size(types, key) != 4 ||
	    type_size(types, a->btf_value_type_id) != a->value_size) {
		errno = EINVAL;
		return false;
	}
	if (!flat_numeric_value(types, a->btf_value_type_id)) {
		errno = EOPNOTSUPP;
		return false;
	}
	uint32_t encoding;
	memcpy(&encoding, types[key] + 1, 4);
	if (BTF_INT_BITS(encoding) != 32 || BTF_INT_OFFSET(encoding)) {
		errno = EINVAL;
		return false;
	}
	return true;
}

// Shared collector preparation for FD calls and native socket producers.
syscall_context::socket_storage_watch *
syscall_context::refresh_socket_storage_owners(void *opaque)
{
	auto *storage = static_cast<fix_size_hash_map_impl *>(opaque);
	auto it = socket_storage_watches.find(storage);
	if (it == socket_storage_watches.end()) {
		int ep = orig_epoll_create1_fn(EPOLL_CLOEXEC);
		if (ep < 0)
			return nullptr;
		try {
			it = socket_storage_watches
				     .emplace(storage,
					      socket_storage_watch{ ep, {} })
				     .first;
		} catch (...) {
			orig_close_fn(ep);
			throw;
		}
	}
	auto &watch = it->second;
	// fdinfo snapshots the native weak watches. A watch survives aliases
	// and inherited references, then disappears after the last open file
	// closes.
	char path[80];
	snprintf(path, sizeof(path), "/proc/self/fdinfo/%d", watch.epoll_fd);
	int snapshot = orig_open_fn(path, O_RDONLY | O_CLOEXEC);
	if (snapshot < 0)
		return nullptr;
	std::string text;
	char buffer[4096];
	long count;
	while ((count = orig_syscall_fn(SYS_read, snapshot, buffer,
					sizeof(buffer))) > 0) {
		try {
			text.append(buffer, count);
		} catch (...) {
			orig_close_fn(snapshot);
			throw;
		}
	}
	int saved = errno;
	orig_close_fn(snapshot);
	if (count < 0) {
		errno = saved;
		return nullptr;
	}
	std::unordered_set<uint64_t> alive;
	for (size_t pos = 0;
	     (pos = text.find("tfd:", pos)) != std::string::npos; ++pos) {
		auto data = text.find("data:", pos);
		if (data == std::string::npos) {
			errno = EIO;
			return nullptr;
		}
		unsigned long long value;
		if (sscanf(text.c_str() + data, "data: %llx", &value) != 1) {
			errno = EIO;
			return nullptr;
		}
		alive.insert(value);
	}
	for (auto owner = watch.cookies.begin();
	     owner != watch.cookies.end();) {
		if (alive.count(*owner)) {
			++owner;
			continue;
		}
		storage->elem_delete(&*owner, true);
		owner = watch.cookies.erase(owner);
	}
	return &watch;
}

int syscall_context::ensure_socket_storage_watch(socket_storage_watch &watch,
					       int socket_fd, uint64_t cookie)
{
	if (!watch.cookies.count(cookie)) {
		epoll_event event{};
		event.data.u64 = cookie;
		if (orig_epoll_ctl_fn(watch.epoll_fd, EPOLL_CTL_ADD, socket_fd,
				      &event) < 0)
			return -1;
		try {
			watch.cookies.insert(cookie);
			return 1;
		} catch (...) {
			orig_epoll_ctl_fn(watch.epoll_fd, EPOLL_CTL_DEL,
					  socket_fd, nullptr);
			throw;
		}
	}
	return 0;
}

long syscall_context::prepare_socket_storage_owner(int map_fd, int socket_fd,
						 uint64_t cookie)
{
	if (getpid() != socket_storage_owner_pid) {
		errno = EOPNOTSUPP;
		return -1;
	}
	std::lock_guard lock(socket_storage_mutex);
	shm_write_window_guard window(shm_holder.global_shared_memory);
	auto *map = std::get_if<bpf_map_handler>(
		&shm_holder.global_shared_memory.get_handler(map_fd));
	if (!map || !map->socket_storage_impl()) return 0;
	auto *watch = refresh_socket_storage_owners(map->socket_storage_impl());
	if (!watch || ensure_socket_storage_watch(*watch, socket_fd, cookie) < 0)
		return -1;
	return map->attr.value_size;
}

long syscall_context::socket_storage_operation(int command,
					       const union bpf_attr *attr)
{
	if (getpid() != socket_storage_owner_pid)
		return orig_syscall_fn(SYS_bpf, command, attr, sizeof(*attr));
	if ((command == BPF_MAP_LOOKUP_ELEM && attr->flags) ||
	    (command == BPF_MAP_UPDATE_ELEM && (attr->flags & BPF_F_LOCK)) ||
	    (command == BPF_MAP_LOOKUP_AND_DELETE_ELEM && attr->flags) ||
	    ((command == BPF_MAP_DELETE_ELEM ||
	      command == BPF_MAP_GET_NEXT_KEY) &&
	     attr->flags)) {
		errno = EINVAL;
		return -1;
	}
	int socket_fd = 0;
	if ((command != BPF_MAP_GET_NEXT_KEY || attr->key) &&
	    !user_copy(orig_syscall_fn, &socket_fd, attr->key,
		       sizeof(socket_fd), false))
		return -1;
	if (command == BPF_MAP_GET_NEXT_KEY ||
	    command == BPF_MAP_LOOKUP_AND_DELETE_ELEM) {
		errno = 524; // Kernel ENOTSUPP, distinct from libc EOPNOTSUPP.
		return -1;
	}
	std::lock_guard lock(socket_storage_mutex);
	shm_write_window_guard window(shm_holder.global_shared_memory);
	auto *map = std::get_if<bpf_map_handler>(
		&shm_holder.global_shared_memory.get_handler(attr->map_fd));
	if (!map || !map->socket_storage_impl()) {
		errno = EBADF;
		return -1;
	}
	auto *storage = map->socket_storage_impl();
	std::vector<uint8_t> input;
	if (command == BPF_MAP_UPDATE_ELEM) {
		input.resize(map->attr.value_size);
		if (!user_copy(orig_syscall_fn, input.data(), attr->value,
			       input.size(), false))
			return -1;
	}
	uint64_t cookie = 0;
	socklen_t length = sizeof(cookie);
	if (orig_syscall_fn(SYS_getsockopt, socket_fd, SOL_SOCKET, SO_COOKIE,
			    &cookie, &length) < 0)
		return -1;
	if (command == BPF_MAP_UPDATE_ELEM && attr->flags > BPF_EXIST) {
		errno = EINVAL;
		return -1;
	}
	auto it = socket_storage_watches.find(storage);
	if (it == socket_storage_watches.end() &&
	    command != BPF_MAP_UPDATE_ELEM) {
		if (command == BPF_MAP_DELETE_ELEM)
			return storage->elem_delete(&cookie, true);
		auto *value = storage->elem_lookup(&cookie);
		if (!value) {
			errno = ENOENT;
			return -1;
		}
		return user_copy(orig_syscall_fn, value, attr->value,
				 map->attr.value_size, true) ?
			       0 :
			       -1;
	}
	if (command == BPF_MAP_UPDATE_ELEM && attr->flags == BPF_EXIST &&
	    !storage->elem_lookup(&cookie)) {
		errno = ENOENT;
		return -1;
	}
	auto *owners = refresh_socket_storage_owners(storage);
	if (!owners) return -1;
	auto &watch = *owners;
	int saved;
	if (command == BPF_MAP_LOOKUP_ELEM) {
		auto *value = storage->elem_lookup(&cookie);
		if (!value) {
			errno = ENOENT;
			return -1;
		}
		return user_copy(orig_syscall_fn, value, attr->value,
				 map->attr.value_size, true) ?
			       0 :
			       -1;
	}
	if (command == BPF_MAP_DELETE_ELEM)
		return storage->elem_delete(&cookie, true);
	int registration = ensure_socket_storage_watch(watch, socket_fd, cookie);
	if (registration < 0) return -1;
	bool added = registration > 0;
	long result =
		storage->elem_update(&cookie, input.data(), attr->flags, true);
	if (result < 0) {
		saved = errno == E2BIG ? ENOMEM : errno;
		if (added) {
			orig_epoll_ctl_fn(watch.epoll_fd, EPOLL_CTL_DEL,
					  socket_fd, nullptr);
			watch.cookies.erase(cookie);
		}
		errno = saved;
	}
	return result;
}

void syscall_context::release_socket_storage_watches(bool all)
{
	int saved_errno = errno;
	auto *manager =
		all ? nullptr : shm_holder.global_shared_memory.get_manager();
	for (auto it = socket_storage_watches.begin();
	     it != socket_storage_watches.end();) {
		bool live = false;
		if (!all && manager)
			for (size_t fd = 0; fd < manager->size(); ++fd) {
				auto *map = std::get_if<bpf_map_handler>(
					&manager->get_handler(fd));
				if (map &&
				    map->socket_storage_impl() == it->first) {
					live = true;
					break;
				}
			}
		if (live) {
			++it;
			continue;
		}
		orig_close_fn(it->second.epoll_fd);
		it = socket_storage_watches.erase(it);
	}
	errno = saved_errno;
}
#endif
