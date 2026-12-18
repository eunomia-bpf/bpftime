/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_shm.hpp"
#include <ebpf-vm.h>
#include "handler/perf_event_handler.hpp"
#include "spdlog/spdlog.h"
#include <bpftime_shm_internal.hpp>
#include <cstdio>
#if __linux__
#include <sys/epoll.h>
#elif __APPLE__
#include "bpftime_epoll.h"
#endif
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>
#include <variant>
#include <fstream>
#include <json.hpp>
#include "bpftime_shm_json.hpp"
#ifdef ENABLE_BPFTIME_VERIFIER
#include <bpftime-verifier.hpp>
#endif
#include <charconv>
#include <climits>
#include <limits>
#include <new>
#include <set>
#include <type_traits>

using namespace bpftime;
using json = nlohmann::json;
using namespace std;

static json bpf_map_attr_to_json(const bpf_map_attr &attr)
{
	json j;
	j["map_type"] = attr.type;
	j["key_size"] = attr.key_size;
	j["value_size"] = attr.value_size;
	j["max_entries"] = attr.max_ents;
	j["flags"] = attr.flags;
	j["ifindex"] = attr.ifindex;
	j["btf_vmlinux_value_type_id"] = attr.btf_vmlinux_value_type_id;
	j["btf_id"] = attr.btf_id;
	j["btf_key_type_id"] = attr.btf_key_type_id;
	j["btf_value_type_id"] = attr.btf_value_type_id;
	j["map_extra"] = attr.map_extra;

	j["kernel_bpf_map_id"] = attr.kernel_bpf_map_id;
	return j;
}

static json
bpf_perf_event_handler_attr_to_json(const bpf_perf_event_handler &handler)
{
	json j;
	j["type"] = handler.type;
	if (const auto *data = std::get_if<uprobe_perf_event_data>(&handler.data)) {
		j["data_type"] = "uprobe_perf_event_data";
		j["offset"] = data->offset;
		j["pid"] = data->pid;
		j["ref_ctr_off"] = data->ref_ctr_off;
		j["_module_name"] = data->_module_name;
	} else if (const auto *data =
			   std::get_if<tracepoint_perf_event_data>(&handler.data)) {
		j["data_type"] = "tracepoint_perf_event_data";
		j["pid"] = data->pid;
		j["tracepoint_id"] = data->tracepoint_id;
	} else if (auto *data = handler.try_get_software_perf_data()) {
		j["data_type"] = "software_perf_event_shared_ptr";
		j["cpu"] = data->cpu;
		j["config"] = data->config;
		j["sample_type"] = data->sample_type;
	}

	return j;
}

namespace
{
// JSON is a portable definition graph, not a live-memory checkpoint.
// Callers must quiesce the registry until the import completes.
struct parse_error {
	int code = 0;
	std::string message;
};

struct json_reader {
	parse_error &err;

	bool fail(std::string message, int code = EINVAL)
	{
		err = { code, std::move(message) };
		return false;
	}

	const json *field(const json &object, const char *key)
	{
		if (!object.is_object()) {
			fail("expected a JSON object");
			return nullptr;
		}
		auto it = object.find(key);
		if (it == object.end()) {
			fail(std::string("missing key: ") + key);
			return nullptr;
		}
		return &(*it);
	}

	template <typename T> bool integer(const json &value, T &out)
	{
		static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>);
		if (!value.is_number_integer())
			return fail("expected an integer");
		if (value.is_number_unsigned()) {
			auto n = value.get<uint64_t>();
			if (n > static_cast<uint64_t>(std::numeric_limits<T>::max()))
				return fail("integer is out of range");
			out = static_cast<T>(n);
			return true;
		}
		auto n = value.get<int64_t>();
		if constexpr (std::is_unsigned_v<T>) {
			if (n < 0 || static_cast<uint64_t>(n) >
					     std::numeric_limits<T>::max())
				return fail("integer is out of range");
		} else if (n < std::numeric_limits<T>::min() ||
			   n > std::numeric_limits<T>::max()) {
			return fail("integer is out of range");
		}
		out = static_cast<T>(n);
		return true;
	}

	template <typename T> bool req(const json &obj, const char *key, T &out)
	{
		const json *f = field(obj, key);
		return f && integer(*f, out);
	}

	template <typename T>
	bool opt(const json &obj, const char *key, T def, T &out)
	{
		if (!obj.is_object())
			return fail("expected a JSON object");
		auto it = obj.find(key);
		if (it == obj.end()) {
			out = def;
			return true;
		}
		return integer(*it, out);
	}

	bool str(const json &obj, const char *key, std::string &out)
	{
		const json *f = field(obj, key);
		if (!f)
			return false;
		if (!f->is_string())
			return fail(std::string("expected a string for ") + key);
		const auto &v = f->get_ref<const std::string &>();
		if (v.find('\0') != std::string::npos)
			return fail(std::string(key) + " contains a NUL byte");
		out = v;
		return true;
	}

	bool flag(const json &obj, const char *key, bool &out)
	{
		const json *f = field(obj, key);
		if (!f)
			return false;
		if (!f->is_boolean())
			return fail("expected a boolean");
		out = f->get<bool>();
		return true;
	}

	bool descriptor(const std::string &key, int &out)
	{
		if (key.empty() || (key.size() > 1 && key[0] == '0') ||
		    !std::all_of(key.begin(), key.end(),
				 [](char c) { return c >= '0' && c <= '9'; }))
			return fail("handler key must be a canonical nonnegative decimal fd");
		int fd = -1;
		auto res = std::from_chars(key.data(), key.data() + key.size(), fd);
		if (res.ec != std::errc{} || res.ptr != key.data() + key.size())
			return fail("handler fd is out of range");
		if (fd <= STDERR_FILENO)
			return fail("handler fd is reserved for standard streams: " + key);
		out = fd;
		return true;
	}
};

template <typename Input>
bool parse_document(Input &&input, json &out, parse_error &err)
{
	json_reader r{ err };
	std::vector<std::set<std::string>> object_keys;
	out = json::parse(
		std::forward<Input>(input),
		[&](int depth, json::parse_event_t event, json &value) {
			if (err.code != 0)
				return false;
			if (depth > 64)
				return r.fail("JSON nesting is too deep");
			if (event == json::parse_event_t::object_start) {
				object_keys.emplace_back();
			} else if (event == json::parse_event_t::key) {
				if (object_keys.empty() || !value.is_string() ||
				    !object_keys.back()
					     .insert(value.get_ref<const std::string &>())
					     .second)
					return r.fail("duplicate JSON object key");
			} else if (event == json::parse_event_t::object_end &&
				   !object_keys.empty()) {
				object_keys.pop_back();
			}
			return true;
		},
		/*allow_exceptions=*/false);
	if (err.code != 0)
		return false;
	return out.is_discarded() ? r.fail("invalid JSON syntax") : true;
}

struct map_definition {
	std::string name;
	bpf_map_attr attr;
};
struct program_definition {
	std::string name;
	int type;
	std::vector<ebpf_inst> insns;
	std::vector<int> legacy_targets;
};
struct perf_definition {
	int type;
	bool enabled;
	std::string name;
	uint64_t offset = 0;
	size_t ref_ctr_off = 0;
	int pid = 0;
	int cpu = 0;
	int32_t tracepoint_id = 0;
	int32_t sample_type = 0;
	int64_t config = 0;
};
struct link_definition {
	int prog_fd;
	int target_fd;
};
using definition = std::variant<map_definition, program_definition,
				perf_definition, link_definition>;
using import_plan = std::map<int, definition>;

// Only implementations owned by the segment can be staged here. Restoration
// of GPU, kernel-backed and custom maps is a separate compatibility decision.
bool validate_import_map(const bpf_map_attr &attr, json_reader &r)
{
	switch (static_cast<bpf_map_type>(attr.type)) {
	case bpf_map_type::BPF_MAP_TYPE_HASH:
	case bpf_map_type::BPF_MAP_TYPE_ARRAY:
	case bpf_map_type::BPF_MAP_TYPE_PERF_EVENT_ARRAY:
	case bpf_map_type::BPF_MAP_TYPE_PERCPU_HASH:
	case bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY:
	case bpf_map_type::BPF_MAP_TYPE_LRU_HASH:
	case bpf_map_type::BPF_MAP_TYPE_LPM_TRIE:
	case bpf_map_type::BPF_MAP_TYPE_ARRAY_OF_MAPS:
	case bpf_map_type::BPF_MAP_TYPE_QUEUE:
	case bpf_map_type::BPF_MAP_TYPE_STACK:
	case bpf_map_type::BPF_MAP_TYPE_RINGBUF:
	case bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER:
		break;
#ifdef BPFTIME_BUILD_WITH_LIBBPF
	case bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY:
	case bpf_map_type::BPF_MAP_TYPE_STACK_TRACE:
		break;
#endif
	default:
		return r.fail("map type cannot be restored transactionally by this build: " +
			      std::to_string(attr.type));
	}
	const auto type = static_cast<bpf_map_type>(attr.type);
	if (attr.max_ents == 0)
		return r.fail("map max_entries must be positive");
	if (type == bpf_map_type::BPF_MAP_TYPE_RINGBUF) {
		if (attr.key_size || attr.value_size || (attr.max_ents & (attr.max_ents - 1)))
			return r.fail("ring buffer requires zero key/value sizes and power-of-two capacity");
		const auto page_size = sysconf(_SC_PAGESIZE);
		if (page_size <= 0 ||
		    2 * static_cast<uint64_t>(page_size) + 2 * static_cast<uint64_t>(attr.max_ents) > UINT32_MAX)
			return r.fail("ring buffer dimensions overflow implementation size arithmetic");
		return true;
	}
	if (attr.value_size == 0)
		return r.fail("map value_size must be positive");
	const bool no_key = type == bpf_map_type::BPF_MAP_TYPE_QUEUE ||
			    type == bpf_map_type::BPF_MAP_TYPE_STACK ||
			    type == bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER;
	if ((no_key && attr.key_size != 0) || (!no_key && attr.key_size == 0))
		return r.fail("invalid map key_size");
	if ((type == bpf_map_type::BPF_MAP_TYPE_ARRAY ||
	     type == bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY ||
	     type == bpf_map_type::BPF_MAP_TYPE_PERF_EVENT_ARRAY ||
	     type == bpf_map_type::BPF_MAP_TYPE_ARRAY_OF_MAPS ||
	     type == bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY) &&
	    attr.key_size != sizeof(uint32_t))
		return r.fail("array map key_size must be four");
	if ((type == bpf_map_type::BPF_MAP_TYPE_ARRAY_OF_MAPS ||
	     type == bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY ||
	     type == bpf_map_type::BPF_MAP_TYPE_PERF_EVENT_ARRAY) &&
	    attr.value_size != sizeof(uint32_t))
		return r.fail("fd array map value_size must be four");
	if (type == bpf_map_type::BPF_MAP_TYPE_LPM_TRIE &&
	    (attr.key_size <= sizeof(uint32_t) || attr.key_size > sizeof(uint32_t) + 256))
		return r.fail("LPM trie key must include a prefix and 1..256 address bytes");
	if (type == bpf_map_type::BPF_MAP_TYPE_STACK_TRACE &&
	    (attr.key_size != sizeof(uint32_t) || attr.value_size % sizeof(uint64_t)))
		return r.fail("stack trace map requires a four-byte key and eight-byte value stride");

	// Check the arithmetic actually used by each implementation, not a
	// hypothetical dense key/value allocation for every map. Bloom filters,
	// sparse maps, and lazy kernel wrappers do not allocate max_entries values.
	uint64_t cpu_count = 1;
	if (type == bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY ||
	    type == bpf_map_type::BPF_MAP_TYPE_PERCPU_HASH) {
		auto count = sysconf(_SC_NPROCESSORS_ONLN);
		if (count <= 0 || static_cast<uint64_t>(count) > INT_MAX)
			return r.fail("cannot determine per-CPU map size");
		cpu_count = static_cast<uint64_t>(count);
	}
	auto checked_product = [&](uint64_t count, uint64_t stride, uint64_t limit) {
		return (stride > limit || count > limit / stride) ?
			       r.fail("map dimensions overflow implementation size arithmetic") :
			       true;
	};
	switch (type) {
	case bpf_map_type::BPF_MAP_TYPE_ARRAY:
	case bpf_map_type::BPF_MAP_TYPE_ARRAY_OF_MAPS:
	case bpf_map_type::BPF_MAP_TYPE_QUEUE:
	case bpf_map_type::BPF_MAP_TYPE_STACK:
		return checked_product(attr.max_ents, attr.value_size, UINT32_MAX);
	case bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY:
		return checked_product(cpu_count, attr.value_size, UINT32_MAX) &&
		       checked_product(attr.max_ents, cpu_count * attr.value_size, UINT32_MAX);
	case bpf_map_type::BPF_MAP_TYPE_PERCPU_HASH:
		return checked_product(cpu_count, attr.value_size, UINT32_MAX);
	case bpf_map_type::BPF_MAP_TYPE_HASH:
#ifndef BPFTIME_USE_VAR_HASH_MAP
		// fix_size_hash_map_impl stores the rounded bucket count as uint32_t.
		// The largest prime it can represent is 2^32 - 5.
		if (attr.max_ents > UINT32_MAX - 4)
			return r.fail("fixed hash rounded bucket count exceeds uint32_t");
		// The fixed hash rounds its bucket count up to a prime. Twice the
		// requested count bounds that rounding without repeating its search.
		return checked_product(2 * static_cast<uint64_t>(attr.max_ents),
				       4 + static_cast<uint64_t>(attr.key_size) + attr.value_size,
				       std::numeric_limits<size_t>::max());
#else
		return true;
#endif
	case bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER: {
		const uint64_t hashes = (attr.map_extra & 0xf) ? (attr.map_extra & 0xf) : 5;
		return checked_product(attr.max_ents, hashes * 7, std::numeric_limits<size_t>::max());
	}
	default:
		return true; // The remaining constructors use checked containers or lazy state.
	}
}

bool decode_map(const json &j, bpf_map_attr &a, json_reader &r)
{
	a = bpf_map_attr{};
	return r.req(j, "map_type", a.type) && r.req(j, "key_size", a.key_size) &&
	       r.req(j, "value_size", a.value_size) && r.req(j, "max_entries", a.max_ents) &&
	       r.opt<uint64_t>(j, "flags", 0, a.flags) &&
	       r.opt<uint32_t>(j, "ifindex", 0, a.ifindex) &&
	       r.opt<uint32_t>(j, "btf_vmlinux_value_type_id", 0, a.btf_vmlinux_value_type_id) &&
	       r.opt<uint32_t>(j, "btf_id", 0, a.btf_id) &&
	       r.opt<uint32_t>(j, "btf_key_type_id", 0, a.btf_key_type_id) &&
	       r.opt<uint32_t>(j, "btf_value_type_id", 0, a.btf_value_type_id) &&
	       r.opt<uint64_t>(j, "map_extra", 0, a.map_extra) &&
	       r.opt<uint32_t>(j, "kernel_bpf_map_id", 0, a.kernel_bpf_map_id);
}

bool decode_perf(const json &value, const json &a, perf_definition &p,
		 json_reader &r)
{
	p = perf_definition{};
	if (!r.req(a, "type", p.type) || !r.flag(value, "enabled", p.enabled))
		return false;
	const char *expected_data_type;
	switch (static_cast<bpf_event_type>(p.type)) {
	case bpf_event_type::BPF_TYPE_UPROBE:
	case bpf_event_type::BPF_TYPE_URETPROBE:
	case bpf_event_type::BPF_TYPE_UPROBE_OVERRIDE:
		expected_data_type = "uprobe_perf_event_data";
		if (!r.req(a, "pid", p.pid) || !r.req(a, "offset", p.offset) ||
		    !r.opt<size_t>(a, "ref_ctr_off", 0, p.ref_ctr_off) ||
		    !r.str(a, "_module_name", p.name))
			return false;
		break;
	case bpf_event_type::PERF_TYPE_TRACEPOINT:
		expected_data_type = "tracepoint_perf_event_data";
		if (!r.req(a, "pid", p.pid) || !r.req(a, "tracepoint_id", p.tracepoint_id))
			return false;
		break;
	case bpf_event_type::PERF_TYPE_SOFTWARE:
		expected_data_type = "software_perf_event_shared_ptr";
		if (!r.req(a, "cpu", p.cpu) || !r.req(a, "sample_type", p.sample_type) ||
		    !r.req(a, "config", p.config))
			return false;
		break;
	default:
		return r.fail("unsupported perf event type");
	}
	if (a.contains("data_type")) {
		std::string data_type;
		if (!r.str(a, "data_type", data_type))
			return false;
		if (data_type != expected_data_type)
			return r.fail("perf event type and data_type disagree");
	}
	return true;
}

bool decode_handler(const json &value, definition &out, json_reader &r)
{
	std::string type;
	if (!r.str(value, "type", type))
		return false;
	if (type == "epoll_handler" || type == "memfd_handler")
		return r.fail("handler metadata is export-only: " + type);
	const json *attr_ptr = r.field(value, "attr");
	if (!attr_ptr || !attr_ptr->is_object())
		return attr_ptr ? r.fail("handler attr must be an object") : false;
	const auto &a = *attr_ptr;
	if (type == "bpf_map_handler") {
		bpf_map_attr attr;
		std::string name;
		if (!decode_map(a, attr, r) || !r.str(value, "name", name) ||
		    !validate_import_map(attr, r))
			return false;
		out = map_definition{ std::move(name), attr };
		return true;
	}
	if (type == "bpf_prog_handler") {
		program_definition p;
		std::string hex;
		size_t count = 0;
		if (!r.str(value, "name", p.name) || !r.req(a, "type", p.type))
			return false;
		if (p.type < 0)
			return r.fail("program type must be nonnegative");
		if (!r.str(a, "insns", hex) || !r.req(a, "cnt", count))
			return false;
		if (hex.size() % (2 * sizeof(ebpf_inst)) ||
		    count != hex.size() / (2 * sizeof(ebpf_inst)))
			return r.fail("instruction count and bytecode length disagree");
		p.insns.resize(count);
		if (hex_string_to_buffer(hex, reinterpret_cast<unsigned char *>(p.insns.data()),
					 count * sizeof(ebpf_inst)) < 0)
			return r.fail("invalid instruction hex");
		if (auto it = a.find("attach_fds"); it != a.end()) {
			if (!it->is_array())
				return r.fail("attach_fds must be an array");
			for (const auto &fd : *it) {
				int target = 0;
				if (!r.integer(fd, target))
					return false;
				if (target < 0)
					return r.fail("negative attach fd");
				p.legacy_targets.push_back(target);
			}
		}
		out = std::move(p);
		return true;
	}
	if (type == "bpf_perf_event_handler") {
		perf_definition p;
		if (!decode_perf(value, a, p, r))
			return false;
		out = std::move(p);
		return true;
	}
	if (type == "bpf_link_handler") {
		link_definition link{};
		if (!r.req(a, "prog_fd", link.prog_fd) || !r.req(a, "target_fd", link.target_fd))
			return false;
		out = link;
		return true;
	}
	return r.fail("unsupported handler type: " + type);
}

bool decode_document(const json &document, const handler_manager &manager,
		     import_plan &plan, parse_error &err)
{
	json_reader r{ err };
	if (document.is_null())
		return true; // Legacy empty exports used null rather than {}.
	if (!document.is_object())
		return r.fail("JSON root must be an fd-keyed object");
	for (const auto &[key, value] : document.items()) {
		int fd = -1;
		if (!r.descriptor(key, fd))
			return false;
		if (static_cast<size_t>(fd) >= manager.size())
			return r.fail("handler fd exceeds registry capacity: " + key);
		if (manager.is_allocated(fd))
			return r.fail("handler fd is already occupied: " + key);
		definition def;
		if (!decode_handler(value, def, r)) {
			err.message = "handler " + key + ": " + err.message;
			return false;
		}
		plan.emplace(fd, std::move(def));
	}
	// Reserve explicit ids before translating the old program attach_fds
	// representation into links. Do not allocate OS fds or duplicate an
	// explicit link that already represents the same attachment.
	std::set<std::pair<int, int>> links;
	for (const auto &[fd, value] : plan)
		if (const auto *l = std::get_if<link_definition>(&value))
			links.emplace(l->prog_fd, l->target_fd);
	std::vector<std::pair<int, int>> legacy_links;
	for (const auto &[fd, value] : plan)
		if (const auto *p = std::get_if<program_definition>(&value))
			for (int target : p->legacy_targets)
				if (links.emplace(fd, target).second)
					legacy_links.emplace_back(fd, target);
	// Avoid standard handler slots. These are shared IDs, not OS-fd
	// reservations; unlike open_fake_fd(), this cannot prevent collisions
	// with ordinary host descriptors in this or another process.
	int next = STDERR_FILENO + 1;
	for (auto [prog, target] : legacy_links) {
		while (static_cast<size_t>(next) < manager.size() &&
		       (plan.count(next) || manager.is_allocated(next)))
			++next;
		if (static_cast<size_t>(next) >= manager.size())
			return r.fail("no free handler slot for legacy attachment");
		plan.emplace(next++, link_definition{ prog, target });
	}
	auto is_type = [&](int fd, bool program) {
		if (fd <= STDERR_FILENO || static_cast<size_t>(fd) >= manager.size())
			return false;
		if (auto it = plan.find(fd); it != plan.end())
			return program ? std::holds_alternative<program_definition>(it->second) :
					 std::holds_alternative<perf_definition>(it->second);
		const auto &existing = manager.get_handler(fd);
		return program ? std::holds_alternative<bpf_prog_handler>(existing) :
				 std::holds_alternative<bpf_perf_event_handler>(existing);
	};
	for (const auto &[fd, value] : plan)
		if (const auto *l = std::get_if<link_definition>(&value))
			if (!is_type(l->prog_fd, true) || !is_type(l->target_fd, false))
				return r.fail("link " + std::to_string(fd) +
					      " must reference a program and a perf event");
	return true;
}

int fail_import(const char *operation, const char *target,
		const parse_error &err)
{
	if (!err.message.empty()) {
		SPDLOG_ERROR("JSON {} {} failed: {}", operation,
			     target ? target : "(null)", err.message);
	}
	// Preserve errno at the outer POSIX -1 boundary for callers/tests
	// checking ENOMEM on shared-memory exhaustion.
	errno = err.code ? err.code : EIO;
	return -1;
}
} // namespace

namespace bpftime
{
// The only code with access to the segment allocator is the transaction.
// Decoding/validation owns ordinary C++ values and cannot change shared state.
class shm_json_import {
	bpftime_shm &shm;
	std::optional<shm_write_window_guard> write_window;
	std::vector<std::pair<int, handler_variant>> staged;
	size_t published_count = 0;
	bool committed = false;

	void discard_handler(int fd)
	{
		auto &handlers = shm.manager->handlers;
		if (fd < 0 || static_cast<size_t>(fd) >= handlers.size())
			return;
		if (auto *map = std::get_if<bpf_map_handler>(&handlers[fd]))
			map->map_free(shm.segment);
		handlers[fd] = unused_handler{};
	}
	int install_prepared_handlers()
	{
		auto &handlers = shm.manager->handlers;
		for (const auto &[fd, handler] : staged) {
			if (fd < 0 || static_cast<size_t>(fd) >= handlers.size())
				return -ENOSPC;
			if (shm.manager->is_allocated(fd))
				return -EEXIST;
			if (std::holds_alternative<unused_handler>(handler))
				return -EINVAL;
		}
		for (auto &[fd, handler] : staged) {
			++published_count;
			handlers[fd] = std::move(handler);
		}
		return 0;
	}
public:
	explicit shm_json_import(bpftime_shm &shm) : shm(shm) {}
	~shm_json_import()
	{
		if (!committed)
			for (size_t i = 0; i < published_count; ++i)
				discard_handler(staged[i].first);
		for (auto &[fd, handler] : staged)
			if (auto *map = std::get_if<bpf_map_handler>(&handler))
				map->map_free(shm.segment);
	}
	bool apply(const json &document, parse_error &err)
	{
		json_reader r{ err };
		if (!shm.manager)
			return r.fail("no handler manager in shared memory");
		import_plan plan;
		if (!decode_document(document, *shm.manager, plan, err))
			return false;
		staged.reserve(plan.size());
		write_window.emplace(shm);
#ifdef ENABLE_BPFTIME_VERIFIER
		std::optional<std::map<int, verifier::BpftimeMapDescriptor>> descriptors;
#endif
		for (const auto &[fd, value] : plan) {
			if (const auto *d = std::get_if<map_definition>(&value)) {
				flat_shm_clear_oom();
				staged.emplace_back(fd, bpf_map_handler(fd, d->name.c_str(), shm.segment, d->attr));
				if (flat_shm_consume_oom())
					return r.fail("out of shared memory for map at fd " + std::to_string(fd), ENOMEM);
				// Register ownership before map_init so cleanup runs on failure.
				auto *map = std::get_if<bpf_map_handler>(&staged.back().second);
				if (!map)
					return r.fail("failed to initialize map at fd " + std::to_string(fd));
				if (int rc = map->map_init(shm.segment); rc < 0)
					return r.fail("failed to initialize map at fd " + std::to_string(fd),
						      rc == -ENOMEM ? ENOMEM : EINVAL);
#ifdef ENABLE_BPFTIME_VERIFIER
				if (!descriptors)
					descriptors.emplace(verifier::get_map_descriptors());
				(*descriptors)[fd] = verifier::BpftimeMapDescriptor{
					.original_fd = fd,
					.type = static_cast<uint32_t>(d->attr.type),
					.key_size = d->attr.key_size,
					.value_size = d->attr.value_size,
					.max_entries = d->attr.max_ents,
					.inner_map_fd = static_cast<unsigned int>(-1)
				};
#endif
			} else if (const auto *d = std::get_if<program_definition>(&value)) {
				staged.emplace_back(fd, bpf_prog_handler(shm.segment, d->insns.data(),
									 d->insns.size(), d->name.c_str(), d->type));
			} else if (const auto *d = std::get_if<perf_definition>(&value)) {
				const auto type = static_cast<bpf_event_type>(d->type);
				if (type == bpf_event_type::BPF_TYPE_UPROBE ||
				    type == bpf_event_type::BPF_TYPE_URETPROBE ||
				    type == bpf_event_type::BPF_TYPE_UPROBE_OVERRIDE) {
					staged.emplace_back(fd, bpf_perf_event_handler(type, d->offset, d->pid,
										       d->name.c_str(), shm.segment, d->enabled));
					if (auto *h = std::get_if<bpf_perf_event_handler>(&staged.back().second))
						if (auto *u = std::get_if<uprobe_perf_event_data>(&h->data))
							u->ref_ctr_off = d->ref_ctr_off;
				} else if (type == bpf_event_type::PERF_TYPE_TRACEPOINT) {
					staged.emplace_back(fd, bpf_perf_event_handler(d->pid, d->tracepoint_id, shm.segment));
				} else if (type == bpf_event_type::PERF_TYPE_SOFTWARE) {
					staged.emplace_back(fd, bpf_perf_event_handler(d->cpu, d->sample_type, d->config, shm.segment));
				} else {
					return r.fail("unsupported perf event type");
				}
				if (auto *h = std::get_if<bpf_perf_event_handler>(&staged.back().second))
					h->enabled = d->enabled;
			} else if (const auto *d = std::get_if<link_definition>(&value)) {
				bpf_link_create_args args{};
				args.prog_fd = d->prog_fd;
				args.target_fd = d->target_fd;
				staged.emplace_back(fd, bpf_link_handler(args));
			}
		}
		if (install_prepared_handlers() < 0)
			return r.fail("handler slots changed before import commit");
#ifdef ENABLE_BPFTIME_VERIFIER
		// This setter prepares a replacement and swaps only after all
		// allocation succeeds. If it throws, only our new handlers roll back.
		if (descriptors)
			verifier::set_map_descriptors(*descriptors);
#endif
		committed = true;
		return true;
	}
};

static int apply_json_import(bpftime_shm &shm, const char *operation,
			     const char *target, const json &document)
{
	parse_error err;
	try {
		shm_json_import transaction(shm);
		if (!transaction.apply(document, err))
			return fail_import(operation, target, err);
		return 0;
	} catch (const std::bad_alloc &) {
		err.code = ENOMEM;
	}
	return fail_import(operation, target, err);
}

int bpftime_import_shm_handler_from_json(bpftime_shm &shm, int fd,
					 const char *text)
{
	parse_error err;
	if (!text || fd < 0)
		return fail_import("load", "handler", { EINVAL, "invalid handler fd or JSON pointer" });
	json value;
	if (!parse_document(text, value, err))
		return fail_import("load", "handler", err);
	return apply_json_import(shm, "load", "handler",
				 json{ { std::to_string(fd), std::move(value) } });
}

int bpftime_import_shm_from_json(bpftime_shm &shm, const char *filename)
{
	parse_error err;
	if (!filename)
		return fail_import("import", filename, { EINVAL, "null JSON input filename" });
	std::ifstream file(filename);
	if (!file.is_open())
		return fail_import("import", filename, { errno ? errno : EIO, "open JSON import failed" });
	json document;
	if (!parse_document(file, document, err) || file.bad()) {
		if (file.bad())
			err = { errno ? errno : EIO, "read JSON import failed" };
		return fail_import("import", filename, err);
	}
	return apply_json_import(shm, "import", filename, document);
}

} // namespace bpftime

extern "C" int bpftime_import_global_shm_from_json(const char *filename)
{
	if (!bpftime_global_shm_is_initialized()) {
		SPDLOG_ERROR("Global shared memory is not initialized");
		errno = ENODEV;
		return -1;
	}
	return bpftime::bpftime_import_shm_from_json(
		shm_holder.global_shared_memory, filename);
}

extern "C" int bpftime_import_shm_handler_from_json(int fd, const char *text)
{
	if (!bpftime_global_shm_is_initialized()) {
		SPDLOG_ERROR("Global shared memory is not initialized");
		errno = ENODEV;
		return -1;
	}
	return bpftime::bpftime_import_shm_handler_from_json(
		shm_holder.global_shared_memory, fd, text);
}

extern "C" int bpftime_export_global_shm_to_json(const char *filename)
{
	return bpftime_export_shm_to_json(shm_holder.global_shared_memory,
					  filename);
}

// Write every byte of payload, retrying on EINTR and short writes.
static int write_all(int fd, const std::string &payload)
{
	for (std::size_t off = 0; off < payload.size();) {
		ssize_t n = ::write(fd, payload.data() + off,
				    payload.size() - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return n == 0 ? -EIO : -errno;
		off += static_cast<std::size_t>(n);
	}
	return 0;
}

int bpftime::bpftime_export_shm_to_json(const bpftime_shm &shm,
					const char *filename)
{
	json j;
	if (filename == nullptr || filename[0] == '\0') {
		SPDLOG_ERROR("Invalid JSON export filename");
		return -1;
	}
	const handler_manager *manager = shm.get_manager();
	if (!manager) {
		SPDLOG_ERROR("No manager found in the shared memory");
		return -1;
	}
	for (std::size_t i = 0; i < manager->size(); i++) {
		// skip uninitialized handlers
		if (!manager->is_allocated(i)) {
			continue;
		}
		auto &handler = manager->get_handler(i);
		// load the bpf prog
		if (const auto *prog_handler =
			    std::get_if<bpf_prog_handler>(&handler)) {
			const ebpf_inst *insns = prog_handler->insns.data();
			size_t cnt = prog_handler->insns.size();
			const char *name = prog_handler->name.c_str();
			// record the prog into json, key is the index of the
			// prog
			json attr = { { "type", prog_handler->type },
				      { "insns",
					buffer_to_hex_string(
						(const unsigned char *)insns,
						sizeof(ebpf_inst) * cnt) },
				      { "cnt", cnt } };
			j[std::to_string(i)] =
				json{ { "type", "bpf_prog_handler" },
				      { "attr", attr },
				      { "name", name } };
			// append attach fds to the json
			SPDLOG_INFO("find prog fd={} name={}", i,
				    prog_handler->name);
		} else if (const auto *map_handler =
				   std::get_if<bpf_map_handler>(&handler)) {
			const char *name = map_handler->name.c_str();
			SPDLOG_INFO("bpf_map_handler name={} found at {}", name,
				    i);
			bpf_map_attr attr = map_handler->attr;
			j[std::to_string(i)] = { { "type", "bpf_map_handler" },
						 { "name", name },
						 { "attr", bpf_map_attr_to_json(
								   attr) } };
		} else if (const auto *perf_handler =
				   std::get_if<bpf_perf_event_handler>(
					   &handler)) {
			j[std::to_string(i)] = {
				{ "type", "bpf_perf_event_handler" },
				{ "attr", bpf_perf_event_handler_attr_to_json(
						  *perf_handler) },
				{ "enabled", perf_handler->enabled }
			};
			SPDLOG_INFO("bpf_perf_event_handler found at {}", i);
		} else if (const auto *h =
				   std::get_if<bpf_link_handler>(&handler)) {
			j[std::to_string(i)] = {
				{ "type", "bpf_link_handler" },
				{ "attr",
				  { { "prog_fd", h->prog_id },
				    { "target_fd", h->attach_target_id } } }
			};
			SPDLOG_INFO(
				"bpf_link_handler found at {}，link {} -> {}",
				i, h->args.prog_fd, h->args.target_fd);
		} else {
			SPDLOG_ERROR("Unsupported handler type {}",
				     handler.index());
			return -1;
		}
	}
	// Serialize in memory so a failure never truncates the target.
	const std::string payload = j.dump(4);
	// Export through a symlink's target; the link itself must survive.
	std::string target = filename;
	bool dangling_link = false;
	struct stat st {};
	if (::lstat(filename, &st) == 0 && S_ISLNK(st.st_mode)) {
		char *rp = ::realpath(filename, nullptr);
		if (rp)
			target = rp;
		else if (errno == ENOENT)
			dangling_link = true;
		else {
			SPDLOG_ERROR("Failed to resolve {}: {}", filename,
				     strerror(errno));
			return -1;
		}
		::free(rp);
	}
	const bool exists = ::stat(filename, &st) == 0;
	if (exists && S_ISDIR(st.st_mode)) {
		SPDLOG_ERROR("Refusing to export JSON over directory {}", target);
		return -1;
	}
	// A FIFO or device cannot be renamed; a dangling link has no snapshot.
	if (dangling_link || (exists && !S_ISREG(st.st_mode))) {
		int fd = ::open(target.c_str(),
				O_WRONLY | O_CLOEXEC |
					(dangling_link ? O_CREAT : 0),
				static_cast<mode_t>(0666));
		if (fd < 0) {
			SPDLOG_ERROR("open({}): {}", target, strerror(errno));
			return -1;
		}
		int wrc = write_all(fd, payload);
		int err = wrc < 0 ? -wrc : 0;
		if (::close(fd) != 0 && err == 0)
			err = errno;
		if (err != 0)
			SPDLOG_ERROR("write({}): {}", target, strerror(err));
		return err == 0 ? 0 : -1;
	}
	// Rename a sibling temporary so readers never see a partial file.
	const std::string dir = target.substr(0, target.find_last_of('/') + 1);
	std::string tmp_path;
	int fd = -1;
	for (int attempt = 0; attempt < 64 && fd < 0; attempt++) {
		tmp_path = dir + ".bpftime-export-" +
			   std::to_string(::getpid()) + "-" +
			   std::to_string(attempt);
		fd = ::open(tmp_path.c_str(),
			    O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
			    static_cast<mode_t>(exists ? 0600 : 0666));
		if (fd < 0 && errno != EEXIST)
			break;
	}
	if (fd < 0) {
		SPDLOG_ERROR("open({}): {}", tmp_path, strerror(errno));
		return -1;
	}
	int err = (exists && ::fchmod(fd, st.st_mode & 0777) != 0) ? errno : 0;
	if (err == 0) {
		int wrc = write_all(fd, payload);
		if (wrc < 0)
			err = -wrc;
	}
	if (::close(fd) != 0 && err == 0)
		err = errno;
	if (err == 0 && ::rename(tmp_path.c_str(), target.c_str()) == 0)
		return 0;
	if (err == 0)
		err = errno;
	::unlink(tmp_path.c_str());
	SPDLOG_ERROR("Export to {} failed: {}", target, strerror(err));
	return -1;
}
