/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_shm_json.hpp"
#include "bpftime_shm.hpp"
#include "handler/perf_event_handler.hpp"
#include "spdlog/spdlog.h"
#include <bpftime_shm_internal.hpp>
#include <ebpf-vm.h>
#include <json.hpp>
#ifdef ENABLE_BPFTIME_VERIFIER
#include <bpftime-verifier.hpp>
#endif
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <map>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

using namespace bpftime;
using json = nlohmann::json;

namespace
{
// Single-source schema for bpf_map_attr JSON export and import. The last
// argument is true for the four required fields; legacy exports may omit the
// fields marked false, which default to zero.
template <typename Attr, typename Fn>
bool visit_map_attr(Attr &&a, Fn &&fn)
{
	return fn("map_type", a.type, true) &&
	       fn("key_size", a.key_size, true) &&
	       fn("value_size", a.value_size, true) &&
	       fn("max_entries", a.max_ents, true) &&
	       fn("flags", a.flags, false) &&
	       fn("ifindex", a.ifindex, false) &&
	       fn("btf_vmlinux_value_type_id", a.btf_vmlinux_value_type_id, false) &&
	       fn("btf_id", a.btf_id, false) &&
	       fn("btf_key_type_id", a.btf_key_type_id, false) &&
	       fn("btf_value_type_id", a.btf_value_type_id, false) &&
	       fn("map_extra", a.map_extra, false) &&
	       fn("kernel_bpf_map_id", a.kernel_bpf_map_id, false);
}

bool is_uprobe_type(bpf_event_type t)
{
	return t == bpf_event_type::BPF_TYPE_UPROBE ||
	       t == bpf_event_type::BPF_TYPE_URETPROBE ||
	       t == bpf_event_type::BPF_TYPE_UPROBE_OVERRIDE ||
	       t == bpf_event_type::BPF_TYPE_UREPLACE;
}

bool is_kprobe_type(bpf_event_type t)
{
	return t == bpf_event_type::BPF_TYPE_KPROBE ||
	       t == bpf_event_type::BPF_TYPE_KRETPROBE;
}

// The data_type an imported perf event of type t must carry.
const char *perf_data_type(bpf_event_type t)
{
	if (is_uprobe_type(t))
		return "uprobe_perf_event_data";
	if (is_kprobe_type(t))
		return "kprobe_perf_event_data";
	if (t == bpf_event_type::PERF_TYPE_TRACEPOINT)
		return "tracepoint_perf_event_data";
	if (t == bpf_event_type::PERF_TYPE_SOFTWARE)
		return "software_perf_event_shared_ptr";
	return nullptr;
}

// JSON is a portable definition graph, not a live-memory checkpoint; callers
// must quiesce the registry until the import completes.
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

	const json *field(const json &obj, const char *key)
	{
		if (!obj.is_object())
			return fail("expected a JSON object"), nullptr;
		auto it = obj.find(key);
		if (it == obj.end())
			return fail(std::string("missing key: ") + key), nullptr;
		return &(*it);
	}

	template <typename T> bool integer(const json &v, T &out)
	{
		static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>);
		if (!v.is_number_integer())
			return fail("expected an integer");
		constexpr auto lo = std::numeric_limits<T>::min();
		constexpr auto hi = std::numeric_limits<T>::max();
		if (v.is_number_unsigned()) {
			auto n = v.get<uint64_t>();
			if (n > static_cast<uint64_t>(hi))
				return fail("integer is out of range");
			out = static_cast<T>(n);
			return true;
		}
		auto n = v.get<int64_t>();
		if constexpr (std::is_unsigned_v<T>) {
			if (n < 0 || static_cast<uint64_t>(n) > hi)
				return fail("integer is out of range");
		} else if (n < lo || n > hi) {
			return fail("integer is out of range");
		}
		out = static_cast<T>(n);
		return true;
	}

	template <typename T>
	bool num(const json &obj, const char *key, T &out, bool required = true)
	{
		if (!obj.is_object())
			return fail("expected a JSON object");
		auto it = obj.find(key);
		if (it == obj.end())
			return required ? fail(std::string("missing key: ") + key) : true;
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
		if (key.empty() || key[0] < '0' || key[0] > '9' ||
		    (key.size() > 1 && key[0] == '0'))
			return fail("handler key must be a canonical nonnegative decimal fd");
		int fd = -1;
		auto [ptr, ec] = std::from_chars(key.data(), key.data() + key.size(), fd);
		if (ptr != key.data() + key.size())
			return fail("handler key must be a canonical nonnegative decimal fd");
		if (ec != std::errc{})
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
	int type = 0;
	std::vector<ebpf_inst> insns;
	std::vector<int> legacy_targets;
};
struct perf_definition {
	int type = 0;
	bool enabled = false;
	std::string name;
	uint64_t offset = 0;
	size_t ref_ctr_off = 0;
	int pid = 0, cpu = 0;
	int32_t tracepoint_id = 0, sample_type = 0;
	int64_t config = 0;
};
struct link_definition {
	int prog_fd = 0, target_fd = 0;
};
using definition = std::variant<map_definition, program_definition,
				perf_definition, link_definition>;
using import_plan = std::map<int, definition>;

enum class key_rule : uint8_t { nonzero, zero, u32, lpm_trie };
enum class val_rule : uint8_t { nonzero, zero, u32, u64_stride };
enum class size_rule : uint8_t { none, ringbuf, dense_val, percpu_array, percpu_hash, hash_fixed, bloom };

struct map_spec {
	bpf_map_type type;
	key_rule key;
	val_rule val;
	size_rule size;
};

// Only segment-owned implementations are staged here; GPU, kernel-backed and
// custom maps are a separate compatibility decision.
constexpr map_spec kImportableMaps[] = {
	{ bpf_map_type::BPF_MAP_TYPE_HASH, key_rule::nonzero, val_rule::nonzero, size_rule::hash_fixed },
	{ bpf_map_type::BPF_MAP_TYPE_ARRAY, key_rule::u32, val_rule::nonzero, size_rule::dense_val },
	{ bpf_map_type::BPF_MAP_TYPE_PERF_EVENT_ARRAY, key_rule::u32, val_rule::u32, size_rule::none },
	{ bpf_map_type::BPF_MAP_TYPE_PERCPU_HASH, key_rule::nonzero, val_rule::nonzero, size_rule::percpu_hash },
	{ bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY, key_rule::u32, val_rule::nonzero, size_rule::percpu_array },
	{ bpf_map_type::BPF_MAP_TYPE_LRU_HASH, key_rule::nonzero, val_rule::nonzero, size_rule::none },
	{ bpf_map_type::BPF_MAP_TYPE_LPM_TRIE, key_rule::lpm_trie, val_rule::nonzero, size_rule::none },
	{ bpf_map_type::BPF_MAP_TYPE_ARRAY_OF_MAPS, key_rule::u32, val_rule::u32, size_rule::dense_val },
	{ bpf_map_type::BPF_MAP_TYPE_QUEUE, key_rule::zero, val_rule::nonzero, size_rule::dense_val },
	{ bpf_map_type::BPF_MAP_TYPE_STACK, key_rule::zero, val_rule::nonzero, size_rule::dense_val },
	{ bpf_map_type::BPF_MAP_TYPE_RINGBUF, key_rule::zero, val_rule::zero, size_rule::ringbuf },
	{ bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER, key_rule::zero, val_rule::nonzero, size_rule::bloom },
#ifdef BPFTIME_BUILD_WITH_LIBBPF
	{ bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY, key_rule::u32, val_rule::u32, size_rule::none },
	{ bpf_map_type::BPF_MAP_TYPE_STACK_TRACE, key_rule::u32, val_rule::u64_stride, size_rule::none },
#endif
};

bool validate_import_map(const bpf_map_attr &attr, json_reader &r)
{
	const map_spec *spec = nullptr;
	for (const auto &entry : kImportableMaps)
		if (entry.type == static_cast<bpf_map_type>(attr.type)) {
			spec = &entry;
			break;
		}
	if (!spec)
		return r.fail("map type cannot be restored transactionally by this build: " +
			      std::to_string(attr.type));
	if (attr.max_ents == 0)
		return r.fail("map max_entries must be positive");
	if (spec->size == size_rule::ringbuf) {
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
	const bool key_ok =
		spec->key == key_rule::zero ? attr.key_size == 0 :
		spec->key == key_rule::u32 ? attr.key_size == sizeof(uint32_t) :
		spec->key == key_rule::lpm_trie ? (attr.key_size > sizeof(uint32_t) && attr.key_size <= sizeof(uint32_t) + 256) :
		attr.key_size != 0;
	if (!key_ok)
		return r.fail(spec->key == key_rule::zero ? "map key_size must be zero" :
			      spec->key == key_rule::u32 ? "map key_size must be 4 bytes" :
			      spec->key == key_rule::lpm_trie ? "LPM trie key_size must be a 4-byte prefix length plus 1..256 data bytes" :
			      "map key_size must be positive");
	const bool val_ok =
		spec->val == val_rule::u32 ? attr.value_size == sizeof(uint32_t) :
		spec->val == val_rule::u64_stride ? (attr.value_size % sizeof(uint64_t) == 0) :
		true;
	if (!val_ok)
		return r.fail(spec->val == val_rule::u32 ? "map value_size must be 4 bytes" :
			      "map value_size must be a multiple of 8 bytes");
	auto checked_product = [&](uint64_t count, uint64_t stride, uint64_t limit) {
		return (stride > limit || count > limit / stride) ?
			       r.fail("map dimensions overflow implementation size arithmetic") :
			       true;
	};
	const bool percpu = spec->size == size_rule::percpu_array ||
			    spec->size == size_rule::percpu_hash;
	uint64_t cpus = 1;
	if (percpu) {
		auto n = sysconf(_SC_NPROCESSORS_ONLN);
		if (n <= 0 || static_cast<uint64_t>(n) > std::numeric_limits<int>::max())
			return r.fail("cannot determine per-CPU map size");
		cpus = static_cast<uint64_t>(n);
	}
	switch (spec->size) {
	case size_rule::dense_val:
		return checked_product(attr.max_ents, attr.value_size, UINT32_MAX);
	case size_rule::percpu_array:
		return checked_product(cpus, attr.value_size, UINT32_MAX) &&
		       checked_product(attr.max_ents, cpus * attr.value_size, UINT32_MAX);
	case size_rule::percpu_hash:
		return checked_product(cpus, attr.value_size, UINT32_MAX);
	case size_rule::hash_fixed:
#ifndef BPFTIME_USE_VAR_HASH_MAP
		// fix_size_hash_map_impl rounds the bucket count up to a uint32_t prime (<= 2^32 - 5).
		if (attr.max_ents > UINT32_MAX - 4)
			return r.fail("fixed hash rounded bucket count exceeds uint32_t");
		return checked_product(2 * static_cast<uint64_t>(attr.max_ents),
				       4 + static_cast<uint64_t>(attr.key_size) + attr.value_size,
				       std::numeric_limits<size_t>::max());
#else
		return true;
#endif
	case size_rule::bloom: {
		const uint64_t hashes = (attr.map_extra & 0xf) ? (attr.map_extra & 0xf) : 5;
		return checked_product(attr.max_ents, hashes * 7, std::numeric_limits<size_t>::max());
	}
	default:
		return true;
	}
}

bool decode_perf(const json &value, const json &a, perf_definition &p,
		 json_reader &r)
{
	p = perf_definition{};
	if (!r.num(a, "type", p.type) || !r.flag(value, "enabled", p.enabled))
		return false;
	const auto t = static_cast<bpf_event_type>(p.type);
	const char *expected = perf_data_type(t);
	if (!expected)
		return r.fail("unsupported perf event type");
	if (is_uprobe_type(t)) {
		if (!r.num(a, "pid", p.pid) || !r.num(a, "offset", p.offset) ||
		    !r.num(a, "ref_ctr_off", p.ref_ctr_off, false) ||
		    !r.str(a, "_module_name", p.name))
			return false;
		if (!bpftime_rs_uprobe_offset_valid(p.offset))
			return r.fail("invalid uprobe offset");
	} else if (is_kprobe_type(t)) {
		if (!r.num(a, "addr", p.offset) ||
		    !r.num(a, "ref_ctr_off", p.ref_ctr_off, false) ||
		    !r.str(a, "func_name", p.name))
			return false;
	} else if (t == bpf_event_type::PERF_TYPE_TRACEPOINT) {
		if (!r.num(a, "pid", p.pid) || !r.num(a, "tracepoint_id", p.tracepoint_id))
			return false;
	} else if (!r.num(a, "cpu", p.cpu) ||
		   !r.num(a, "sample_type", p.sample_type) ||
		   !r.num(a, "config", p.config)) {
		return false;
	}
	if (a.contains("data_type")) {
		std::string dt;
		if (!r.str(a, "data_type", dt))
			return false;
		if (dt != expected)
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
	const json &a = *attr_ptr;
	if (type == "bpf_map_handler") {
		map_definition m{ {}, bpf_map_attr{} };
		if (!visit_map_attr(m.attr,
				    [&](const char *k, auto &v, bool req) {
					    return r.num(a, k, v, req);
				    }) ||
		    !r.str(value, "name", m.name) || !validate_import_map(m.attr, r))
			return false;
		out = std::move(m);
		return true;
	}
	if (type == "bpf_prog_handler") {
		program_definition p;
		std::string hex;
		size_t count = 0;
		if (!r.str(value, "name", p.name) || !r.num(a, "type", p.type))
			return false;
		if (p.type < 0)
			return r.fail("program type must be nonnegative");
		if (!r.str(a, "insns", hex) || !r.num(a, "cnt", count))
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
		link_definition link;
		if (!r.num(a, "prog_fd", link.prog_fd) ||
		    !r.num(a, "target_fd", link.target_fd))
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
	std::set<std::pair<int, int>> links;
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
		if (const auto *l = std::get_if<link_definition>(&def))
			links.emplace(l->prog_fd, l->target_fd);
		plan.emplace(fd, std::move(def));
	}
	// Reserve explicit ids before synthesizing links for legacy attach_fds.
	int next = STDERR_FILENO + 1;
	std::vector<std::pair<int, int>> legacy_links;
	for (const auto &[fd, value] : plan)
		if (const auto *p = std::get_if<program_definition>(&value))
			for (int target : p->legacy_targets)
				if (links.emplace(fd, target).second)
					legacy_links.emplace_back(fd, target);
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
	if (!err.message.empty())
		SPDLOG_ERROR("JSON {} {} failed: {}", operation,
			     target ? target : "(null)", err.message);
	// Preserve errno at the outer POSIX -1 boundary for callers checking ENOMEM.
	errno = err.code ? err.code : EIO;
	return -1;
}

int write_and_close(int fd, const std::string &payload)
{
	int err = 0;
	for (std::size_t off = 0; off < payload.size();) {
		ssize_t n = ::write(fd, payload.data() + off, payload.size() - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			err = n == 0 ? EIO : errno;
			break;
		}
		off += static_cast<std::size_t>(n);
	}
	if (::close(fd) != 0 && err == 0)
		err = errno;
	return err;
}

bool export_handler(size_t i, const handler_manager &manager, json &out)
{
	const auto &handler = manager.get_handler(i);
	if (const auto *p = std::get_if<bpf_prog_handler>(&handler)) {
		out = { { "type", "bpf_prog_handler" },
			{ "name", p->name },
			{ "attr", { { "type", p->type },
				    { "insns", buffer_to_hex_string(
					      reinterpret_cast<const unsigned char *>(p->insns.data()),
					      sizeof(ebpf_inst) * p->insns.size()) },
				    { "cnt", p->insns.size() } } } };
		SPDLOG_INFO("find prog fd={} name={}", i, p->name);
		return true;
	}
	if (const auto *m = std::get_if<bpf_map_handler>(&handler)) {
		SPDLOG_INFO("bpf_map_handler name={} found at {}", m->name, i);
		json attr;
		visit_map_attr(m->attr, [&](const char *k, const auto &v, bool) {
			attr[k] = v;
			return true;
		});
		out = { { "type", "bpf_map_handler" },
			{ "name", m->name }, { "attr", std::move(attr) } };
		return true;
	}
	if (const auto *pe = std::get_if<bpf_perf_event_handler>(&handler)) {
		// data_type names the stored variant, not handler.type: a uprobe-replace
		// handler (BPF_TYPE_UREPLACE) also holds uprobe_perf_event_data.
		json attr{ { "type", pe->type } };
		if (const auto *d = std::get_if<uprobe_perf_event_data>(&pe->data)) {
			const char *module = manager.module_name(*d);
			if (!module)
				return false;
			attr.update({ { "data_type", "uprobe_perf_event_data" },
				      { "offset", d->offset },
				      { "pid", d->pid },
				      { "ref_ctr_off", d->ref_ctr_off },
				      { "_module_name", module } });
		} else if (const auto *d =
				   std::get_if<kprobe_perf_event_data>(&pe->data)) {
			const char *name = d->long_name_idx < 0 ? d->func_name :
				manager.get_long_name(d->long_name_idx);
			if (!name)
				return false;
			attr.update({ { "data_type", "kprobe_perf_event_data" },
				      { "addr", d->addr },
				      { "ref_ctr_off", d->ref_ctr_off },
				      { "func_name", name } });
		} else if (const auto *d =
				   std::get_if<tracepoint_perf_event_data>(&pe->data)) {
			attr.update({ { "data_type", "tracepoint_perf_event_data" },
				      { "pid", d->pid }, { "tracepoint_id", d->tracepoint_id } });
		} else if (const auto *d = pe->try_get_software_perf_data()) {
			attr.update({ { "data_type", "software_perf_event_shared_ptr" },
				      { "cpu", d->cpu }, { "config", d->config },
				      { "sample_type", d->sample_type } });
		}
		out = { { "type", "bpf_perf_event_handler" },
			{ "attr", std::move(attr) }, { "enabled", pe->enabled } };
		SPDLOG_INFO("bpf_perf_event_handler found at {}", i);
		return true;
	}
	if (const auto *l = std::get_if<bpf_link_handler>(&handler)) {
		out = { { "type", "bpf_link_handler" },
			{ "attr", { { "prog_fd", l->prog_id }, { "target_fd", l->attach_target_id } } } };
		SPDLOG_INFO("bpf_link_handler found at {}, link {} -> {}", i, l->prog_id, l->attach_target_id);
		return true;
	}
	SPDLOG_ERROR("Unsupported handler type {}", handler.index());
	return false;
}

template <typename Fn> int with_global_shm(Fn &&fn)
{
	if (!bpftime_global_shm_is_initialized()) {
		SPDLOG_ERROR("Global shared memory is not initialized");
		errno = ENODEV;
		return -1;
	}
	return fn(shm_holder.global_shared_memory);
}
} // namespace

namespace bpftime
{
// The only code touching the segment allocator runs inside this transaction.
// Decoding/validation owns ordinary C++ values and cannot change shared state.
class shm_json_import {
	bpftime_shm &shm;
	std::vector<std::pair<int, handler_variant>> staged;
	size_t published_count = 0;
	bool committed = false;

public:
	explicit shm_json_import(bpftime_shm &shm) : shm(shm) {}
	~shm_json_import()
	{
		// published_count is nonzero only after apply() found a manager.
		if (!committed)
			for (size_t i = 0; i < published_count; ++i) {
				int fd = staged[i].first;
				if (fd < 0 ||
				    static_cast<size_t>(fd) >= shm.manager->size())
					continue;
				shm.manager->import_rollback(fd, shm.segment);
			}
		for (auto &[fd, handler] : staged) {
			if (auto *m = std::get_if<bpf_map_handler>(&handler))
				m->map_free(shm.segment);
			// A moved probe retains its integer spill index.
			if (auto *pe = std::get_if<bpf_perf_event_handler>(&handler);
			    pe && !committed)
				shm.manager->release_event_name(*pe);
		}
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
		auto name_too_long = [&](const std::string &n, std::size_t cap) {
			return shm_name_length(n.c_str()) >= cap;
		};
#ifdef ENABLE_BPFTIME_VERIFIER
		std::optional<std::map<int, verifier::BpftimeMapDescriptor>> descriptors;
#endif
		for (const auto &[fd, value] : plan) {
			if (const auto *d = std::get_if<map_definition>(&value)) {
				if (name_too_long(d->name, BPFTIME_HANDLER_NAME_LEN))
					return r.fail("map name too long for inline buffer",
						      ENAMETOOLONG);
				staged.emplace_back(fd, bpf_map_handler(fd, d->name.c_str(), shm.segment, d->attr));
				// Register ownership before map_init so partial allocation rolls back on throw.
				auto *m = std::get_if<bpf_map_handler>(&staged.back().second);
				if (!m || m->map_init(shm.segment) < 0)
					return r.fail("failed to initialize map at fd " + std::to_string(fd));
#ifdef ENABLE_BPFTIME_VERIFIER
				if (!descriptors)
					descriptors.emplace(verifier::get_map_descriptors());
				(*descriptors)[fd] = {
					.original_fd = fd,
					.type = static_cast<uint32_t>(d->attr.type),
					.key_size = d->attr.key_size,
					.value_size = d->attr.value_size,
					.max_entries = d->attr.max_ents,
					.inner_map_fd = static_cast<unsigned int>(-1)
				};
#endif
			} else if (const auto *d = std::get_if<program_definition>(&value)) {
				if (name_too_long(d->name, BPFTIME_HANDLER_NAME_LEN))
					return r.fail("program name too long for inline buffer",
						      ENAMETOOLONG);
				staged.emplace_back(fd, bpf_prog_handler(shm.segment, d->insns.data(),
									 d->insns.size(), d->name.c_str(), d->type));
			} else if (const auto *d = std::get_if<perf_definition>(&value)) {
				const auto t = static_cast<bpf_event_type>(d->type);
				if (is_uprobe_type(t) || is_kprobe_type(t)) {
					const char *name = d->name.c_str();
					const auto cap = is_uprobe_type(t) ?
						BPFTIME_MODULE_NAME_LEN : BPFTIME_FUNC_NAME_LEN;
					int slot = d->name.size() < cap ? -1 :
						shm.manager->store_long_name(name);
					if (slot < -1)
						return r.fail("cannot store probe name", -slot);
					if (is_uprobe_type(t))
						staged.emplace_back(fd, bpf_perf_event_handler(
							t, d->offset, d->pid, name, shm.segment,
							d->enabled, d->ref_ctr_off, slot));
					else
						staged.emplace_back(fd, bpf_perf_event_handler(
							t == bpf_event_type::BPF_TYPE_KRETPROBE,
							d->offset, name, d->ref_ctr_off, slot));
				} else if (t == bpf_event_type::PERF_TYPE_TRACEPOINT)
					staged.emplace_back(fd, bpf_perf_event_handler(d->pid, d->tracepoint_id, shm.segment));
				else if (t == bpf_event_type::PERF_TYPE_SOFTWARE)
					staged.emplace_back(fd, bpf_perf_event_handler(d->cpu, d->sample_type, d->config, shm.segment));
				else
					return r.fail("unsupported perf event type");
				if (auto *h = std::get_if<bpf_perf_event_handler>(&staged.back().second))
					h->enabled = d->enabled;
			} else if (const auto *d = std::get_if<link_definition>(&value)) {
				bpf_link_create_args args{};
				args.prog_fd = d->prog_fd;
				args.target_fd = d->target_fd;
				staged.emplace_back(fd, bpf_link_handler(args));
			}
		}
		for (const auto &[fd, handler] : staged)
			if (fd < 0 ||
			    static_cast<size_t>(fd) >= shm.manager->size() ||
			    shm.manager->is_allocated(fd) ||
			    std::holds_alternative<unused_handler>(handler))
				return r.fail("handler slots changed before import commit");
		for (auto &[fd, handler] : staged) {
			if (shm.manager->set_handler(fd, std::move(handler),
						     shm.segment) < 0)
				return r.fail("handler slot publish changed before import commit");
			++published_count;
		}
#ifdef ENABLE_BPFTIME_VERIFIER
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
		return transaction.apply(document, err) ? 0 : fail_import(operation, target, err);
	} catch (const std::bad_alloc &) {
		err.code = ENOMEM;
	} catch (const std::exception &e) {
		// The segment allocator's bad_alloc is not a std::bad_alloc.
		const std::string_view what = e.what();
		err.code = what.ends_with("::bad_alloc") ? ENOMEM : EIO;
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

int bpftime_export_shm_to_json(const bpftime_shm &shm, const char *filename)
{
	if (!filename || !filename[0]) {
		SPDLOG_ERROR("Invalid JSON export filename");
		return -1;
	}
	const handler_manager *manager = shm.get_manager();
	if (!manager) {
		SPDLOG_ERROR("No manager found in the shared memory");
		return -1;
	}
	json j;
	for (std::size_t i = 0; i < manager->size(); ++i) {
		if (!manager->is_allocated(i))
			continue;
		json entry;
		if (!export_handler(i, *manager, entry))
			return -1;
		j[std::to_string(i)] = std::move(entry);
	}
	const std::string payload = j.dump(4);
	// Export through a symlink's target; the link itself must survive.
	std::string target = filename;
	bool dangling_link = false;
	struct stat st {};
	if (::lstat(filename, &st) == 0 && S_ISLNK(st.st_mode)) {
		if (char *rp = ::realpath(filename, nullptr)) {
			target = rp;
			::free(rp);
		} else if (errno == ENOENT) {
			dangling_link = true;
		} else {
			SPDLOG_ERROR("Failed to resolve {}: {}", filename, strerror(errno));
			return -1;
		}
	}
	const bool exists = ::stat(filename, &st) == 0;
	if (exists && S_ISDIR(st.st_mode)) {
		SPDLOG_ERROR("Refusing to export JSON over directory {}", target);
		return -1;
	}
	// A FIFO or device cannot be renamed; a dangling link has no snapshot.
	if (dangling_link || (exists && !S_ISREG(st.st_mode))) {
		int fd = ::open(target.c_str(),
				O_WRONLY | O_CLOEXEC | (dangling_link ? O_CREAT : 0),
				static_cast<mode_t>(0666));
		if (fd < 0) {
			SPDLOG_ERROR("open({}): {}", target, strerror(errno));
			return -1;
		}
		int err = write_and_close(fd, payload);
		if (err != 0)
			SPDLOG_ERROR("write({}): {}", target, strerror(err));
		return err == 0 ? 0 : -1;
	}
	// Rename a sibling temporary so readers never see a partial file.
	const std::string dir = target.substr(0, target.find_last_of('/') + 1);
	std::string tmp_path;
	int fd = -1;
	for (int attempt = 0; attempt < 64 && fd < 0; ++attempt) {
		tmp_path = dir + ".bpftime-export-" + std::to_string(::getpid()) +
			   "-" + std::to_string(attempt);
		fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
			    static_cast<mode_t>(exists ? 0600 : 0666));
		if (fd < 0 && errno != EEXIST)
			break;
	}
	if (fd < 0) {
		SPDLOG_ERROR("open({}): {}", tmp_path, strerror(errno));
		return -1;
	}
	int err = (exists && ::fchmod(fd, st.st_mode & 0777) != 0) ? errno : 0;
	if (err == 0)
		err = write_and_close(fd, payload);
	else
		::close(fd);
	if (err == 0 && ::rename(tmp_path.c_str(), target.c_str()) == 0)
		return 0;
	if (err == 0)
		err = errno;
	::unlink(tmp_path.c_str());
	SPDLOG_ERROR("Export to {} failed: {}", target, strerror(err));
	return -1;
}
} // namespace bpftime

extern "C" int bpftime_import_global_shm_from_json(const char *filename)
{
	return with_global_shm([&](bpftime_shm &shm) {
		return bpftime_import_shm_from_json(shm, filename);
	});
}

extern "C" int bpftime_import_shm_handler_from_json(int fd, const char *text)
{
	return with_global_shm([&](bpftime_shm &shm) {
		return bpftime_import_shm_handler_from_json(shm, fd, text);
	});
}

extern "C" int bpftime_export_global_shm_to_json(const char *filename)
{
	return bpftime_export_shm_to_json(shm_holder.global_shared_memory, filename);
}
