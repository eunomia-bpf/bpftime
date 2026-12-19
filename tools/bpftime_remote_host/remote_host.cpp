/* SPDX-License-Identifier: MIT
 * Wire framing, platform-neutral SHM/RPC dispatcher, bounded event stream,
 * and the Linux target backend.
 */
#include "remote_host.hpp"

#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "ebpf-vm.h"
#include "handler/perf_event_handler.hpp"

#include <spdlog/spdlog.h>
#include <sys/socket.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#ifdef __linux__
#include "bpftime_agent_ipc.hpp"
#include <fcntl.h>
#include <fstream>
#include <signal.h>
#include <sys/stat.h>
#endif

namespace bpftime::remote
{

namespace
{

using json = nlohmann::json;

constexpr int kMaxEventsPerPollSlice = 64;
#if defined(__APPLE__)
constexpr const char *kOsName = "darwin";
#else
constexpr const char *kOsName = "linux";
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
constexpr const char *kArchName = "arm64";
#elif defined(__x86_64__)
constexpr const char *kArchName = "x86_64";
#else
constexpr const char *kArchName = "unknown";
#endif

inline uint32_t align8(uint32_t v)
{
	return (v + 7u) & ~7u;
}
inline bool is_percpu_type(int t)
{
	return t == 5 || t == 6;
}

void io_full(int fd, void *buf, size_t n, bool is_write)
{
	for (auto *p = static_cast<uint8_t *>(buf); n > 0;) {
		ssize_t r = is_write ? ::write(fd, p, n) : ::read(fd, p, n);
		if (r == 0 && !is_write)
			throw std::runtime_error("peer closed connection");
		if (r < 0) {
			if (errno == EINTR)
				continue;
			throw std::runtime_error(
				std::string(is_write ? "write" : "read") +
				" failed: " + strerror(errno));
		}
		p += r;
		n -= size_t(r);
	}
}

json err_resp(int err, const std::string &msg)
{
	return { { "ok", false }, { "err", err }, { "msg", msg } };
}

// Backends return a negative -errno without touching host errno (post-#1312),
// or legacy -1 with errno set. Decode both instead of reading stale errno.
json err_errno(int rc, int fallback, const std::string &msg)
{
	if (rc == -1)
		return err_resp(errno ? errno : fallback, msg);
	return err_resp(rc < 0 ? -rc : fallback, msg);
}

// Handler ids are open_fake_fd() descriptors: free the SHM slot and the
// backing descriptor, matching the syscall-server close path.
void close_handler_id(int id)
{
	bpftime_close(id);
	::close(id);
}

enum class EventKind { Ringbuf, PerfSample, PerfLost };

struct QueuedEvent {
	EventKind kind;
	int fd;
	std::vector<uint8_t> payload;
};

struct RingCtx {
	int fd;
	std::atomic<bool> *stop;
	std::vector<QueuedEvent> *out;
	int count = 0;
};

int ringbuf_cb(void *raw, void *data, size_t len)
{
	auto *c = static_cast<RingCtx *>(raw);
	if (c->stop->load())
		return -1;
	const auto *b = static_cast<const uint8_t *>(data);
	c->out->push_back({ EventKind::Ringbuf, c->fd, { b, b + len } });
	return ++c->count >= kMaxEventsPerPollSlice ? -1 : 0;
}

void drain_perf_fd(software_perf_event_data *perf, int fd,
		   std::vector<uint8_t> &record, std::vector<QueuedEvent> &out)
{
	// perf_sample_raw: header + uint32_t payload size + data.
	constexpr size_t kSampleOff =
		sizeof(perf_event_header) + sizeof(uint32_t);
	// perf_sample_lost: header + uint64_t id + uint64_t lost + sample_id;
	// the lost count sits right after the header.
	constexpr size_t kLostCountOff =
		sizeof(perf_event_header) + sizeof(uint64_t);
	for (int i = 0; i < kMaxEventsPerPollSlice; i++) {
		size_t len = 0;
		int rc = perf->drain_next(record.data(), record.size(), &len);
		if (rc == -ENOSPC && len > record.size()) {
			record.resize(len);
			rc = perf->drain_next(record.data(), record.size(),
					      &len);
		}
		if (rc <= 0)
			break;
		if (len < sizeof(perf_event_header))
			continue;
		perf_event_header hdr{};
		memcpy(&hdr, record.data(), sizeof(hdr));
		if (hdr.type == PERF_RECORD_SAMPLE) {
			if (len < kSampleOff)
				continue;
			uint32_t payload_sz = 0;
			memcpy(&payload_sz,
			       record.data() + sizeof(perf_event_header),
			       sizeof(payload_sz));
			size_t n =
				std::min<size_t>(payload_sz, len - kSampleOff);
			out.push_back({ EventKind::PerfSample,
					fd,
					{ record.data() + kSampleOff,
					  record.data() + kSampleOff + n } });
		} else if (hdr.type == PERF_RECORD_LOST) {
			if (len < sizeof(perf_sample_lost))
				continue;
			out.push_back({ EventKind::PerfLost,
					fd,
					{ record.data() + kLostCountOff,
					  record.data() + kLostCountOff +
						  sizeof(uint64_t) } });
		}
	}
}

} // namespace

void read_full(int fd, void *buf, size_t n)
{
	io_full(fd, buf, n, false);
}
void write_full(int fd, const void *buf, size_t n)
{
	io_full(fd, const_cast<void *>(buf), n, true);
}

Frame recv_frame(int fd, uint32_t max_json, uint32_t max_blob)
{
	uint8_t hdr[8];
	read_full(fd, hdr, sizeof(hdr));
	uint32_t json_len, blob_len;
	memcpy(&json_len, hdr, 4);
	memcpy(&blob_len, hdr + 4, 4);
	if (json_len > max_json || blob_len > max_blob)
		throw std::runtime_error("frame exceeds size limit");
	Frame f;
	f.json.resize(json_len);
	if (json_len > 0)
		read_full(fd, f.json.data(), json_len);
	f.blob.resize(blob_len);
	if (blob_len > 0)
		read_full(fd, f.blob.data(), blob_len);
	return f;
}

void send_frame(int fd, const std::string &json, const void *blob,
		size_t blob_len)
{
	if (json.size() > UINT32_MAX || blob_len > UINT32_MAX)
		throw std::overflow_error("remote frame too large");
	std::vector<uint8_t> out(8 + json.size() + blob_len);
	uint32_t jl = uint32_t(json.size()), bl = uint32_t(blob_len);
	memcpy(out.data(), &jl, 4);
	memcpy(out.data() + 4, &bl, 4);
	memcpy(out.data() + 8, json.data(), json.size());
	if (blob_len > 0)
		memcpy(out.data() + 8 + json.size(), blob, blob_len);
	write_full(fd, out.data(), out.size());
}

RemoteHost::RemoteHost()
{
	if (const char *env = getenv("BPFTIME_GLOBAL_SHM_NAME"); env && *env)
		shm_name_ = env;
	else
		shm_name_ = "bpftime_remote_shm_" +
			    std::to_string(uint64_t(getpid()));
}

RemoteHost::~RemoteHost()
{
	for (int i = 0; i < 500 && active_streams_.load() > 0; i++)
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	std::lock_guard<std::mutex> shm_guard(shm_op_mutex_);
	if (bpftime_global_shm_is_initialized()) {
		bpftime_destroy_global_shm();
		bpftime_remove_global_shm();
	}
}

void RemoteHost::initialize_shm()
{
	setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name_.c_str(), 1);
	if (!getenv("BPFTIME_SHM_MEMORY_MB"))
		setenv("BPFTIME_SHM_MEMORY_MB", "1024", 1);
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	SPDLOG_INFO("remote host: created SHM segment {}", shm_name_);
}

json RemoteHost::dispatch_shm(const std::string &op, const json &req,
			      const std::vector<uint8_t> &blob,
			      std::vector<uint8_t> &resp_blob)
{
	std::lock_guard<std::mutex> shm_guard(shm_op_mutex_);
	if (op == "map_create") {
		bpf_map_attr attr{ req.value("map_type", 0),
				   req.value("key_size", 0u),
				   req.value("value_size", 0u),
				   req.value("max_entries", 0u),
				   req.value("flags", 0ull) };
		int id = bpftime_maps_create(-1, req.value("name", "").c_str(),
					     attr);
		return id < 0 ? err_errno(id, EINVAL, "map_create failed") :
				json{ { "ok", true }, { "host_map_id", id } };
	}
	if (op == "map_lookup" || op == "map_update" || op == "map_delete" ||
	    op == "map_get_next_key") {
		int id = req.value("host_map_id", -1);
		bpf_map_attr attr;
		if (bpftime_map_get_info(id, &attr, nullptr, nullptr) != 0)
			return err_resp(ENOENT, "unknown map id");
		int ncpu = bpftime_possible_cpus();
		bool percpu = is_percpu_type(attr.type);
		bool need_key =
			op != "map_get_next_key" || req.value("has_key", false);
		if (need_key && blob.size() < attr.key_size)
			return err_resp(EINVAL, "key blob too short");
		if (op == "map_lookup") {
			const auto *p = static_cast<const uint8_t *>(
				bpftime_map_lookup_elem(id, blob.data()));
			if (!p)
				return err_resp(ENOENT, "no such element");
			// Per-CPU maps use ncpu 8-byte strides; scalar maps use
			// the raw value width.
			size_t bsz = percpu ? size_t(ncpu) *
						      align8(attr.value_size) :
					      size_t(attr.value_size);
			resp_blob.assign(p, p + bsz);
			return { { "ok", true },
				 { "is_percpu", percpu },
				 { "num_cpus", percpu ? ncpu : 1 } };
		}
		if (op == "map_update") {
			size_t need =
				attr.key_size +
				(percpu ? size_t(ncpu) *
						  align8(attr.value_size) :
					  attr.value_size);
			if (blob.size() < need)
				return err_resp(EINVAL, "blob too short");
			long rc = bpftime_map_update_elem(
				id, blob.data(), blob.data() + attr.key_size,
				req.value("flags", 0ull));
			return rc == 0 ?
				       json{ { "ok", true } } :
				       err_errno(int(rc), EIO, "update failed");
		}
		if (op == "map_delete") {
			long rc = bpftime_map_delete_elem(id, blob.data());
			return rc == 0 ?
				       json{ { "ok", true } } :
				       err_errno(int(rc), EIO, "delete failed");
		}
		std::vector<uint8_t> next(attr.key_size, 0);
		int rc = bpftime_map_get_next_key(
			id, need_key ? blob.data() : nullptr, next.data());
		if (rc != 0) {
			// -ENOENT (post-#1312) or legacy -1/errno=ENOENT both
			// mark the end of the map.
			if (rc == -ENOENT || (rc == -1 && errno == ENOENT))
				return json{ { "ok", true }, { "end", true } };
			return err_errno(rc, EIO, "get_next_key failed");
		}
		resp_blob = std::move(next);
		return { { "ok", true }, { "end", false } };
	}
	if (op == "prog_load") {
		if (blob.size() % sizeof(ebpf_inst) != 0)
			return err_resp(EINVAL, "insn blob not 8-byte aligned");
		std::vector<ebpf_inst> insns(blob.size() / sizeof(ebpf_inst));
		memcpy(insns.data(), blob.data(), blob.size());
		std::unordered_map<int, int> fd_map;
		for (const auto &p : req.value("fd_map", json::array()))
			fd_map[p.value("vm_fd", 0)] = p.value("host_map_id", 0);
		for (size_t i = 0; i < insns.size(); i++) {
			// BPF_LDDW (0x18) map-fd / map-value pseudo references.
			if (insns[i].code != 0x18 ||
			    (insns[i].src_reg != 1 && insns[i].src_reg != 2))
				continue;
			auto it = fd_map.find(insns[i].imm);
			if (it == fd_map.end())
				return err_resp(
					EINVAL,
					"prog_load: unresolved vm_fd " +
						std::to_string(insns[i].imm));
			insns[i].imm = it->second;
			i++; // LDDW occupies two slots
		}
		int id = bpftime_progs_create(
			-1, insns.data(), insns.size(),
			req.value("name", "remote_prog").c_str(),
			req.value("prog_type", 0));
		return id < 0 ? err_errno(id, EINVAL, "prog_load failed") :
				json{ { "ok", true }, { "host_prog_id", id } };
	}
	if (op == "perf_event_open") {
		std::string kind = req.value("kind", "uprobe");
		pid_t pid = req.value("pid", -1);
		int id = -1;
		if (kind == "uprobe" || kind == "uretprobe") {
			std::string mod = req.value("module", "");
			uint64_t off = req.value("offset", 0ull);
			platform_translate_uprobe(mod, off);
			id = bpftime_uprobe_create(
				-1, pid, mod.c_str(), off, kind == "uretprobe",
				size_t(req.value("ref_ctr_off", 0ull)));
		} else if (kind == "tracepoint") {
			id = bpftime_tracepoint_create(-1, pid,
						       req.value("tp_id", 0));
		} else {
			int64_t cfg = int64_t(
				req.value("sample_period",
					  req.value("ref_ctr_off", 0ull)));
			id = bpftime_add_software_perf_event(
				req.value("cpu", 0), 0, cfg);
			if (id >= 0)
				(void)bpftime_get_software_perf_event_raw_buffer(
					id, 65 * size_t(getpagesize()));
		}
		return id < 0 ?
			       err_errno(id, EINVAL, "perf_event_open failed") :
			       json{ { "ok", true }, { "host_perf_id", id } };
	}
	if (op == "bpf_link_create" || op == "perf_event_attach_bpf") {
		int id = bpftime_attach_perf_to_bpf_with_cookie(
			req.value("host_perf_id", -1),
			req.value("host_prog_id", -1),
			req.value("cookie", 0ull));
		return id < 0 ?
			       err_errno(id, EINVAL, "bpf_link_create failed") :
			       json{ { "ok", true }, { "host_link_id", id } };
	}
	if (op == "perf_event_enable" || op == "perf_event_disable") {
		int perf_id = req.value("host_perf_id", -1);
		int rc = op == "perf_event_enable" ?
				 bpftime_perf_event_enable(perf_id) :
				 bpftime_perf_event_disable(perf_id);
		if (rc != 0)
			return err_errno(rc, EINVAL,
					 "perf_event_enable/disable failed");
		if (op == "perf_event_enable")
			if (pid_t pid = req.value("pid", -1); pid > 0)
				platform_refresh_agent(pid);
		return { { "ok", true } };
	}
	return err_resp(EINVAL, "unknown op: " + op);
}

json RemoteHost::dispatch(const json &req, const std::vector<uint8_t> &blob,
			  std::vector<uint8_t> &resp_blob)
{
	std::string op = req.value("op", "");
	try {
		if (op == "hello")
			return { { "ok", true },
				 { "os", kOsName },
				 { "arch", kArchName },
				 { "num_cpus", bpftime_possible_cpus() },
				 { "host_pid", int(getpid()) },
				 { "shm_name", shm_name_ } };
		if (op == "proc_check") {
			auto r = platform_proc_check(req.value("pid", 0));
			return { { "ok", true },
				 { "alive", r.alive },
				 { "comm", r.comm },
				 { "exe", r.exe },
				 { "status", r.status } };
		}
		if (op == "proc_maps") {
			pid_t pid = req.value("pid", 0);
			std::string m = platform_proc_maps(pid);
			return m.empty() ?
				       err_resp(ENOENT,
						"no maps for pid " +
							std::to_string(pid)) :
				       json{ { "ok", true },
					     { "maps", std::move(m) } };
		}
		if (op == "fetch_elf" || op == "synth_elf") {
			std::string path = req.value("path", ""), canonical;
			if (path.empty())
				return err_resp(EINVAL, "missing path");
			resp_blob = platform_fetch_elf(path, canonical);
			return resp_blob.empty() ?
				       err_resp(ENOENT,
						"cannot read module " + path) :
				       json{ { "ok", true },
					     { "canonical_path", canonical } };
		}
		return dispatch_shm(op, req, blob, resp_blob);
	} catch (const std::exception &ex) {
		SPDLOG_ERROR("op {} threw: {}", op, ex.what());
		return err_resp(errno ? errno : EIO, ex.what());
	}
}

json RemoteHost::close_session_object(SessionResources &session,
				      const json &req)
{
	int id = req.value("host_id", -1);
	// A foreign or duplicate close is a no-op: only ids this session
	// recorded belong to it, so another connection's reused handler can
	// never be closed through this path.
	if (!session.owns(id))
		return { { "ok", true } };
	std::lock_guard<std::mutex> shm_guard(shm_op_mutex_);
	const handler_manager *mgr =
		shm_holder.global_shared_memory.get_manager();
	if (mgr && mgr->is_allocated(id))
		close_handler_id(id);
	// bpftime_close() cascades (a perf/prog frees its links). All SHM
	// mutations hold shm_op_mutex_, so freed slots cannot be reused before
	// this prune: drop every id the session no longer owns.
	session.ids.erase(std::remove_if(session.ids.begin(), session.ids.end(),
					 [mgr](int fid) {
						 return !mgr ||
							!mgr->is_allocated(fid);
					 }),
			  session.ids.end());
	return { { "ok", true } };
}

void RemoteHost::cleanup_session(SessionResources &s)
{
	const handler_manager *mgr =
		shm_holder.global_shared_memory.get_manager();
	{
		std::lock_guard<std::mutex> shm_guard(shm_op_mutex_);
		s.release([mgr](int id) {
			if (mgr && mgr->is_allocated(id))
				close_handler_id(id);
		});
	}
	for (pid_t pid : s.attached_pids)
		if (pid > 0)
			platform_refresh_agent(pid);
}

void RemoteHost::run_event_stream(int client_fd, std::atomic<bool> &stop)
{
	struct StreamCount {
		std::atomic<int> &n;
		StreamCount(std::atomic<int> &v) : n(v)
		{
			n.fetch_add(1);
		}
		~StreamCount()
		{
			n.fetch_sub(1);
		}
	} sc{ active_streams_ };
	send_frame(client_fd, R"({"ok":true})");
	auto &shm = shm_holder.global_shared_memory;
	const handler_manager *mgr = shm.get_manager();
	std::vector<QueuedEvent> batch;
	batch.reserve(128);
	std::vector<uint8_t> record(4096);
	while (!stop.load()) {
		char probe = 0;
		ssize_t peek =
			recv(client_fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
		if (peek == 0 || (peek < 0 && errno != EAGAIN &&
				  errno != EWOULDBLOCK && errno != EINTR))
			break;
		batch.clear();
		{
			std::lock_guard<std::mutex> shm_guard(shm_op_mutex_);
			for (int fd = 0; mgr && fd < int(mgr->size()); fd++) {
				if (stop.load() || !mgr->is_allocated(fd))
					continue;
				try {
					if (shm.is_ringbuf_map_fd(fd)) {
						RingCtx ctx{ fd, &stop, &batch,
							     0 };
						(void)bpftime_poll_from_ringbuf(
							fd, &ctx, ringbuf_cb);
					} else if (auto *perf =
							   shm.try_get_software_perf_data(
								   fd)) {
						drain_perf_fd(perf, fd, record,
							      batch);
					}
				} catch (const std::exception &ex) {
					SPDLOG_DEBUG("event scan fd {}: {}", fd,
						     ex.what());
				}
			}
		}
		for (const auto &ev : batch) {
			if (stop.load())
				break;
			json m{ { "op", "event" }, { "map_id", ev.fd } };
			try {
				if (ev.kind == EventKind::PerfLost) {
					uint64_t lost = 0;
					if (ev.payload.size() == sizeof(lost))
						memcpy(&lost, ev.payload.data(),
						       sizeof(lost));
					m["type"] = "perf_lost";
					m["lost"] = lost;
					send_frame(client_fd, m.dump());
				} else {
					m["type"] =
						ev.kind == EventKind::PerfSample ?
							"perf_event" :
							"ringbuf";
					send_frame(client_fd, m.dump(),
						   ev.payload.data(),
						   ev.payload.size());
				}
			} catch (...) {
				return;
			}
		}
		if (batch.empty())
			std::this_thread::sleep_for(
				std::chrono::milliseconds(1));
	}
}

#ifdef __linux__

namespace
{
std::string read_proc_file(const std::string &path)
{
	// procfs reports no seekable size; join getline() chunks with newlines.
	std::ifstream f(path);
	std::string s, line;
	while (std::getline(f, line)) {
		if (!s.empty())
			s.push_back('\n');
		s += line;
	}
	while (!s.empty() && (s.back() == '\n' || s.back() == '\r'))
		s.pop_back();
	return s;
}
} // namespace

void platform_init()
{
}

ProcCheckResult platform_proc_check(pid_t pid)
{
	ProcCheckResult r;
	if (pid <= 0 || kill(pid, 0) != 0)
		return r;
	r.alive = true;
	std::string base = "/proc/" + std::to_string(pid);
	char buf[4096] = {};
	if (ssize_t n = readlink((base + "/exe").c_str(), buf, sizeof(buf) - 1);
	    n > 0)
		r.exe.assign(buf, size_t(n));
	r.comm = read_proc_file(base + "/comm");
	if (r.comm.empty() && !r.exe.empty()) {
		size_t slash = r.exe.find_last_of('/');
		r.comm = slash == std::string::npos ? r.exe :
						      r.exe.substr(slash + 1);
	}
	r.status = read_proc_file(base + "/status");
	return r;
}

std::string platform_proc_maps(pid_t pid)
{
	return read_proc_file("/proc/" + std::to_string(pid) + "/maps");
}

std::vector<uint8_t> platform_fetch_elf(const std::string &path,
					std::string &canonical_path)
{
	FdGuard g{ open(path.c_str(), O_RDONLY | O_CLOEXEC) };
	struct stat st {};
	if (g.fd < 0 || fstat(g.fd, &st) != 0 || st.st_size < 4)
		return {};
	std::vector<uint8_t> bytes(size_t(st.st_size));
	size_t off = 0;
	while (off < bytes.size()) {
		ssize_t n = read(g.fd, bytes.data() + off, bytes.size() - off);
		if (n == 0)
			break;
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return {};
		}
		off += size_t(n);
	}
	// A short/failed read yields an empty buffer so the daemon reports
	// ENOENT "cannot read module" rather than a socket-level failure.
	bytes.resize(off);
	if (bytes.size() < 4 || memcmp(bytes.data(),
				       "\x7f"
				       "ELF",
				       4) != 0) {
		SPDLOG_WARN("fetch_elf: {} is not an ELF file", path);
		return {};
	}
	canonical_path = path;
	return bytes;
}

bool platform_translate_uprobe(std::string &, uint64_t &)
{
	return false;
}

void platform_refresh_agent(pid_t pid)
{
	if (pid > 0)
		(void)bpftime::try_send_agent_ipc(pid, "refresh ");
}

#endif // __linux__

} // namespace bpftime::remote
