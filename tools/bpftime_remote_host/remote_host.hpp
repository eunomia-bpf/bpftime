/* SPDX-License-Identifier: MIT
 * Wire framing, platform backend contract, RemoteHost daemon interface.
 */
#ifndef BPFTIME_REMOTE_HOST_HPP
#define BPFTIME_REMOTE_HOST_HPP

#include <json.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace bpftime::remote
{

// Bounds enforced before any allocation. Pre-auth frames carry no blob.
constexpr uint32_t kMaxPreAuthJsonBytes = 4096, kMaxPreAuthBlobBytes = 0;
constexpr uint32_t kMaxJsonBytes = 1u << 20, kMaxBlobBytes = 64u << 20;

struct FdGuard {
	int fd = -1;
	~FdGuard()
	{
		if (fd >= 0)
			close(fd);
	}
};

struct Frame {
	std::string json;
	std::vector<uint8_t> blob;
};

void read_full(int fd, void *buf, size_t n);
void write_full(int fd, const void *buf, size_t n);
Frame recv_frame(int fd, uint32_t max_json = kMaxJsonBytes,
		 uint32_t max_blob = kMaxBlobBytes);
void send_frame(int fd, const std::string &json, const void *blob = nullptr,
		size_t blob_len = 0);

struct ProcCheckResult {
	bool alive = false;
	std::string comm, exe, status;
};

void platform_init();
ProcCheckResult platform_proc_check(pid_t pid);
std::string platform_proc_maps(pid_t pid);
std::vector<uint8_t> platform_fetch_elf(const std::string &path,
					std::string &canonical_path);
bool platform_translate_uprobe(std::string &module, uint64_t &offset);
void platform_refresh_agent(pid_t pid);

// Handler ids recorded by one connection. Disconnect closes exactly the ids
// the session still owns, so an id reused by another connection is never
// touched. Cascade closes plus the allocation guard make order irrelevant.
struct SessionResources {
	std::vector<int> ids;
	std::vector<pid_t> attached_pids;

	bool owns(int id) const
	{
		return std::find(ids.begin(), ids.end(), id) != ids.end();
	}

	template <typename F> void release(F close_id)
	{
		for (int id : ids)
			close_id(id);
		ids.clear();
	}
};

class RemoteHost {
    public:
	RemoteHost();
	~RemoteHost();
	void initialize_shm();
	nlohmann::json dispatch(const nlohmann::json &req,
				const std::vector<uint8_t> &blob,
				std::vector<uint8_t> &resp_blob);
	nlohmann::json close_session_object(SessionResources &session,
					    const nlohmann::json &req);
	void cleanup_session(SessionResources &session);
	void run_event_stream(int client_fd, std::atomic<bool> &stop);
	const std::string &shm_name() const
	{
		return shm_name_;
	}

    private:
	nlohmann::json dispatch_shm(const std::string &op,
				    const nlohmann::json &req,
				    const std::vector<uint8_t> &blob,
				    std::vector<uint8_t> &resp_blob);
	std::string shm_name_;
	std::mutex shm_op_mutex_;
	std::atomic<int> active_streams_{ 0 };
};

} // namespace bpftime::remote

#endif
