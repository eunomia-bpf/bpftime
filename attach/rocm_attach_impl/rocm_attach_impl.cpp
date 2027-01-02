#include "rocm_attach_impl.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <pthread.h>

namespace bpftime::attach
{
namespace
{
using enum std::memory_order;
std::mutex registry_mutex;
// 0 = idle, 1 = used, 2 = active probes, -1 = forked child after parent use.
std::atomic<int> state{ 0 };
const int atfork_rc = pthread_atfork(nullptr, nullptr, [] {
	if (state.load(relaxed) > 0)
		state.store(-1, release);
});
int next_id = 1;

// IDs increase under registry_mutex. Keep probes in dispatch order so a
// snapshot copies the vector once, retaining detached probes until completion.
rocm_probe_snapshot &registry()
{
	static auto *live = new rocm_probe_snapshot{};
	return *live;
}
} // namespace

bool has_rocm_probes() noexcept
{
	return state.load(acquire) == 2;
}

rocm_probe_snapshot snapshot_rocm_probes()
{
	if (state.load(acquire) < 0)
		return {};
	std::lock_guard lock(registry_mutex);
	return registry();
}

rocm_attach_impl::~rocm_attach_impl()
{
	while (state.load(acquire) >= 0 && !ids.empty())
		detach_by_id(*ids.begin());
}

int rocm_attach_impl::detach_by_id(int id)
{
	if (state.load(acquire) < 0)
		return -EPERM;
	std::lock_guard lock(mutex);
	if (!ids.erase(id))
		return -ENOENT;
	std::lock_guard guard(registry_mutex);
	auto &live = registry();
	live.probes.erase(
		std::ranges::lower_bound(live.probes, id, {}, &rocm_probe::id));
	++live.generation;
	state.store(live.probes.empty() ? 1 : 2, release);
	return 0;
}

int rocm_attach_impl::attach(const rocm_attach_data &data)
{
	if (data.func_name.empty())
		return -EINVAL;
	if (atfork_rc != 0)
		return -ENOMEM;
	if (int idle = 0;
	    !state.compare_exchange_strong(idle, 1, acq_rel, acquire) &&
	    idle < 0)
		return -EPERM;
	std::lock_guard lock(mutex);
	std::lock_guard guard(registry_mutex);
	if (next_id == INT_MAX)
		return -EOVERFLOW;

	const int id = next_id++;
	auto entry = "bpftime_rocm_probe_" + std::to_string(id);
	auto ir = compile_rocm_ebpf(data.instructions, entry, data.maps);
	if (!ir)
		return -EINVAL;
	auto &live = registry();
	live.probes.push_back(std::make_shared<rocm_probe>(
		id, data.func_name, data.is_ret_probe, std::move(entry),
		std::move(*ir), data.maps));
	ids.insert(id);
	++live.generation;
	state.store(2, release);
	return id;
}
} // namespace bpftime::attach
