#include "rocm_attach_impl.hpp"
#include <luthier/Common/NeverDestroyed.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>

namespace bpftime::attach
{
namespace
{
std::mutex registry_mutex;
std::atomic<bool> active;
int next_id = 1;

// IDs increase under registry_mutex. Keep probes in dispatch order so a
// snapshot copies the vector once, retaining detached probes until completion.
rocm_probe_snapshot &registry()
{
	static luthier::NeverDestroyed<rocm_probe_snapshot> live;
	return *live;
}
} // namespace

bool has_rocm_probes() noexcept
{
	return active.load();
}

rocm_probe_snapshot snapshot_rocm_probes()
{
	std::lock_guard lock(registry_mutex);
	return registry();
}

rocm_attach_impl::~rocm_attach_impl()
{
	while (!ids.empty())
		detach_by_id(*ids.begin());
}

int rocm_attach_impl::detach_by_id(int id)
{
	std::lock_guard lock(mutex);
	if (!ids.erase(id))
		return -ENOENT;
	std::lock_guard guard(registry_mutex);
	auto &live = registry();
	live.probes.erase(std::ranges::lower_bound(live.probes, id, {}, &rocm_probe::id));
	++live.generation;
	active.store(!live.probes.empty());
	return 0;
}

int rocm_attach_impl::attach(const rocm_attach_data &data)
{
	if (data.func_name.empty())
		return -EINVAL;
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
		id, data.func_name, data.is_ret_probe, std::move(entry), std::move(*ir), data.maps));
	ids.insert(id);
	++live.generation;
	active.store(true);
	return id;
}
} // namespace bpftime::attach
