// SPDX-License-Identifier: MIT
#include "rocm_profiler.hpp"
#include "rocm_instrumentation.hpp"
#include "rocm_probe.hpp"
#include <luthier/Common/NeverDestroyed.h>
#include <luthier/HSA/AqlPacket.h>
#include <luthier/HSA/ApiTable.h>
#include <luthier/Rocprofiler/RocprofilerSdkLibrary.h>
#include <rocprofiler-sdk/version.h>
#include <spdlog/spdlog.h>
#include <llvm/ADT/ArrayRef.h>
#include <atomic>
#include <cstddef>
#include <forward_list>
#include <mutex>

namespace bpftime::attach
{
namespace
{
// API wrappers can outlive profiler finalization. Retain only the callbacks
// that they forward to, with stable addresses across HSA reinitialization.
struct queue_api {
	decltype(&hsa_queue_create) create;
	decltype(&hsa_queue_destroy) destroy;
	decltype(&hsa_amd_queue_intercept_create) intercept;
	decltype(&hsa_amd_queue_intercept_register) monitor;
	decltype(&hsa_shut_down) shutdown;
	decltype(&hsa_executable_destroy) destroy_exec;
#ifdef HSA_AMD_QUEUE_CREATE_DESC_VERSION
	decltype(&hsa_amd_queue_create) create_desc;
	decltype(&hsa_amd_queue_set_priority) priority;
	decltype(&hsa_amd_queue_cu_set_mask) mask;
#endif
};

struct profiler {
	std::mutex mutex;
	std::optional<luthier::DynamicLibrary> sdk;
	std::forward_list<queue_api> tables;
	bool finalized = false;
	bool (*start)() noexcept = nullptr;
	void (*stop)() noexcept = nullptr;
};

std::atomic<const queue_api *> current;
std::atomic<bool> enabled;
std::atomic<uint64_t> dispatches;

void on_packets(const void *packets, uint64_t count, uint64_t, void *data,
		hsa_amd_queue_intercept_packet_writer writer)
{
	if (!enabled.load(std::memory_order_acquire))
		return writer(packets, count);

	using Packet = luthier::hsa::AqlPacket;
	for (auto &item :
	     llvm::ArrayRef(static_cast<const Packet *>(packets), count)) {
		if ([[maybe_unused]] auto *p = item.asKernelDispatch()) {
			dispatches.fetch_add(1, std::memory_order_relaxed);
			SPDLOG_DEBUG("ROCm dispatch: kernel_object={:#x}, "
				     "grid=({},{},{}), workgroup=({},{},{})",
				     p->kernel_object, p->grid_size_x,
				     p->grid_size_y, p->grid_size_z,
				     p->workgroup_size_x, p->workgroup_size_y,
				     p->workgroup_size_z);
		}
	}

	// Finalization can race with the batch, so recheck before rewriting.
	if (enabled.load(std::memory_order_acquire) && has_rocm_probes())
		instrument_rocm_packets(*static_cast<hsa_queue_t *>(data),
					packets, count, writer);
	else
		writer(packets, count);
}

// Keep the original queue alive until its replacement is fully configured.
// Luthier's PacketMonitorTrait destroys it first and uses fatal-error handling.
void monitor(const queue_api &api, hsa_queue_t *&queue, auto configure,
	     auto... args)
{
	// The queue itself is valid callback data for its entire lifetime.
	auto status = api.monitor(queue, on_packets, queue);
	if (status == HSA_STATUS_SUCCESS)
		return;

	hsa_queue_t *next = nullptr;
	if (status == HSA_STATUS_ERROR_INVALID_QUEUE &&
	    api.intercept(args..., &next) == HSA_STATUS_SUCCESS) {
		if (api.monitor(next, on_packets, next) == HSA_STATUS_SUCCESS &&
		    configure(next) &&
		    api.destroy(queue) == HSA_STATUS_SUCCESS) {
			queue = next;
			return;
		}
		api.destroy(next);
	}
	SPDLOG_WARN("ROCm cannot monitor queue; preserving original queue");
}

// All wrappers are installed only after publishing a fully populated table.
static hsa_status_t
create_queue(hsa_agent_t gpu, uint32_t size, hsa_queue_type32_t type,
	     void (*callback)(hsa_status_t, hsa_queue_t *, void *), void *data,
	     uint32_t private_size, uint32_t group_size, hsa_queue_t **out)
{
	const auto &api = *current.load();
	auto status = api.create(gpu, size, type, callback, data, private_size,
				 group_size, out);
	if (status == HSA_STATUS_SUCCESS && out && *out && enabled.load())
		monitor(
			api, *out, [](auto *) { return true; }, gpu, size, type,
			callback, data, private_size, group_size);
	return status;
}

#ifdef HSA_AMD_QUEUE_CREATE_DESC_VERSION
hsa_status_t create_queues(hsa_agent_t gpu, hsa_amd_queue_create_desc_t *descs,
			   uint32_t count)
{
	const auto &api = *current.load();
	if (!api.create_desc || !api.priority || !api.mask)
		return HSA_STATUS_ERROR_NOT_INITIALIZED;
	auto status = api.create_desc(gpu, descs, count);
	if (status != HSA_STATUS_SUCCESS || !descs || !enabled.load())
		return status;
	for (auto &d : llvm::MutableArrayRef(descs, count)) {
		if (!d.queue ||
		    d.version != HSA_AMD_QUEUE_CREATE_DESC_VERSION ||
		    d.engine_type != HSA_AMD_QUEUE_ENGINE_COMPUTE || d.flags)
			continue;
		const auto &c = d.engine.compute;
		auto configure = [&](hsa_queue_t *q) {
			return api.priority(q, d.priority) ==
				       HSA_STATUS_SUCCESS &&
			       (!c.cu_mask_count ||
				api.mask(q, c.cu_mask_count, c.cu_mask) ==
					HSA_STATUS_SUCCESS);
		};
		monitor(api, d.queue, configure, gpu,
			d.queue_size_bytes / sizeof(luthier::hsa::AqlPacket),
			c.type, d.callback, d.callback_data,
			c.private_segment_size, UINT32_MAX);
	}
	return status;
}
#endif

// Optional callbacks may be absent again after reinitialization.
template <auto member, auto cleanup> hsa_status_t before(auto... args)
{
	auto fn = current.load()->*member;
	if (!fn)
		return HSA_STATUS_ERROR_NOT_INITIALIZED;
	cleanup(args...);
	return fn(args...);
}

// A short table can still supply the queue callbacks. Check for a full
// pointer slot before reading each entry, including optional callbacks.
template <class Table, class Function>
Function entry(const Table &table, Function Table::*member)
{
	using namespace luthier::hsa;
	if (table.version.major_id != ApiTableInfo<Table>::MajorVer ||
	    table.version.minor_id % sizeof(void *) ||
	    !apiTableHasEntry(table, member))
		return nullptr;
	return table.*member;
}

void register_tables(rocprofiler_intercept_table_t type, uint64_t, uint64_t,
		     void **tables, uint64_t count, void *data) noexcept
{
	auto &s = *static_cast<profiler *>(data);
	std::lock_guard guard(s.mutex);
	if (s.finalized)
		return;
	auto *root = tables && count == 1 ?
			     static_cast<HsaApiTable *>(tables[0]) :
			     nullptr;
	if (type != ROCPROFILER_HSA_TABLE || !root ||
	    root->version.major_id != HSA_API_TABLE_MAJOR_VERSION ||
	    root->version.minor_id <
		    offsetof(HsaApiTable, amd_ext_) + sizeof(root->amd_ext_) ||
	    !root->core_ || !root->amd_ext_) {
		SPDLOG_WARN("ROCm unsupported HSA registration");
		return;
	}

	auto &core = *root->core_;
	auto &amd = *root->amd_ext_;
	const queue_api api{
		entry(core, &CoreApiTable::hsa_queue_create_fn),
		entry(core, &CoreApiTable::hsa_queue_destroy_fn),
		entry(amd, &AmdExtTable::hsa_amd_queue_intercept_create_fn),
		entry(amd, &AmdExtTable::hsa_amd_queue_intercept_register_fn),
		entry(core, &CoreApiTable::hsa_shut_down_fn),
		entry(core, &CoreApiTable::hsa_executable_destroy_fn),
#ifdef HSA_AMD_QUEUE_CREATE_DESC_VERSION
		entry(amd, &AmdExtTable::hsa_amd_queue_create_fn),
		entry(amd, &AmdExtTable::hsa_amd_queue_set_priority_fn),
		entry(amd, &AmdExtTable::hsa_amd_queue_cu_set_mask_fn),
#endif
	};
	if (!api.create || !api.destroy || !api.intercept || !api.monitor) {
		SPDLOG_WARN("ROCm queue interception unavailable");
		return;
	}
	if (api.create == create_queue)
		return;

	capture_rocm_tables(*root, *s.sdk);
	current.store(&s.tables.emplace_front(api), std::memory_order_release);
	core.hsa_queue_create_fn = create_queue;
	if (api.shutdown)
		core.hsa_shut_down_fn = before<&queue_api::shutdown,
					       suspend_rocm_instrumentation>;
	if (api.destroy_exec)
		core.hsa_executable_destroy_fn =
			before<&queue_api::destroy_exec,
			       invalidate_rocm_executable>;
#ifdef HSA_AMD_QUEUE_CREATE_DESC_VERSION
	if (api.create_desc && api.priority && api.mask)
		amd.hsa_amd_queue_create_fn = create_queues;
#endif
}

int initialize(rocprofiler_client_finalize_t, void *data) noexcept
{
	auto &s = *static_cast<profiler *>(data);
	std::unique_lock guard(s.mutex);
	if (s.finalized)
		return -1;
	if (enabled.exchange(true))
		return 0;
	guard.unlock();
	const bool attached = s.start && s.start();
	SPDLOG_INFO("ROCm profiler initialized (session: {})",
		    attached ? "ready" : "unavailable");
	return 0;
}

void finalize(void *data) noexcept
{
	auto &s = *static_cast<profiler *>(data);
	std::unique_lock guard(s.mutex);
	if (std::exchange(s.finalized, true))
		return;
	enabled.store(false, std::memory_order_release);
	guard.unlock();
	shutdown_rocm_instrumentation();
	if (s.stop)
		s.stop();
	SPDLOG_INFO("ROCm profiler finalized: {} dispatches",
		    dispatches.load());
}
} // namespace

extern "C" rocprofiler_tool_configure_result_t *
configure_rocm_profiler(uint32_t version, rocprofiler_client_id_t *client,
			bool (*start)() noexcept,
			void (*stop)() noexcept) noexcept
{
	if (!client || version / 10000 != ROCPROFILER_SDK_VERSION_MAJOR) {
		SPDLOG_WARN("ROCm incompatible ROCprofiler SDK version");
		return nullptr;
	}
	static luthier::NeverDestroyed<profiler> s;
	std::lock_guard guard(s->mutex);
	if (s->finalized)
		return nullptr;
	static rocprofiler_tool_configure_result_t config{ sizeof(config),
							   initialize, finalize,
							   &*s };
	client->name = "bpftime ROCm agent";
	if (s->sdk)
		return &config;
	// A function-address template argument emits a direct SDK symbol
	// reference in debug info. Resolve by name for runtime-only linkage.
	using Register = decltype(&rocprofiler_at_intercept_table_registration);
	auto library = llvm::expectedToOptional(
		luthier::rocprofiler::openRocprofilerSdkLibrary());
	constexpr auto name = "rocprofiler_at_intercept_table_registration";
	auto symbol = library ? library->getSymbol<void>(name) : nullptr;
	auto registration = reinterpret_cast<Register>(symbol);
	if (!registration ||
	    registration(register_tables, ROCPROFILER_HSA_TABLE, &*s) !=
		    ROCPROFILER_STATUS_SUCCESS) {
		SPDLOG_WARN("ROCm cannot register HSA table callback");
		return nullptr;
	}
	s->sdk.emplace(std::move(*library));
	s->start = start;
	s->stop = stop;
	return &config;
}
} // namespace bpftime::attach
