#include "nv_gpu_gdrcopy.hpp"

#include "nv_gpu_gdrcopy_abi.hpp"

#include "bpftime_config.hpp"
#include "bpftime_shm.hpp"
#include "spdlog/spdlog.h"

#include <cstddef>

#if defined(BPFTIME_ENABLE_GDRCOPY)
#include <atomic>
#include <dlfcn.h>
#include <type_traits>

namespace bpftime
{
namespace gpu
{
namespace gdrcopy
{
namespace
{
using gdr_t = detail::gdr_t;
using gdr_mh_t = detail::gdr_mh_t;
using gdr_info_t = detail::gdr_info_t;
constexpr uint32_t kGdrPinDefaultFlags = detail::kGdrPinDefaultFlags;

constexpr const char *kGdrcopyLibraryNames[] = {
	"libgdrapi.so",
	"libgdrapi.so.2",
};

// Function table for libgdrapi loaded via dlopen so that
// binaries can still run on systems without GDRCopy installed.
struct gdrcopy_function_table {
	void *lib_handle = nullptr;
	// 0 = uninitialized, 1 = loading, 2 = ready, 3 = unavailable
	std::atomic<uint8_t> init_state{ 0 };

	gdr_t (*gdr_open_fn)() = nullptr;
	int (*gdr_close_fn)(gdr_t) = nullptr;
	int (*gdr_pin_buffer_fn)(gdr_t, unsigned long, size_t, uint64_t,
				 uint32_t, gdr_mh_t *) = nullptr;
	int (*gdr_pin_buffer_v2_fn)(gdr_t, unsigned long, size_t, uint32_t,
				    gdr_mh_t *) = nullptr;
	int (*gdr_unpin_buffer_fn)(gdr_t, gdr_mh_t) = nullptr;
	int (*gdr_map_fn)(gdr_t, gdr_mh_t, void **, size_t) = nullptr;
	int (*gdr_unmap_fn)(gdr_t, gdr_mh_t, void *, size_t) = nullptr;
	int (*gdr_get_info_fn)(gdr_t, gdr_mh_t, gdr_info_t *) = nullptr;
	int (*gdr_copy_from_mapping_fn)(gdr_mh_t, void *, const void *,
					size_t) = nullptr;
};
static_assert(std::is_trivially_destructible_v<gdrcopy_function_table>);
static gdrcopy_function_table g_gdrcopy_table;

bool ensure_gdrcopy_symbols_loaded(gdrcopy_function_table &function_table,
				   const char *map_type_name)
{
	const uint8_t cur =
		function_table.init_state.load(std::memory_order_acquire);
	if (cur == 2)
		return true;
	if (cur != 0)
		return false;
	uint8_t expected = 0;
	if (!function_table.init_state.compare_exchange_strong(
		    expected, 1, std::memory_order_acq_rel,
		    std::memory_order_acquire))
		return expected == 2;

	for (const char *library_name : kGdrcopyLibraryNames) {
		function_table.lib_handle =
			dlopen(library_name, RTLD_LAZY | RTLD_LOCAL);
		if (function_table.lib_handle) {
			break;
		}
	}

	if (!function_table.lib_handle) {
		SPDLOG_INFO(
			"GDRCopy requested for {} but libgdrapi.so is not available; falling back to cuMemcpy",
			map_type_name);
		function_table.init_state.store(3, std::memory_order_release);
		return false;
	}

	auto load = [&](auto &fn, const char *symbol) -> bool {
		fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(
			dlsym(function_table.lib_handle, symbol));
		if (!fn) {
			SPDLOG_ERROR(
				"Failed to resolve {} from libgdrapi.so",
				symbol);
			return false;
		}
		return true;
	};

	bool ok = true;
	ok &= load(function_table.gdr_open_fn, "gdr_open");
	ok &= load(function_table.gdr_close_fn, "gdr_close");
	ok &= load(function_table.gdr_pin_buffer_fn, "gdr_pin_buffer");
	// Optional helpers
	function_table.gdr_pin_buffer_v2_fn =
		reinterpret_cast<decltype(function_table.gdr_pin_buffer_v2_fn)>(
			dlsym(function_table.lib_handle, "gdr_pin_buffer_v2"));
	ok &= load(function_table.gdr_unpin_buffer_fn, "gdr_unpin_buffer");
	ok &= load(function_table.gdr_map_fn, "gdr_map");
	ok &= load(function_table.gdr_unmap_fn, "gdr_unmap");
	ok &= load(function_table.gdr_get_info_fn, "gdr_get_info");
	ok &= load(function_table.gdr_copy_from_mapping_fn,
		  "gdr_copy_from_mapping");

	if (!ok) {
		SPDLOG_ERROR(
			"libgdrapi.so found but some required symbols are missing; disabling GDRCopy fast-path");
		dlclose(function_table.lib_handle);
		function_table.lib_handle = nullptr;
		function_table.init_state.store(3, std::memory_order_release);
		return false;
	}

	function_table.init_state.store(2, std::memory_order_release);
	return true;
}

struct gdrcopy_mapping_state {
	bool attempted = false;
	bool enabled = false;

	gdr_t gdr_context = nullptr;
	gdr_mh_t gdr_memory_handle{};
	void *mapped_bar_address = nullptr;
	uint8_t *mapped_cpu_base = nullptr;
	uint64_t total_buffer_size = 0;
};

// Fixed-capacity .bss slot table (one entry per GPU map, keyed by owner
// pointer): lock-free single-writer publication + reader refcount so
// destroy never unmaps a BAR mapping while readers are active.
constexpr uint32_t kSlotWriting = 1u << 0;
constexpr uint32_t kSlotReady = 1u << 1;
constexpr uint32_t kSlotClosing = 1u << 2;
constexpr uint32_t kSlotReaderInc = 1u << 3;
constexpr size_t kGdrcopyMappingSlotCount = 256;

struct gdrcopy_slot {
	std::atomic<const void *> key{ nullptr };
	std::atomic<uint32_t> state{ 0 };
	gdrcopy_mapping_state value;
};

struct gdrcopy_mapping_table {
	gdrcopy_slot slots[kGdrcopyMappingSlotCount];
};
static_assert(std::is_trivially_destructible_v<gdrcopy_mapping_table>);
static gdrcopy_mapping_table mapping_table;

void teardown_gdrcopy_slot(gdrcopy_slot &slot)
{
	gdrcopy_mapping_state &mapping = slot.value;
	if (mapping.enabled && mapping.gdr_context) {
		if (g_gdrcopy_table.gdr_unmap_fn) {
			g_gdrcopy_table.gdr_unmap_fn(
				mapping.gdr_context, mapping.gdr_memory_handle,
				mapping.mapped_bar_address,
				mapping.total_buffer_size);
		}
		if (g_gdrcopy_table.gdr_unpin_buffer_fn) {
			g_gdrcopy_table.gdr_unpin_buffer_fn(
				mapping.gdr_context, mapping.gdr_memory_handle);
		}
		if (g_gdrcopy_table.gdr_close_fn) {
			g_gdrcopy_table.gdr_close_fn(mapping.gdr_context);
		}
	}
	slot.value = {};
	slot.key.store(nullptr, std::memory_order_release);
	slot.state.store(0, std::memory_order_release);
}

// Drops one reader pin; the last reader of a CLOSING slot tears it down.
void release_reader_pin(gdrcopy_slot &slot)
{
	uint32_t prev =
		slot.state.fetch_sub(kSlotReaderInc, std::memory_order_acq_rel);
	if ((prev & kSlotClosing) && (prev >> 3) == 1)
		teardown_gdrcopy_slot(slot);
}

// Pins an existing READY slot for reading (is_writer=false) or reserves a
// fresh WRITING slot (is_writer=true); returns nullptr to fail open when busy,
// closing, or full.
gdrcopy_slot *acquire_mapping_slot(const void *key, bool &is_writer)
{
	gdrcopy_slot *free_slot = nullptr;
	for (auto &slot : mapping_table.slots) {
		if (slot.key.load(std::memory_order_acquire) == key) {
			uint32_t s = slot.state.load(std::memory_order_acquire);
			while ((s & (kSlotWriting | kSlotReady | kSlotClosing)) ==
			       kSlotReady) {
				if (slot.state.compare_exchange_weak(
					    s, s + kSlotReaderInc,
					    std::memory_order_acq_rel,
					    std::memory_order_acquire)) {
					// The slot may have been torn down and
					// reused by another map between the key
					// check and the pin; the pin keeps the key
					// stable, so check it once more.
					if (slot.key.load(std::memory_order_acquire) !=
					    key) {
						release_reader_pin(slot);
						return nullptr;
					}
					is_writer = false;
					return &slot;
				}
			}
			return nullptr;
		}
		if (!free_slot &&
		    slot.state.load(std::memory_order_acquire) == 0)
			free_slot = &slot;
	}
	if (!free_slot)
		return nullptr;
	uint32_t expected = 0;
	if (!free_slot->state.compare_exchange_strong(
		    expected, kSlotWriting, std::memory_order_acq_rel,
		    std::memory_order_acquire))
		return nullptr;
	// seq_cst on the key store and on the verification loads: with
	// release/acquire the store may be ordered after the loads (store-load
	// reordering), so two writers of the same key could each miss the
	// other's slot and both publish it.
	free_slot->key.store(key, std::memory_order_seq_cst);
	for (auto &slot : mapping_table.slots) {
		if (&slot != free_slot &&
		    slot.key.load(std::memory_order_seq_cst) == key) {
			free_slot->key.store(nullptr,
					     std::memory_order_release);
			// A destroy may have marked this slot CLOSING after
			// seeing our key; then the reset is ours to finish.
			uint32_t writing = kSlotWriting;
			if (!free_slot->state.compare_exchange_strong(
				    writing, 0, std::memory_order_acq_rel,
				    std::memory_order_acquire))
				teardown_gdrcopy_slot(*free_slot);
			return nullptr;
		}
	}
	is_writer = true;
	return free_slot;
}

struct gdrcopy_slot_guard {
	gdrcopy_slot *slot;
	bool is_writer;
	~gdrcopy_slot_guard()
	{
		if (is_writer) {
			uint32_t expected = kSlotWriting;
			if (!slot->state.compare_exchange_strong(
				    expected, kSlotReady,
				    std::memory_order_acq_rel,
				    std::memory_order_acquire))
				teardown_gdrcopy_slot(*slot);
		} else {
			release_reader_pin(*slot);
		}
	}
};

bool gdrcopy_enabled_for_per_key_bytes(uint64_t per_key_bytes)
{
	const auto &config = bpftime::bpftime_get_runtime_config();
	if (!config.enable_gpu_gdrcopy) {
		return false;
	}
	if (config.gpu_gdrcopy_max_per_key_bytes != 0 &&
	    per_key_bytes > config.gpu_gdrcopy_max_per_key_bytes) {
		return false;
	}
	return true;
}

} // namespace

bool copy_from_device_to_host_with_gdrcopy(const void *mapping_key,
					   const char *map_type_name,
					   CUdeviceptr device_base,
					   uint64_t total_buffer_size,
					   uint64_t copy_offset_bytes,
					   void *destination,
					   uint64_t copy_size_bytes,
					   uint64_t per_key_bytes)
{
	if (!mapping_key || !map_type_name || !destination) {
		return false;
	}
	if (copy_offset_bytes + copy_size_bytes > total_buffer_size) {
		return false;
	}

	if (!gdrcopy_enabled_for_per_key_bytes(per_key_bytes) ||
	    !ensure_gdrcopy_symbols_loaded(g_gdrcopy_table, map_type_name)) {
		return false;
	}

	bool is_writer = false;
	gdrcopy_slot *slot = acquire_mapping_slot(mapping_key, is_writer);
	if (!slot)
		return false;
	gdrcopy_slot_guard slot_guard{ slot, is_writer };
	gdrcopy_mapping_state &state = slot->value;

	if (!state.attempted) {
		state.attempted = true;

		auto &function_table = g_gdrcopy_table;

		auto gdr_context_local = function_table.gdr_open_fn();
		if (!gdr_context_local) {
			SPDLOG_ERROR(
				"gdr_open() failed for {}; falling back to cuMemcpy",
				map_type_name);
			return false;
		}

		gdr_mh_t gdr_memory_handle_local{};
		int gdr_status = -1;
		if (function_table.gdr_pin_buffer_v2_fn) {
			gdr_status = function_table.gdr_pin_buffer_v2_fn(
				gdr_context_local,
				static_cast<unsigned long>(device_base),
				total_buffer_size, kGdrPinDefaultFlags,
				&gdr_memory_handle_local);
		}
		if (gdr_status != 0) {
			gdr_status = function_table.gdr_pin_buffer_fn(
				gdr_context_local,
				static_cast<unsigned long>(device_base),
				total_buffer_size, 0, 0,
				&gdr_memory_handle_local);
		}

		if (gdr_status != 0) {
			SPDLOG_WARN(
				"gdr_pin_buffer() failed for {} (status={}); disabling GDRCopy path",
				map_type_name, gdr_status);
			function_table.gdr_close_fn(gdr_context_local);
			return false;
		}

		void *mapped_bar_address_local = nullptr;
		gdr_status = function_table.gdr_map_fn(
			gdr_context_local, gdr_memory_handle_local,
			&mapped_bar_address_local, total_buffer_size);
		if (gdr_status != 0) {
			SPDLOG_WARN(
				"gdr_map() failed for {} (status={}); disabling GDRCopy path",
				map_type_name, gdr_status);
			function_table.gdr_unpin_buffer_fn(
				gdr_context_local, gdr_memory_handle_local);
			function_table.gdr_close_fn(gdr_context_local);
			return false;
		}

		gdr_info_t mapping_info{};
		gdr_status = function_table.gdr_get_info_fn(
			gdr_context_local, gdr_memory_handle_local,
			&mapping_info);
		if (gdr_status != 0) {
			SPDLOG_WARN(
				"gdr_get_info() failed for {} (status={}); disabling GDRCopy path",
				map_type_name, gdr_status);
			function_table.gdr_unmap_fn(
				gdr_context_local, gdr_memory_handle_local,
				mapped_bar_address_local, total_buffer_size);
			function_table.gdr_unpin_buffer_fn(
				gdr_context_local, gdr_memory_handle_local);
			function_table.gdr_close_fn(gdr_context_local);
			return false;
		}

		auto base_offset = static_cast<uintptr_t>(device_base) -
				   static_cast<uintptr_t>(mapping_info.va);
		if (base_offset >= mapping_info.mapped_size) {
			SPDLOG_WARN(
				"gdrcopy mapping for {} returned unexpected VA range (base={:x}, va={:x}, mapped_size={}); disabling GDRCopy path",
				map_type_name, (uintptr_t)device_base,
				(uintptr_t)mapping_info.va,
				(uint64_t)mapping_info.mapped_size);
			function_table.gdr_unmap_fn(
				gdr_context_local, gdr_memory_handle_local,
				mapped_bar_address_local, total_buffer_size);
			function_table.gdr_unpin_buffer_fn(
				gdr_context_local, gdr_memory_handle_local);
			function_table.gdr_close_fn(gdr_context_local);
			return false;
		}

		auto *mapped_cpu_base_local =
			static_cast<uint8_t *>(mapped_bar_address_local) +
			base_offset;

		state.gdr_context = gdr_context_local;
		state.gdr_memory_handle = gdr_memory_handle_local;
		state.mapped_bar_address = mapped_bar_address_local;
		state.mapped_cpu_base = mapped_cpu_base_local;
		state.total_buffer_size = total_buffer_size;
		state.enabled = true;

		SPDLOG_INFO(
			"gdrcopy enabled for {}: device_base={:x}, mapped_cpu_base={:x}, total_size={}, mapped_size={}",
			map_type_name, (uintptr_t)device_base,
			(uintptr_t)mapped_cpu_base_local, total_buffer_size,
			(uint64_t)mapping_info.mapped_size);
	}

	if (!state.enabled) {
		return false;
	}

	auto &function_table = g_gdrcopy_table;
	auto *source = state.mapped_cpu_base + copy_offset_bytes;
	int gdr_status = function_table.gdr_copy_from_mapping_fn(
		state.gdr_memory_handle, destination, source, copy_size_bytes);
	if (gdr_status != 0) {
		SPDLOG_WARN(
			"gdr_copy_from_mapping failed for {} (status={}); falling back to cuMemcpy",
			map_type_name, gdr_status);
		return false;
	}

	return true;
}

void destroy_gdrcopy_mapping_for_owner(const void *mapping_key,
				       const char *map_type_name,
				       uint64_t)
{
	if (!mapping_key || !map_type_name) {
		return;
	}

	for (auto &slot : mapping_table.slots) {
		if (slot.key.load(std::memory_order_acquire) != mapping_key)
			continue;
		// Mark CLOSING only on an occupied slot that is not closing
		// yet: a writer that lost the reservation race may free the
		// slot between the key check and here, and an unconditional
		// fetch_or would then leave a keyless CLOSING slot that nothing
		// ever frees. If the slot was reused by another map in that
		// window, that map's mapping is torn down and re-created on its
		// next lookup; clearing the flag again instead could drop a
		// CLOSING set by that map's own destroy.
		uint32_t prev = slot.state.load(std::memory_order_acquire);
		bool marked = false;
		while (prev != 0 && !(prev & kSlotClosing)) {
			if (slot.state.compare_exchange_weak(
				    prev, prev | kSlotClosing,
				    std::memory_order_acq_rel,
				    std::memory_order_acquire)) {
				marked = true;
				break;
			}
		}
		if (marked && (prev & kSlotReady) && (prev >> 3) == 0)
			teardown_gdrcopy_slot(slot);
	}
}

} // namespace gdrcopy
} // namespace gpu
} // namespace bpftime

#else

namespace bpftime
{
namespace gpu
{
namespace gdrcopy
{
bool copy_from_device_to_host_with_gdrcopy(const void *, const char *,
					   CUdeviceptr, uint64_t, uint64_t,
					   void *, uint64_t, uint64_t)
{
	return false;
}

void destroy_gdrcopy_mapping_for_owner(const void *, const char *, uint64_t)
{
}
} // namespace gdrcopy
} // namespace gpu
} // namespace bpftime

#endif
