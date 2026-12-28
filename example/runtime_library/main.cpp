// SPDX-License-Identifier: MIT
#include "bpftime_shm.h"
#include <bpftime_attach_ops.h>
#include <ebpf-vm.h>
#include <linux/bpf.h>
#include <cstdlib>
#include <charconv>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>

static void require(bool ok, const char *message)
{
	if (!ok)
		throw std::runtime_error(message);
}

// This executable owns the entire runtime session, including error paths.
struct session {
	bool owns_shm = false;
	int map_fd = -1, prog_fd = -1, event_fd = -1, link_fd = -1;
	std::unique_ptr<bpftime_attach_ctx, decltype(&bpftime_attach_ctx_destroy)>
		ctx{ nullptr, bpftime_attach_ctx_destroy };

	~session()
	{
		ctx.reset();
		for (int fd : { link_fd, event_fd, prog_fd, map_fd }) {
			if (fd >= 0) {
				bpftime_close(fd); // Remove the handler (may cascade).
				::close(fd); // These APIs allocated real /dev/null fds.
			}
		}
		if (owns_shm) {
			bpftime_destroy_global_shm(); // Unmap this process.
			bpftime_remove_global_shm(); // Unlink only our unique name.
		}
	}
};

static uint64_t read_counter(int fd)
{
	const uint32_t key = 0;
	const void *value = bpftime_map_lookup_elem(fd, &key);
	require(value != nullptr, "counter lookup failed");
	uint64_t count;
	std::memcpy(&count, value, sizeof(count));
	return count; // The returned map pointer must not outlive the map.
}

static uint64_t run_lifecycle(uint32_t events, bool jit)
{
	constexpr int event_type = 2001;
	struct link {
		int id = -1;
		bpftime_attach_run_fn run = nullptr;
		void *ctx = nullptr;
	} source;
	session s;
	require(setenv("BPFTIME_VM_NAME", "ubpf", 1) == 0 &&
			setenv("BPFTIME_HELPER_GROUPS", "shm_map", 1) == 0,
		"setting helper groups failed");
	require((jit ? unsetenv("BPFTIME_DISABLE_JIT")
		     : setenv("BPFTIME_DISABLE_JIT", "1", 1)) == 0,
		"setting JIT mode failed");
	// Never open or remove an existing session, even on a name collision.
	bpftime_initialize_global_shm(SHM_CREATE_ONLY);
	require(bpftime_global_shm_is_initialized(),
		"SHM initialization failed");
	s.owns_shm = true;

	// 1. Create and initialize a one-entry userspace counter map.
	bpf_map_attr attr {};
	attr.type = static_cast<uint32_t>(BPF_MAP_TYPE_ARRAY);
	attr.key_size = sizeof(uint32_t);
	attr.value_size = sizeof(uint64_t);
	attr.max_ents = 1;
	s.map_fd = bpftime_maps_create(-1, "counter", attr);
	require(s.map_fd >= 0, "map creation failed");
	const uint32_t key = 0;
	const uint64_t zero = 0;
	require(bpftime_map_update_elem(s.map_fd, &key, &zero, 0) == 0,
		"counter initialization failed");

	// 2. Readable eBPF: value = map_lookup(counter, &key); (*value)++.
	// LDDW with src_reg=1 tells the VM to resolve the map fd at load time.
	const ebpf_inst insns[] = {
		{ EBPF_OP_STW,       10, 0, -4, 0 }, // stack key = 0
		{ EBPF_OP_LDDW,       1, 1,  0, s.map_fd },
		{ 0,                 0, 0,  0, 0 }, // second half of LDDW
		{ EBPF_OP_MOV64_REG,  2, 10, 0, 0 }, // r2 = stack pointer
		{ EBPF_OP_ADD64_IMM,  2, 0,  0, -4 }, // r2 = &key
		{ EBPF_OP_CALL,       0, 0,  0, 1 }, // bpf_map_lookup_elem
		{ EBPF_OP_JEQ_IMM,    0, 0,  5, 0 }, // null -> failure
		{ EBPF_OP_LDXDW,      1, 0,  0, 0 }, // r1 = *value
		{ EBPF_OP_ADD64_IMM,  1, 0,  0, 1 }, // r1++
		{ EBPF_OP_STXDW,      0, 1,  0, 0 }, // *value = r1
		{ EBPF_OP_MOV64_IMM,  0, 0,  0, 0 }, // return success
		{ EBPF_OP_EXIT,       0, 0,  0, 0 },
		{ EBPF_OP_MOV64_IMM,  0, 0,  0, -1 }, // return failure
		{ EBPF_OP_EXIT,       0, 0,  0, 0 },
	};
	// Program type 0: a custom userspace event, with no kernel context ABI.
	s.prog_fd = bpftime_progs_create(-1, insns, std::size(insns),
					"count_event", 0);
	require(s.prog_fd >= 0, "program handler creation failed");

	// 3. Register a cooperative event source and create its handler/link.
	s.ctx.reset(bpftime_attach_ctx_create());
	// The interpreter checks accesses against the declared context/stack.
	// Expose this map's single value as context so its helper-returned pointer
	// is in bounds. The program itself does not read the context register.
	void *counter_memory = bpftime_get_array_map_raw_data(s.map_fd);
	require(counter_memory != nullptr, "array value memory unavailable");
	bpftime_attach_ops ops{};
	ops.create_attach_with_ebpf_callback = [](void *self, bpftime_attach_run_fn run,
						  void *ctx, const void *data, int type) {
		auto *s = static_cast<link *>(self);
		if (s->id != -1 || type != event_type) return -1;
		if (!run || !data) return -EINVAL;
		*s = { 1, run, ctx };
		return 1;
	};
	ops.detach_by_id = [](void *self, int id) {
		auto *s = static_cast<link *>(self);
		if (id == -1 || s->id != id) return -1;
		*s = {};
		return 0;
	};
	// This event has no payload. Use the source itself as its marker.
	ops.parse_private_data = [](void *self, const char *, void **out) {
		*out = self;
		return 0;
	};
	ops.free_private_data = [](void *) {};
	ops.destroy = [](void *self) { *static_cast<link *>(self) = {}; };
	require(s.ctx && bpftime_attach_ctx_register_ops(
				 s.ctx.get(), &event_type, 1, &ops, &source) == 0,
		"registration failed");
	auto trigger = [&]() {
		if (!source.run)
			return 1;
		uint64_t result = 0;
		int err = source.run(source.ctx, counter_memory, sizeof(uint64_t),
				     &result);
		return err < 0 ? err : (result == 0 ? 0 : -1);
	};
	require(trigger() == 1, "unattached event executed");
	s.event_fd = bpftime_add_custom_perf_event(event_type, "counter");
	require(s.event_fd >= 0, "event creation failed");
	s.link_fd = bpftime_link_create(-1, s.prog_fd, s.event_fd,
					BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE, 0);
	require(s.link_fd >= 0, "link creation failed");

	// 4. Instantiate the VM, register map helpers, load and attach.
	require(bpftime_attach_ctx_init_from_handlers(s.ctx.get(), nullptr) == 0,
		"attach context initialization failed");
	// Initialization can return zero after an individual handler failure.
	require(source.id != -1, "event was not attached");

	// 5. Trigger real BPF execution, then read the map.
	require(read_counter(s.map_fd) == 0, "new counter was not zero");
	for (uint32_t i = 0; i < events; ++i)
		require(trigger() == 0, "BPF execution failed");
	uint64_t count = read_counter(s.map_fd);
	require(count == events, "event count mismatch");

	// 6. Detach before releasing programs/maps and prove it stops execution.
	require(bpftime_attach_ctx_detach_all(s.ctx.get()) == 0,
		"detach failed");
	require(source.id == -1, "event remained attached");
	require(trigger() == 1, "detached event executed");
	require(read_counter(s.map_fd) == count, "counter changed after detach");
	return count; // session releases context, handlers, fds and SHM.
}

static uint32_t number(std::string_view text)
{
	uint32_t value = 0;
	auto [end, err] = std::from_chars(text.data(), text.data() + text.size(),
					value);
	require(err == std::errc {} && end == text.data() + text.size(),
		"expected an unsigned integer");
	return value;
}

static size_t open_fd_count()
{
#ifdef __APPLE__
	auto entries = std::filesystem::directory_iterator("/dev/fd");
#else
	auto entries = std::filesystem::directory_iterator("/proc/self/fd");
#endif
	return std::distance(begin(entries), end(entries));
}

int main(int argc, char **argv)
{
	try {
		require(argc <= 4, "usage: runtime_library [events [cycles [interpreter|jit]]]");
		const uint32_t events = argc > 1 ? number(argv[1]) : 5;
		const uint32_t cycles = argc > 2 ? number(argv[2]) : 1;
		const std::string mode = argc > 3 ? argv[3] : "interpreter";
		require(cycles > 0 && (mode == "interpreter" || mode == "jit"),
			"cycles must be positive; mode must be interpreter or jit");
		const std::string name =
			"/bpt-" + std::to_string(getpid()) + "-" +
			std::to_string(static_cast<uint32_t>(
				std::chrono::steady_clock::now()
					.time_since_epoch()
					.count()));
		require(setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1) == 0,
			"setting private SHM name failed");
		std::cout << "shm=" << name << '\n';
		const size_t fds = open_fd_count();
		for (uint32_t i = 0; i < cycles; ++i) {
			uint64_t count = run_lifecycle(events, mode == "jit");
			require(open_fd_count() == fds, "file descriptors leaked");
			require(bpftime_rs_shm_status(name.c_str()) == -ENOENT,
				"shared memory leaked");
			std::cout << "cycle=" << i + 1 << " events=" << events
				  << " count=" << count << " detached_count="
				  << count << '\n';
		}
		std::cout << "cleanup=ok\n";
		return 0;
	} catch (const std::exception &error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
