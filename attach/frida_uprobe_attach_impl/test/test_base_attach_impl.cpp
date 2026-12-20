#include "catch2/catch_test_macros.hpp"
#include "frida_uprobe_attach_impl.hpp"
#include <atomic>
#include <base_attach_impl.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

using namespace bpftime::attach;
using namespace bpftime;

namespace
{
struct reset_process_suppression_guard {
	~reset_process_suppression_guard()
	{
		process_attach_callbacks_suppressed.store(
			false, std::memory_order_seq_cst);
	}
};

extern "C" __attribute__((noinline)) int bpftime_test_exit_quiesce_target(int x)
{
	// Keep a patchable prologue even when x + 7 becomes a single lea.
	asm volatile("nop\n\tnop\n\tnop\n\tnop" : "+r"(x) : : "memory");
	return x + 7;
}

// With no per-thread override callback installed, invoke() must report
// -EINVAL; once installed it must run and return 0.
void check_override_callback(const std::function<uint64_t()> &invoke)
{
	curr_thread_override_return_callback.reset();
	REQUIRE(invoke() == static_cast<uint64_t>(-EINVAL));
	bool called = false;
	curr_thread_override_return_callback = {
		[](void *p, uint64_t, uint64_t) noexcept {
			*static_cast<bool *>(p) = true;
		},
		&called,
	};
	REQUIRE(invoke() == 0);
	REQUIRE(called);
}
} // namespace

TEST_CASE("Test bpftime_set_retval")
{
	check_override_callback([] { return bpftime_set_retval(0); });
}

TEST_CASE("Test bpftime_override_return")
{
	check_override_callback([] { return bpftime_override_return(0, 0); });
}

TEST_CASE("Process-wide callback suppression quiesces active Frida hooks")
{
	reset_process_suppression_guard reset_guard;
	process_attach_callbacks_suppressed.store(false,
						  std::memory_order_release);

	frida_attach_impl impl;
	std::atomic<uint64_t> uprobe_hits{ 0 };
	std::atomic<uint64_t> uretprobe_hits{ 0 };
	int id_enter = impl.create_uprobe_at(
		(void *)&bpftime_test_exit_quiesce_target,
		[&](const pt_regs &) {
			uprobe_hits.fetch_add(1, std::memory_order_relaxed);
		});
	int id_leave = impl.create_uretprobe_at(
		(void *)&bpftime_test_exit_quiesce_target,
		[&](const pt_regs &) {
			uretprobe_hits.fetch_add(1, std::memory_order_relaxed);
		});
	REQUIRE(id_enter >= 0);
	REQUIRE(id_leave >= 0);
	{
		attach_callback_scope scope;
		REQUIRE(scope.entered());
		REQUIRE(bpftime_test_exit_quiesce_target(3) == 10);
	}
	auto generation = current_thread_attach_event_generation;
	REQUIRE(bpftime_test_exit_quiesce_target(5) == 12);
	REQUIRE(current_thread_attach_event_generation == generation + 2);
	REQUIRE(uprobe_hits.load(std::memory_order_relaxed) == 1);
	REQUIRE(uretprobe_hits.load(std::memory_order_relaxed) == 1);

	process_attach_callbacks_suppressed.store(true,
						  std::memory_order_release);
	REQUIRE(bpftime_test_exit_quiesce_target(10) == 17);
	REQUIRE(uprobe_hits.load(std::memory_order_relaxed) == 1);
	REQUIRE(uretprobe_hits.load(std::memory_order_relaxed) == 1);

	{
		attach_callback_scope suppressed_scope;
		REQUIRE_FALSE(suppressed_scope.entered());
	}

	REQUIRE(impl.detach_by_id(id_enter) == 0);
	REQUIRE(impl.detach_by_id(id_leave) == 0);
}

TEST_CASE("Detached background threads calling hooked target survive std::exit")
{
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		alarm(15);
		auto *impl = new frida_attach_impl();
		std::atomic<uint64_t> hits{ 0 };
		auto probe = [&](const pt_regs &) {
			hits.fetch_add(1, std::memory_order_relaxed);
		};
		impl->create_uprobe_at(
			(void *)&bpftime_test_exit_quiesce_target, probe);
		impl->create_uretprobe_at(
			(void *)&bpftime_test_exit_quiesce_target, probe);
		REQUIRE(std::atexit([]() {
			process_attach_callbacks_suppressed.store(
				true, std::memory_order_release);
		}) == 0);
		for (int i = 0; i < 4; ++i) {
			std::thread([i]() {
				for (uint64_t iter = 0;; ++iter) {
					(void)bpftime_test_exit_quiesce_target(
						static_cast<int>(iter) + i);
				}
			}).detach();
		}
		while (hits.load(std::memory_order_relaxed) < 500)
			std::this_thread::yield();
		std::exit(0);
	}
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}

TEST_CASE("Detaching an unknown frida attach id reports -ENOENT")
{
	// A fresh manager holds no entries, exercising the not-found branch
	// directly, independent of any live intercept in this environment.
	frida_attach_impl impl;
	REQUIRE(impl.detach_by_id(1234567) == -ENOENT);
}
