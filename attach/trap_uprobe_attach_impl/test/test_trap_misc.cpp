// Private data parsing, function address resolution, and SIGTRAP chaining.
#include "trap_test_common.hpp"
#include "uprobe_attach_private_data.hpp"
#include "uprobe_attach_utils.hpp"
#include <trap_uprobe_attach_impl.hpp>
#include <catch2/catch_test_macros.hpp>
#include <climits>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace bpftime;
using namespace bpftime::attach::trap;
using namespace bpftime::attach;

extern "C" TRAP_TEST_TARGET int __trap_private_data_target(int x)
{
	asm("");
	return x + 1;
}

TEST_CASE("Trap backend: teardown skips an already detached entry")
{
	auto addr = (uintptr_t)&__trap_private_data_target;
	{
		trap_attach_impl man;
		int id = man.create_uprobe_at((void *)addr, [](const pt_regs &) {});
		REQUIRE(id >= 0);
		// Remove the backend entry while leaving the manager's record stale.
		bool removed = false;
		REQUIRE(bpftime_trap_detach((uintptr_t)&man, addr, id,
					    &removed) == 0);
		REQUIRE(removed);
		REQUIRE(man.detach_by_func_addr((void *)addr) == -ENOENT);
	}
	REQUIRE(__trap_private_data_target(41) == 42);
}

TEST_CASE("Trap backend: empty callbacks are rejected before interception")
{
	trap_attach_impl man;
	REQUIRE(man.create_uprobe_at((void *)&__trap_private_data_target, {}) ==
		-EINVAL);
	REQUIRE(man.create_uretprobe_at((void *)&__trap_private_data_target,
					{}) == -EINVAL);
	REQUIRE(man.create_uprobe_override_at(
			(void *)&__trap_private_data_target, {}) == -EINVAL);
	REQUIRE(__trap_private_data_target(41) == 42);
}

TEST_CASE("Trap backend: callback cannot enter the detach control path")
{
	trap_attach_impl man;
	int callback_error = 0;
	int id = man.create_uprobe_at(
		(void *)&__trap_private_data_target,
		[&](const pt_regs &) {
			callback_error = man.detach_by_id(id);
		});
	REQUIRE(id >= 0);
	REQUIRE(__trap_private_data_target(41) == 42);
	REQUIRE(callback_error == -EOPNOTSUPP);
	REQUIRE(man.detach_by_id(id) == 0);
}

static std::string self_exe()
{
	char buf[PATH_MAX] = {};
	ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
	REQUIRE(n > 0);
	return std::string(buf, (size_t)n);
}

TEST_CASE("Trap backend: private data from a plain address")
{
	uprobe_attach_private_data priv;
	REQUIRE(priv.initialize_from_string("123456") == 0);
	REQUIRE(priv.addr == 123456);
	REQUIRE(priv.module_name.empty());
	REQUIRE(priv.to_string() == "123456");
}

TEST_CASE("Trap backend: private data from module and offset")
{
	auto exe = self_exe();
	void *base = get_module_base_addr("");
	REQUIRE(base != nullptr);
	REQUIRE(get_module_base_addr(exe.c_str()) == base);
	uintptr_t offset = (uintptr_t)&__trap_private_data_target -
			   (uintptr_t)base;
	uprobe_attach_private_data priv;
	REQUIRE(priv.initialize_from_string(exe + ":" +
					    std::to_string(offset)) == 0);
	REQUIRE(priv.addr == (uintptr_t)&__trap_private_data_target);
	REQUIRE(priv.module_name == exe);
}

TEST_CASE("Trap backend: private data rejects malformed input")
{
	uprobe_attach_private_data priv;
	REQUIRE(priv.initialize_from_string("/bin/ls:") == -EINVAL);
	REQUIRE(priv.initialize_from_string("not-a-number") == -EINVAL);
	REQUIRE(priv.initialize_from_string("/proc/1/map_files/0-0:1") ==
		-ENOENT);
}

TEST_CASE("Trap backend: map_files module names resolve to the mapped path")
{
	REQUIRE(resolve_mapped_module_path("/usr/lib/libc.so.6") ==
		std::string("/usr/lib/libc.so.6"));
	// A range belonging to another process cannot be resolved.
	REQUIRE(!resolve_mapped_module_path("/proc/1/map_files/1000-2000"));
}

// Not exported from the executable (no -rdynamic), so dlsym cannot find it
// and the ELF symbol table must be consulted.
extern "C" TRAP_TEST_TARGET int __trap_resolve_me(int x)
{
	asm("");
	return x * 3;
}

TEST_CASE("Trap backend: resolve functions of the executable by name")
{
	REQUIRE(dlsym(RTLD_DEFAULT, "__trap_resolve_me") == nullptr);
	REQUIRE(find_function_addr_by_name("__trap_resolve_me") ==
		(void *)&__trap_resolve_me);
	REQUIRE(find_function_addr_by_name("__trap_does_not_exist") == nullptr);
	REQUIRE(find_function_addr_by_name(nullptr) == nullptr);
}

TEST_CASE("Trap backend: resolve exported functions of shared libraries")
{
	void *m = find_function_addr_by_name("malloc");
	REQUIRE(m != nullptr);
	REQUIRE(m == dlsym(RTLD_DEFAULT, "malloc"));
	Dl_info info{};
	REQUIRE(dladdr(m, &info) != 0);
	REQUIRE(find_module_export_by_name(info.dli_fname, "malloc") == m);
	REQUIRE(find_module_export_by_name(info.dli_fname, "__no_such__") ==
		nullptr);
	REQUIRE(find_module_export_by_name("/no/such/lib.so", "malloc") ==
		nullptr);
	void *libc_base = get_module_base_addr(info.dli_fname);
	REQUIRE(libc_base != nullptr);
	REQUIRE(libc_base == info.dli_fbase);
	// For libc, file offset 0 maps to the module base, so the exported
	// function's runtime address sits above that base.
	REQUIRE((uintptr_t)m > (uintptr_t)libc_base);
}

extern "C" TRAP_TEST_TARGET uint64_t __trap_chain_target(uint64_t a)
{
	asm("");
	return a + 100;
}

static volatile sig_atomic_t host_handler_hits = 0;

static void host_sigtrap_handler(int, siginfo_t *, void *)
{
	host_handler_hits = host_handler_hits + 1;
}

// The host process may already own SIGTRAP. Traps that are not ours must be
// forwarded to it, and detaching must leave its handler in place.
TEST_CASE("Trap backend: chains to a pre-existing SIGTRAP handler")
{
	struct sigaction host {};
	host.sa_sigaction = host_sigtrap_handler;
	host.sa_flags = SA_SIGINFO;
	sigemptyset(&host.sa_mask);
	struct sigaction saved {};
	REQUIRE(sigaction(SIGTRAP, &host, &saved) == 0);

	host_handler_hits = 0;
	int probe_hits = 0;
	{
		trap_attach_impl man;
		REQUIRE(man.create_uprobe_at(
				(void *)&__trap_chain_target,
				[&](const pt_regs &) { ++probe_hits; }) >= 0);
		REQUIRE(__trap_chain_target(1) == 101);
		REQUIRE(probe_hits == 1);
		REQUIRE(host_handler_hits == 0);
		// A SIGTRAP that is not one of our breakpoints reaches the host.
		raise(SIGTRAP);
		REQUIRE(host_handler_hits == 1);
		REQUIRE(__trap_chain_target(2) == 102);
		REQUIRE(probe_hits == 2);
	}
	// After detaching, the function runs untouched and the host handler
	// still receives its signals.
	REQUIRE(__trap_chain_target(3) == 103);
	REQUIRE(probe_hits == 2);
	raise(SIGTRAP);
	REQUIRE(host_handler_hits == 2);
	REQUIRE(sigaction(SIGTRAP, &saved, nullptr) == 0);
}

__attribute__((noinline)) static int self_teardown_target(int value)
{
	asm volatile("" : "+r"(value));
	return value + 1;
}

TEST_CASE("trap callback can destroy its own attachment")
{
	using bpftime::attach::trap::trap_attach_impl;
	std::optional<trap_attach_impl> owner(std::in_place);
	int hits = 0;
	int observed = 0;
	auto values = std::make_shared<std::vector<int>>(64, 42);
	std::weak_ptr<std::vector<int>> lifetime = values;
	auto target = &self_teardown_target;
	REQUIRE(owner->create_uprobe_at(
			(void *)target,
			[&, values = std::move(values)](const auto &) {
				++hits;
				owner.reset();
				if (!lifetime.expired())
					observed = values->front();
			}) >= 0);
	REQUIRE(target(41) == 42);
	REQUIRE_FALSE(owner.has_value());
	REQUIRE(observed == 42);
	REQUIRE(lifetime.expired());
	REQUIRE(target(42) == 43);
	REQUIRE(hits == 1);
}
