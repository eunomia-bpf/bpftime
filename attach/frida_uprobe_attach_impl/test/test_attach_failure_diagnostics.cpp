#include <frida_uprobe_attach_impl.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cerrno>

using namespace bpftime;
using namespace bpftime::attach;

#if defined(__x86_64__)
extern "C" __attribute__((naked, noinline)) uint64_t
__bpftime_test_tiny_attach_target(uint64_t a)
{
	asm volatile("lea 1(%rdi), %rax\n\t"
		     "ret\n\t");
}
#elif defined(__aarch64__)
extern "C" __attribute__((naked, noinline)) uint64_t
__bpftime_test_tiny_attach_target(uint64_t a)
{
	asm volatile("add x0, x0, #1\n\t"
		     "ret\n\t");
}
#endif

#if defined(__x86_64__) || defined(__aarch64__)
TEST_CASE("Test attach failure diagnostics for tiny function")
{
	frida_attach_impl man;

	auto noop = [](const pt_regs &) {};
	int id = man.create_uprobe_at((void *)__bpftime_test_tiny_attach_target,
				      frida_callback(noop));
	if (id >= 0) {
		REQUIRE(man.detach_by_id(id) == 0);
	} else {
		REQUIRE(id == -EINVAL);
	}
}
#endif
