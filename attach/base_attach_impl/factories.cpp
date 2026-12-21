// SPDX-License-Identifier: MIT
// Adapt the header-only C++ backends to the preload session's factory ABI.
#include <base_attach_impl.hpp>
#include "bpftime_config.hpp"
#include "ring_logger.hpp"
#include <spdlog/sinks/callback_sink.h>
#ifdef __linux__
#include <syscall_trace_attach_impl.hpp>
#endif
#ifdef BPFTIME_HAVE_FRIDA_ATTACH
#include <frida_uprobe_attach_impl.hpp>
#elif defined(BPFTIME_HAVE_TRAP_ATTACH)
#include "../trap_uprobe_attach_impl/include/trap_uprobe_attach_impl.hpp"
#endif

using namespace bpftime;
using namespace bpftime::attach;

#ifdef BPFTIME_HAVE_FRIDA_ATTACH
extern "C" const auto bpftime_uprobe_factory =
	backend<frida_attach_impl, uprobe_attach_private_data, ATTACH_UPROBE,
		ATTACH_URETPROBE, ATTACH_UPROBE_OVERRIDE, ATTACH_UREPLACE>;
#elif defined(BPFTIME_HAVE_TRAP_ATTACH)
extern "C" const auto bpftime_uprobe_factory =
	backend<trap::trap_attach_impl, uprobe_attach_private_data, ATTACH_UPROBE,
		ATTACH_URETPROBE, ATTACH_UPROBE_OVERRIDE, ATTACH_UREPLACE>;
#endif

#ifdef __linux__
extern "C" const auto bpftime_trace_factory =
	backend<syscall_trace_attach_impl, syscall_trace_attach_private_data,
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
		// The device backend owns kprobe and kretprobe (8 and 9).
		// Publishing either twice rejects the entire second factory.
		ATTACH_SYSCALL_TRACE>;
#else
		ATTACH_SYSCALL_TRACE, ATTACH_SYSCALL_KPROBE,
		ATTACH_SYSCALL_KRETPROBE>;
#endif

extern "C" void bpftime_trace_publish(base_attach_impl *impl)
{
	auto *trace = static_cast<syscall_trace_attach_impl *>(impl);
	trace->set_original_syscall_function(global_orig_syscall.load());
	trace->set_to_global();
	trace->dispatch_process_exec();
}
#endif

extern "C" {
void set_agent_logger(const char *sink)
{
	bpftime_set_logger(sink ? sink : DEFAULT_LOGGER_OUTPUT_PATH, [] {
		return std::make_shared<spdlog::sinks::callback_sink_st>(
			log_to_ring);
	});
}
}
