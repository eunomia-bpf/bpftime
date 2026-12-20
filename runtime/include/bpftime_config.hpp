#ifndef _CONFIG_MANAGER_HPP
#define _CONFIG_MANAGER_HPP

#include <bpftime_runtime_rs.h>
#include <cstdlib>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <type_traits>

#ifndef DEFAULT_LOGGER_OUTPUT_PATH
#define DEFAULT_LOGGER_OUTPUT_PATH "~/.bpftime/runtime.log"
#endif

#ifndef DEFAULT_VM_NAME
#if defined(BPFTIME_LLVM_JIT)
#define DEFAULT_VM_NAME "llvm"
#elif defined(BPFTIME_UBPF_JIT)
#define DEFAULT_VM_NAME "ubpf"
#else
#define DEFAULT_VM_NAME ""
#endif
#endif
#define LOG_PATH_MAX_LEN 1024
#define VM_NAME_MAX_LEN 128

// Default and limits for file descriptor count
constexpr size_t DEFAULT_MAX_FD_COUNT = 1024 * 6;
constexpr size_t MIN_MAX_FD_COUNT = 128;
constexpr size_t MAX_MAX_FD_COUNT = 1024 * 1024; // 1M max
constexpr uint64_t DEFAULT_GPU_GDRCOPY_MAX_PER_KEY_BYTES = 4096;

namespace bpftime
{
// Verification mode for bpftime userspace verifier
// Controlled via BPFTIME_VERIFIER_LEVEL environment variable
enum bpftime_verifier_mode {
	// Userspace verifier failure is treated as a warning (default)
	// Program loading continues even if verification fails
	BPFTIME_VERIFIER_WARNING = 0,
	// Userspace verifier failure is treated as an error
	// Program loading is rejected if verification fails
	BPFTIME_VERIFIER_STRICT = 1,
	// No verification is performed
	BPFTIME_NO_VERIFY = 2,
};

// Process-local startup configuration captured once before SHM/logging.
using agent_bootstrap_config = BootstrapConfig;
static_assert(std::is_trivially_copyable_v<agent_bootstrap_config>);
inline agent_bootstrap_config bootstrap_config{};
inline bool bootstrap_initialized = false;

inline void reload_agent_bootstrap_config_from_env() noexcept
{
	bpftime_rs_bootstrap_config(&bootstrap_config);
	bootstrap_initialized = true;
}

inline const agent_bootstrap_config &get_agent_bootstrap_config() noexcept
{
	if (!bootstrap_initialized)
		reload_agent_bootstrap_config_from_env();
	return bootstrap_config;
}

struct runtime_config : RuntimeConfig {
	runtime_config() noexcept
		: RuntimeConfig(bpftime_rs_config_defaults(
			  DEFAULT_VM_NAME, DEFAULT_LOGGER_OUTPUT_PATH))
	{
	}

	const char *get_logger_output_path() const
	{
		return logger_output_path;
	}
	void set_logger_output_path(const char *path)
	{
		strcpy(logger_output_path, path);
	}
	void set_vm_name(const char *name)
	{
		strcpy(vm_name, name);
	}
	const char *get_vm_name() const
	{
		return vm_name;
	}
};

static_assert(std::is_trivially_copyable_v<runtime_config>);
static_assert(sizeof(runtime_config) == sizeof(RuntimeConfig));

inline runtime_config construct_runtime_config_from_env() noexcept
{
	runtime_config config;
	bpftime_rs_config_from_env(&config, []() noexcept {
		return get_agent_bootstrap_config().go_seccomp;
	});
	return config;
}

// Packed process-local POD: low 13 bits hold window size + 1; zero means defaults.
extern uint32_t probe_read_window_config_snapshot;
void bpftime_set_probe_read_window_config(const runtime_config &config) noexcept;
} // namespace bpftime

#endif
