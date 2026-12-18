#ifndef _NV_ATTACH_UTILS_HPP
#define _NV_ATTACH_UTILS_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cxxabi.h>
#include <dlfcn.h>
#include <string>
#include <thread>
#include <vector>
namespace bpftime
{
namespace attach
{
inline std::string demangle_symbol(const char *name)
{
	if (name == nullptr)
		return {};
	int status = 0;
	char *demangled = abi::__cxa_demangle(name, nullptr, nullptr, &status);
	if (status == 0 && demangled != nullptr) {
		std::string out(demangled);
		std::free(demangled);
		return out;
	}
	std::free(demangled);
	return std::string(name);
}

template <class Fn>
inline void run_parallel_indexed(size_t count, Fn &&fn)
{
	if (count == 0)
		return;
	const size_t workers = std::min<size_t>(
		count, std::max<size_t>(1, std::thread::hardware_concurrency()));
	if (workers <= 1) {
		for (size_t i = 0; i < count; ++i)
			fn(i);
		return;
	}
	std::atomic<size_t> next{ 0 };
	std::vector<std::thread> threads;
	threads.reserve(workers);
	for (size_t w = 0; w < workers; ++w) {
		threads.emplace_back([&]() {
			for (;;) {
				const size_t idx =
					next.fetch_add(1, std::memory_order_relaxed);
				if (idx >= count)
					break;
				fn(idx);
			}
		});
	}
	for (auto &t : threads)
		t.join();
}
extern "C" {
typedef struct {
	int magic;
	int version;
	const unsigned long long *data;
	void *filename_or_fatbins;

} __fatBinC_Wrapper_t;
}
template <class T>
static inline T try_get_original_func(const char *name, T &store)
{
	if (store == nullptr) {
		store = (T)dlsym(RTLD_NEXT, name);
	}
	return store;
}

/**
 * @brief Get the default trampoline ptx object, used for helper operations,
 * which is generated from `test.cu`
 *
 * @return std::string
 */
std::string get_default_trampoline_ptx();
std::string wrap_ptx_with_trampoline(std::string input);
std::string wrap_ptx_with_trampoline_for_sm(std::string input,
					    const std::string &sm_arch);
std::string sha256(const void *data, size_t length);

/**
 * @brief Rewrite PTX target and version for the given SM architecture.
 * Automatically upgrades PTX version for newer architectures (sm_100+, sm_120+).
 */
std::string rewrite_ptx_target(std::string ptx, const std::string &sm_arch);

/**
 * @brief Get the SM architecture string for the current GPU.
 * First checks BPFTIME_SM_ARCH environment variable, then auto-detects
 * from the current CUDA device if not set.
 *
 * @return std::string SM architecture string (e.g., "sm_86", "sm_120")
 */
std::string get_gpu_sm_arch();

} // namespace attach
} // namespace bpftime

#endif
