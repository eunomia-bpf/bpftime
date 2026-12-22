#ifndef _NV_ATTACH_UTILS_HPP
#define _NV_ATTACH_UTILS_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cxxabi.h>
#include <dlfcn.h>
#include <pthread.h>
#include <string>
#include <thread>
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
	std::atomic<size_t> next{ 0 };
	auto drain = [&]() {
		for (size_t i;
		     (i = next.fetch_add(1, std::memory_order_relaxed)) < count;)
			fn(i);
	};
	using drain_t = decltype(drain);
	constexpr size_t max_workers = 64;
	pthread_t tids[max_workers];
	const size_t want =
		std::min<size_t>(
			count,
			std::max<size_t>(1, std::thread::hardware_concurrency())) -
		1;
	size_t started = 0;
	for (; started < want && started < max_workers; ++started) {
		if (pthread_create(
			    &tids[started], nullptr,
			    [](void *p) -> void * {
				    (*static_cast<drain_t *>(p))();
				    return nullptr;
			    },
			    &drain) != 0) {
			break;
		}
	}
	drain();
	for (size_t i = 0; i < started; ++i)
		pthread_join(tids[i], nullptr);
}
extern "C" {
typedef struct {
	int magic;
	int version;
	const unsigned long long *data;
	void *filename_or_fatbins;

} __fatBinC_Wrapper_t;
}
std::string sha256(const void *data, size_t length);
std::string rewrite_ptx_target(const std::string &ptx, const std::string &sm);
std::string get_gpu_sm_arch();

} // namespace attach
} // namespace bpftime

#endif
