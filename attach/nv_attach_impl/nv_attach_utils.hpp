#ifndef _NV_ATTACH_UTILS_HPP
#define _NV_ATTACH_UTILS_HPP

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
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
// PTX plugins must run on one stable OS thread. Keep the single task slot
// occupied until its callback completes.
class ptx_worker_thread {
    public:
	void submit(std::function<void()> task)
	{
		std::unique_lock<std::mutex> lock(mutex_);
		cv_.wait(lock, [this] { return stopping_ || !task_; });
		if (stopping_)
			return;
		task_ = std::move(task);
		cv_.notify_all();
		cv_.wait(lock, [this] { return stopping_ || !task_; });
	}

	~ptx_worker_thread()
	{
		{
			std::lock_guard<std::mutex> lock(mutex_);
			stopping_ = true;
			cv_.notify_all();
		}
		worker_.join();
	}

    private:
	void run()
	{
		std::unique_lock<std::mutex> lock(mutex_);
		for (;;) {
			cv_.wait(lock, [this] { return stopping_ || task_; });
			if (stopping_)
				return;
			task_();
			task_ = nullptr;
			cv_.notify_all();
		}
	}

	std::mutex mutex_;
	std::condition_variable cv_;
	std::function<void()> task_;
	bool stopping_ = false;
	// Start only after every object accessed by run() is initialized.
	std::thread worker_{ [this] { run(); } };
};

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
