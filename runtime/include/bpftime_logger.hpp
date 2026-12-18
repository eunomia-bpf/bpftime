#include <string>
#include "spdlog/spdlog.h"
#include "spdlog/cfg/env.h"
#include "spdlog/sinks/base_sink.h"
#include "spdlog/sinks/null_sink.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>

namespace bpftime
{

inline std::string expand_user_path(const std::string &input_path)
{
	if (input_path.empty()) {
		return {};
	}

	if (input_path[0] == '~') {
		const char *homeDir = getenv("HOME");
		if (!homeDir) {
			return {};
		}

		if (input_path.size() == 1 || input_path[1] == '/') {
			return std::string(homeDir) + input_path.substr(1);
		}
		return {};
	}

	return input_path;
}

// Non-throwing, O_CLOEXEC rotating file sink that disables itself silently on
// open/write errors (e.g. unwritable HOME or /dev/full) instead of calling
// SPDLOG_THROW / abort() under SPDLOG_NO_EXCEPTIONS.
class bpftime_safe_file_sink final : public spdlog::sinks::base_sink<std::mutex> {
	std::string base_path_;
	size_t max_size_;
	size_t max_files_;
	size_t cur_size_ = 0;
	bool is_regular_ = false;
	int fd_ = -1;

	void close_fd() noexcept
	{
		if (fd_ >= 0) {
			::close(fd_);
			fd_ = -1;
		}
	}

	bool open_file(bool truncate) noexcept
	{
		close_fd();
		const int saved = errno;
		int flags = O_WRONLY | O_CREAT | O_CLOEXEC |
			    (truncate ? O_TRUNC : O_APPEND);
		int fd = ::open(base_path_.c_str(), flags, 0666);
		if (fd < 0) {
			errno = saved;
			return false;
		}
		struct stat st {};
		if (::fstat(fd, &st) != 0) {
			::close(fd);
			errno = saved;
			return false;
		}
		fd_ = fd;
		is_regular_ = S_ISREG(st.st_mode);
		cur_size_ = (is_regular_ && st.st_size > 0) ?
				    static_cast<size_t>(st.st_size) :
				    0;
		errno = saved;
		return true;
	}

	void rotate_files() noexcept
	{
		if (!is_regular_)
			return;
		const int saved = errno;
		close_fd();
		for (size_t i = max_files_; i > 0; --i) {
			std::string src = (i == 1) ? base_path_ :
						     base_path_ + "." +
							     std::to_string(i - 1);
			std::string dst = base_path_ + "." + std::to_string(i);
			(void)::rename(src.c_str(), dst.c_str());
		}
		(void)open_file(true);
		errno = saved;
	}

    protected:
	void sink_it_(const spdlog::details::log_msg &msg) override
	{
		if (fd_ < 0)
			return;
		spdlog::memory_buf_t formatted;
		base_sink<std::mutex>::formatter_->format(msg, formatted);
		if (is_regular_ && max_size_ > 0 &&
		    cur_size_ + formatted.size() > max_size_) {
			rotate_files();
			if (fd_ < 0)
				return;
		}
		const char *p = formatted.data();
		size_t left = formatted.size();
		const int saved = errno;
		while (left > 0) {
			ssize_t n = ::write(fd_, p, left);
			if (n > 0) {
				p += n;
				left -= static_cast<size_t>(n);
				cur_size_ += static_cast<size_t>(n);
			} else if (n < 0 && errno == EINTR) {
				continue;
			} else {
				close_fd();
				break;
			}
		}
		errno = saved;
	}

	void flush_() override {}

    public:
	bpftime_safe_file_sink(std::string path, size_t max_size,
			       size_t max_files)
		: base_path_(std::move(path)), max_size_(max_size),
		  max_files_(max_files)
	{
		(void)open_file(false);
	}
	~bpftime_safe_file_sink() override { close_fd(); }

	bool is_open() const noexcept { return fd_ >= 0; }
};

inline void bpftime_set_logger(const std::string &target) noexcept
{
	auto silence_logger = []() noexcept {
		auto sink = std::make_shared<spdlog::sinks::null_sink_mt>();
		auto logger = std::make_shared<spdlog::logger>(
			"bpftime_quiet", std::move(sink));
		logger->set_level(spdlog::level::off);
		spdlog::set_default_logger(std::move(logger));
	};
	std::string logger_target = expand_user_path(target);
	if (logger_target.empty())
		return silence_logger();

	std::shared_ptr<spdlog::sinks::sink> sink;
	if (logger_target == "console") {
		// Console logging is explicitly opt-in and writes to stderr.
		sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
	} else {
		constexpr size_t max_size = 1048576 * 5;
		constexpr size_t max_files = 3;
		auto file_sink = std::make_shared<bpftime_safe_file_sink>(
			logger_target, max_size, max_files);
		if (!file_sink->is_open())
			return silence_logger();
		sink = std::move(file_sink);
	}
	auto logger = std::make_shared<spdlog::logger>(
		logger_target == "console" ? "stderr" : "bpftime_logger",
		std::move(sink));
	// Inert while spdlog is built with SPDLOG_NO_EXCEPTIONS: spdlog then
	// never calls the error handler. Kept for builds with exceptions on.
	std::weak_ptr<spdlog::logger> weak_logger = logger;
	logger->set_error_handler([weak_logger](const std::string &) {
		if (auto failed_logger = weak_logger.lock())
			failed_logger->set_level(spdlog::level::off);
	});
	logger->set_pattern("[%Y-%m-%d %H:%M:%S][%^%l%$][%t] %v");
	logger->flush_on(spdlog::level::info);
	spdlog::set_default_logger(std::move(logger));

	spdlog::cfg::load_env_levels();
}

/*
    Flush the logger.
*/
inline void bpftime_logger_flush() noexcept
{
	if (auto logger = spdlog::default_logger();
	    logger != nullptr && logger->level() != spdlog::level::off)
		logger->flush();
}

} // namespace bpftime
