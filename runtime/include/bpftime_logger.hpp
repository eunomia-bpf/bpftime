#include <string>
#include "spdlog/spdlog.h"
#include <bpftime_runtime_rs.h>
#include "spdlog/cfg/env.h"
#include "spdlog/details/os.h"
#include "spdlog/sinks/base_sink.h"
#include "spdlog/sinks/null_sink.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bpftime
{

namespace detail
{
// Non-throwing POSIX rotating sink for SPDLOG_NO_EXCEPTIONS builds: silently
// closes on open/write/rotate errors (e.g. ENOSPC on /dev/full) instead of
// calling SPDLOG_THROW -> fprintf(stderr) + std::abort().
class safe_rotating_file_sink final
	: public spdlog::sinks::base_sink<std::mutex> {
	std::string path_;
	size_t max_size_, max_files_, cur_ = 0;
	int fd_ = -1;
	bool is_reg_ = false;
	void close_fd() noexcept { if (fd_ >= 0) { ::close(fd_); fd_ = -1; } }
	void open_fd(bool trunc) noexcept {
		fd_ = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | (trunc ? O_TRUNC : O_APPEND), 0666);
		struct stat st {};
		if (fd_ < 0 || ::fstat(fd_, &st) != 0) return close_fd();
		is_reg_ = S_ISREG(st.st_mode);
		cur_ = (is_reg_ && st.st_size > 0) ? static_cast<size_t>(st.st_size) : 0;
	}
    public:
	safe_rotating_file_sink(std::string p, size_t max_sz, size_t max_n) noexcept
		: path_(std::move(p)), max_size_(max_sz), max_files_(max_n) { open_fd(false); }
	~safe_rotating_file_sink() noexcept override { close_fd(); }
	bool is_open() const noexcept { return fd_ >= 0; }
    protected:
	void sink_it_(const spdlog::details::log_msg &msg) override {
		if (fd_ < 0) return;
		spdlog::memory_buf_t buf;
		this->formatter_->format(msg, buf);
		if (is_reg_ && max_size_ > 0 && cur_ + buf.size() > max_size_) {
			close_fd();
			for (size_t i = max_files_; i > 0; --i)
				(void)std::rename((i == 1 ? path_ : path_ + "." + std::to_string(i - 1)).c_str(),
						  (path_ + "." + std::to_string(i)).c_str());
			open_fd(true);
			if (fd_ < 0) return;
		}
		for (size_t off = 0; off < buf.size();) {
			ssize_t n = ::write(fd_, buf.data() + off, buf.size() - off);
			if (n > 0) { off += static_cast<size_t>(n); continue; }
			if (n < 0 && errno == EINTR) continue;
			return close_fd();
		}
		cur_ += buf.size();
	}
	void flush_() override {}
};
} // namespace detail

inline std::string expand_user_path(const std::string &input_path)
{
	if (input_path.empty()) return {};
	if (input_path[0] == '~') {
		const char *homeDir = getenv("HOME");
		if (!homeDir || (input_path.size() > 1 && input_path[1] != '/')) return {};
		return homeDir + input_path.substr(1);
	}
	return input_path;
}

inline void bpftime_set_logger(const std::string &target) noexcept
{
	bpftime_rs_set_trace_output(nullptr);
	auto silence_logger = []() noexcept {
		auto logger = std::make_shared<spdlog::logger>(
			"bpftime_quiet", std::make_shared<spdlog::sinks::null_sink_mt>());
		logger->set_level(spdlog::level::off);
		spdlog::set_default_logger(std::move(logger));
	};
	std::string logger_target = expand_user_path(target);
	if (logger_target.empty()) return silence_logger();

	std::shared_ptr<spdlog::sinks::sink> sink;
	if (logger_target == "console") {
		sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
	} else {
		spdlog::details::os::create_dir(spdlog::details::os::dir_name(logger_target));
		auto file_sink = std::make_shared<detail::safe_rotating_file_sink>(logger_target, 1048576 * 5, 3);
		if (!file_sink->is_open()) return silence_logger();
		sink = std::move(file_sink);
	}
	auto logger = std::make_shared<spdlog::logger>(
		logger_target == "console" ? "stderr" : "bpftime_logger", std::move(sink));
	std::weak_ptr<spdlog::logger> weak_logger = logger;
	logger->set_error_handler([weak_logger](const std::string &) {
		if (auto failed_logger = weak_logger.lock()) failed_logger->set_level(spdlog::level::off);
	});
	logger->set_pattern("[%Y-%m-%d %H:%M:%S][%^%l%$][%t] %v");
	logger->flush_on(spdlog::level::info);
	spdlog::set_default_logger(std::move(logger));
	spdlog::cfg::load_env_levels();
	bpftime_rs_set_trace_output(+[](const void *text, size_t len) {
		spdlog::info("{}", spdlog::string_view_t(static_cast<const char *>(text), len));
	});
}

inline void bpftime_logger_flush() noexcept
{
	if (auto logger = spdlog::default_logger();
	    logger != nullptr && logger->level() != spdlog::level::off)
		logger->flush();
}

} // namespace bpftime
