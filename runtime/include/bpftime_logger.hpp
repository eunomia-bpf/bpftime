#include <string>
#include "spdlog/spdlog.h"
#include "spdlog/cfg/env.h"
#include "spdlog/details/os.h"
#include "spdlog/sinks/null_sink.h"
#include "spdlog/sinks/rotating_file_sink.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include <cstdlib>
#include <memory>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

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
			// Replace "~" with the home directory
			std::string expandedPath =
				homeDir + input_path.substr(1);
			return expandedPath;
		} else {
			return {}; // Unsupported path format
		}
	}

	// Return the original path if no tilde expansion is needed
	return input_path;
}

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
		spdlog::details::os::create_dir(
			spdlog::details::os::dir_name(logger_target));
#if defined(__unix__) || defined(__APPLE__)
		int probe_fd = ::open(logger_target.c_str(),
				      O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC,
				      0666);
		if (probe_fd < 0)
			return silence_logger();
		struct stat st {};
		const bool stat_ok = ::fstat(probe_fd, &st) == 0;
		::close(probe_fd);
		if (!stat_ok)
			return silence_logger();
#endif
		constexpr size_t max_size = 1048576 * 5;
		constexpr size_t max_files = 3;
		sink = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
			logger_target, max_size, max_files);
	}
	auto logger = std::make_shared<spdlog::logger>(
		logger_target == "console" ? "stderr" : "bpftime_logger",
		std::move(sink));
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
