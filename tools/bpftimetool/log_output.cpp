// SPDX-License-Identifier: MIT
#include "log_output.hpp"

extern "C" int bpftime_setup_cli_logging() noexcept
{
	bpftime::log_output::setup_cli();
	return bpftime::log_output::bpftime_log_enabled.load() ?
		       spdlog::get_level() :
		       spdlog::level::off;
}
