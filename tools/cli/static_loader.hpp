#pragma once

#include <atomic>
#include <optional>
#include <string>
#include <vector>

// nullopt leaves executable selection and the preload path to run_command().
std::optional<int> run_static_loader(
	const std::string &path, const std::vector<std::string> &arguments,
	const std::string &server, const std::vector<std::string> &environment,
	std::atomic<int> &child_pid);
