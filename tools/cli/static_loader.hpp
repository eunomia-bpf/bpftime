#pragma once
#include <atomic>
#include <optional>
#include <string>
#include <vector>

std::optional<int> run_static_loader(const std::string &path,
	const std::vector<std::string> &arguments, const std::string &server,
	const std::vector<std::string> &environment, std::atomic<int> &child_pid);
