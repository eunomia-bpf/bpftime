#pragma once

#include <argparse/argparse.hpp>
#include <cctype>
#include <charconv>
#include <climits>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

// Own subparsers for as long as the root parser references them. Keeping the
// command schema independent of the runtime also permits CUDA argument tests
// on machines without CUDA.
struct tool_arguments {
	argparse::ArgumentParser program;
	argparse::ArgumentParser load{"load", "", argparse::default_arguments::help};
	argparse::ArgumentParser export_cmd{"export", "", argparse::default_arguments::help};
	argparse::ArgumentParser import_cmd{"import", "", argparse::default_arguments::help};
	argparse::ArgumentParser remove{"remove", "", argparse::default_arguments::help};
	argparse::ArgumentParser run{"run", "", argparse::default_arguments::help};
	argparse::ArgumentParser cuda{"run-on-cuda", "", argparse::default_arguments::help};
	std::string error;

	tool_arguments(const tool_arguments &) = delete;
	tool_arguments &operator=(const tool_arguments &) = delete;

	static bool parse_nonneg_int(std::string_view value, int minimum, int &out)
	{
		// Retain decimal +N/leading whitespace compatibility with strtol.
		const char *p = value.data();
		const char *end = p + value.size();
		while (p < end && std::isspace(static_cast<unsigned char>(*p)))
			++p;
		if (p < end && *p == '+')
			++p;
		if (p >= end || *p < '0' || *p > '9')
			return false;
		int number = 0;
		auto res = std::from_chars(p, end, number, 10);
		if (res.ec != std::errc{} || res.ptr != end || number < minimum)
			return false;
		out = number;
		return true;
	}

	auto integer(const std::string &name, int minimum)
	{
		return [this, name, minimum](const std::string &value) -> int {
			int number = 0;
			if (!parse_nonneg_int(value, minimum, number)) {
				if (error.empty()) {
					error = "invalid " + name + " '" + value +
						"'; expected an integer from " +
						std::to_string(minimum) + " to " +
						std::to_string(INT_MAX);
				}
				return 0;
			}
			return number;
		};
	}

	explicit tool_arguments(const char *name, bool enable_cuda = false)
		: program(name, "", argparse::default_arguments::help)
	{
		program.add_description("Inspect and manage userspace eBPF objects");
		load.add_argument("fd").action(integer("fd", 0));
		load.add_argument("JSON");
		export_cmd.add_argument("filename");
		import_cmd.add_argument("filename");
		remove.add_argument("--prog")
			.action(integer("prog", 0))
			.help("remove only this program and its links");
		run.add_argument("id").action(integer("id", 0));
		run.add_argument("data_file");
		// This argparse version accepts a missing option value if it has
		// default_value(). Apply defaults only after successful parsing.
		run.add_argument("--repeat").action(integer("repeat", 1));
		run.add_argument("--type").choices("JIT", "AOT", "INTERPRET");
		run.add_epilog("Legacy syntax: run <id> <data_file> [repeat N] [type RUN_TYPE]");
		program.add_subparser(load);
		program.add_subparser(export_cmd);
		program.add_subparser(import_cmd);
		program.add_subparser(remove);
		program.add_subparser(run);
		if (enable_cuda) {
			cuda.add_argument("program");
			cuda.add_argument("count").nargs(0, 1).action(integer("count", 1));
			cuda.add_argument("dimensions").nargs(0, 6)
				.action(integer("dimension", 1))
				.help("gridX gridY gridZ blockX blockY blockZ (all six required)");
			program.add_subparser(cuda);
		}
	}

	bool parse(int argc, char **argv, std::string &err_out)
	{
		error.clear();
		err_out.clear();
		std::vector<std::string> args(argv, argv + argc);
		if (argc > 1 && args[1] == "run") {
			size_t positionals = 0;
			for (size_t i = 2; i < args.size(); ++i) {
				auto &arg = args[i];
				// Canonical options may precede the positionals. Skip
				// their values so filenames "type"/"repeat" stay literal.
				if (positionals >= 2 && (arg == "repeat" || arg == "type"))
					arg = "--" + arg;
				if (arg == "--repeat" || arg == "--type") {
					++i;
				} else if (arg.rfind("--", 0) != 0) {
					++positionals;
				}
			}
		}
		try {
			program.parse_args(args);
		} catch (const std::exception &err) {
			err_out = err.what();
			return false;
		}
		if (!error.empty()) {
			err_out = error;
			return false;
		}
		if (argc == 1) {
			err_out = "a command is required";
			return false;
		}
		if (argc > 1 && args[1] == "run-on-cuda") {
			auto dims = cuda.get<std::vector<int>>("dimensions");
			if (!dims.empty() && dims.size() != 6) {
				err_out = "provide all six CUDA dimensions";
				return false;
			}
		}
		return true;
	}
};
