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
	static argparse::ArgumentParser make_parser(const char *name)
	{
		return argparse::ArgumentParser(
			name, "", argparse::default_arguments::help);
	}

	argparse::ArgumentParser program;
	argparse::ArgumentParser load = make_parser("load");
	argparse::ArgumentParser export_cmd = make_parser("export");
	argparse::ArgumentParser import_cmd = make_parser("import");
	argparse::ArgumentParser remove = make_parser("remove");
	argparse::ArgumentParser run = make_parser("run");
	argparse::ArgumentParser cuda = make_parser("run-on-cuda");
	std::string error;

	tool_arguments(const tool_arguments &) = delete;
	tool_arguments &operator=(const tool_arguments &) = delete;

	static bool parse_nonneg_int(std::string_view value, int minimum,
				     int &out)
	{
		const char *p = value.data(), *end = p + value.size();
		while (p < end && std::isspace(static_cast<unsigned char>(*p)))
			++p;
		if (p < end && *p == '+')
			++p;
		int n = 0;
		if (p >= end || *p < '0' || *p > '9')
			return false;
		auto [ptr, ec] = std::from_chars(p, end, n, 10);
		if (ec != std::errc{} || ptr != end || n < minimum)
			return false;
		out = n;
		return true;
	}

	auto integer(const std::string &name, int minimum)
	{
		return [this, name, minimum](const std::string &value) -> int {
			int n = 0;
			if (parse_nonneg_int(value, minimum, n))
				return n;
			if (error.empty())
				error = "invalid " + name + " '" + value +
					"'; expected an integer from " +
					std::to_string(minimum) + " to " +
					std::to_string(INT_MAX);
			return 0;
		};
	}

	explicit tool_arguments(const char *name, bool enable_cuda = false)
		: program(make_parser(name))
	{
		program.add_description(
			"Inspect and manage userspace eBPF objects");
		load.add_argument("fd").action(integer("fd", 0));
		load.add_argument("JSON");
		export_cmd.add_argument("filename");
		import_cmd.add_argument("filename");
		remove.add_argument("--prog")
			.action(integer("prog", 0))
			.help("remove only this program and its links");
		run.add_argument("id").action(integer("id", 0));
		run.add_argument("data_file");
		// Apply defaults only after parsing; this argparse accepts missing values when default_value() is set.
		run.add_argument("--repeat").action(integer("repeat", 1));
		run.add_argument("--type").choices("JIT", "AOT", "INTERPRET");
		run.add_epilog(
			"Legacy syntax: run <id> <data_file> [repeat N] [type RUN_TYPE]");
		for (auto *sub : { &load, &export_cmd, &import_cmd, &remove, &run })
			program.add_subparser(*sub);
		if (enable_cuda) {
			cuda.add_argument("program");
			cuda.add_argument("count").nargs(0, 1).action(
				integer("count", 1));
			cuda.add_argument("dimensions")
				.nargs(0, 6)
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
			for (size_t i = 2, pos = 0; i < args.size(); ++i) {
				auto &arg = args[i];
				if (pos >= 2 && (arg == "repeat" || arg == "type"))
					arg = "--" + arg;
				if (arg == "--repeat" || arg == "--type")
					++i;
				else if (arg.rfind("--", 0) != 0)
					++pos;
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
