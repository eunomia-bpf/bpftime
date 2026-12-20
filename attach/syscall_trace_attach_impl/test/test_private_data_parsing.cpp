#include "syscall_table.hpp"
#include "syscall_trace_attach_private_data.hpp"
#include <cerrno>
#include <catch2/catch_test_macros.hpp>
#include <syscall_trace_attach_impl.hpp>
#include <string>
using namespace bpftime::attach;

TEST_CASE("Test resolving private data")
{
	auto &tp_table = get_global_syscall_tracepoint_name_table();

	syscall_trace_attach_private_data data;
	bool set = false;
	SECTION("global enter")
	{
		for (auto &[k, v] : tp_table) {
			if (v == GLOBAL_SYS_ENTER_NAME) {
				REQUIRE(bpftime_attach_rs_parse_syscall(reinterpret_cast<const uint8_t *>(std::string_view(
						std::to_string(k)).data()), std::string_view(
						std::to_string(k)).size(), bpftime_attach_lookup_syscall, &data) == 0);
				set = true;
				break;
			}
		}
		REQUIRE(set);
		REQUIRE(data.is_enter == true);
		REQUIRE(data.sys_nr == -1);
	}
	SECTION("global exit")
	{
		for (auto &[k, v] : tp_table) {
			if (v == GLOBAL_SYS_EXIT_NAME) {
				REQUIRE(bpftime_attach_rs_parse_syscall(reinterpret_cast<const uint8_t *>(std::string_view(
						std::to_string(k)).data()), std::string_view(
						std::to_string(k)).size(), bpftime_attach_lookup_syscall, &data) == 0);
				set = true;
				break;
			}
		}
		REQUIRE(set);
		REQUIRE(data.is_enter == false);
		REQUIRE(data.sys_nr == -1);
	}
	SECTION("fork enter")
	{
		auto &sys_name_to_nr =
			std::get<0>(get_global_syscall_id_table());
		REQUIRE(sys_name_to_nr.contains("fork"));

		for (auto &[k, v] : tp_table) {
			if (v == "sys_enter_fork") {
				REQUIRE(bpftime_attach_rs_parse_syscall(reinterpret_cast<const uint8_t *>(std::string_view(
						std::to_string(k)).data()), std::string_view(
						std::to_string(k)).size(), bpftime_attach_lookup_syscall, &data) == 0);
				set = true;
				break;
			}
		}
		REQUIRE(set);
		REQUIRE(data.is_enter == true);
		REQUIRE(data.sys_nr == sys_name_to_nr.at("fork"));
	}
	SECTION("scheduler lifecycle events")
	{
		const std::pair<const char *, syscall_trace_event> cases[] = {
			{ SCHED_PROCESS_FORK_NAME,
			  syscall_trace_event::sched_process_fork },
			{ SCHED_PROCESS_EXEC_NAME,
			  syscall_trace_event::sched_process_exec },
			{ SCHED_PROCESS_EXIT_NAME,
			  syscall_trace_event::sched_process_exit },
		};
		for (const auto &[name, event] : cases) {
			set = false;
			for (const auto &[id, mapped_name] : tp_table) {
				if (mapped_name != name)
					continue;
				REQUIRE(bpftime_attach_rs_parse_syscall(reinterpret_cast<const uint8_t *>(std::string_view(
						std::to_string(id)).data()), std::string_view(
						std::to_string(id)).size(), bpftime_attach_lookup_syscall, &data) == 0);
				set = true;
				break;
			}
			REQUIRE(set);
			REQUIRE(data.event == event);
			REQUIRE(data.sys_nr == -1);
		}
	}
	SECTION("kernel do_mmap name")
	{
		auto &sys_name_to_nr =
			std::get<0>(get_global_syscall_id_table());
		REQUIRE(sys_name_to_nr.contains("mmap"));
		REQUIRE(bpftime_attach_rs_parse_syscall(reinterpret_cast<const uint8_t *>(std::string_view("do_mmap").data()), std::string_view("do_mmap").size(), bpftime_attach_lookup_syscall, &data) == 0);
		REQUIRE(data.sys_nr == sys_name_to_nr.at("mmap"));
		REQUIRE(data.kprobe_abi == syscall_kprobe_abi::do_mmap);
	}
	SECTION("kernel do_munmap name")
	{
		auto &sys_name_to_nr =
			std::get<0>(get_global_syscall_id_table());
		REQUIRE(sys_name_to_nr.contains("munmap"));
		REQUIRE(bpftime_attach_rs_parse_syscall(reinterpret_cast<const uint8_t *>(std::string_view("do_munmap").data()), std::string_view("do_munmap").size(), bpftime_attach_lookup_syscall, &data) == 0);
		REQUIRE(data.sys_nr == sys_name_to_nr.at("munmap"));
		REQUIRE(data.kprobe_abi == syscall_kprobe_abi::do_munmap);
	}
}

TEST_CASE("Invalid syscall trace private data returns an error")
{
	syscall_trace_attach_private_data data;
	REQUIRE(bpftime_attach_rs_parse_syscall(reinterpret_cast<const uint8_t *>(std::string_view("").data()), std::string_view("").size(), bpftime_attach_lookup_syscall, &data) == -EINVAL);
	REQUIRE(bpftime_attach_rs_parse_syscall(reinterpret_cast<const uint8_t *>(std::string_view("not-a-tracepoint").data()), std::string_view("not-a-tracepoint").size(), bpftime_attach_lookup_syscall, &data) == -EINVAL);
	REQUIRE(bpftime_attach_rs_parse_syscall(reinterpret_cast<const uint8_t *>(std::string_view("123suffix").data()), std::string_view("123suffix").size(), bpftime_attach_lookup_syscall, &data) == -EINVAL);
}
