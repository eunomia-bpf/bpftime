#include <bpftime_prog.hpp>
#include <bpftime_object.h>
#include <memory>
#include <catch2/catch_test_macros.hpp>
#include <bpftime_helper_group.hpp>
static inline std::shared_ptr<bpftime::bpftime_prog>
object_program(bpftime::bpftime_object *obj, const char *name = nullptr)
{
	auto view = bpftime_object_program(obj, name);
	REQUIRE(view.insns != nullptr);
	return std::make_shared<bpftime::bpftime_prog>(view.insns, view.count, view.name);
}

static inline auto first_program(const char *path, bpftime::runtime_config config)
{
	using namespace bpftime;
	bpftime_set_runtime_config(std::move(config));
	std::unique_ptr<bpftime_object, decltype(&bpftime_object_close)> obj(
		bpftime_object_open(path), bpftime_object_close);
	return object_program(obj.get());
}

static inline auto create_bpftime_prog(const char *name, bpftime::bpftime_object *obj)
{
	using namespace bpftime;
	auto prog = object_program(obj, name);
	REQUIRE(bpftime_helper_group::get_kernel_utils_helper_group()
			.add_helper_group_to_prog(prog.get()) == 0);
	REQUIRE(prog->bpftime_prog_load(false) == 0);
	return prog;
}
