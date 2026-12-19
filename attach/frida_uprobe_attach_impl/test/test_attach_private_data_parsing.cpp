#include <catch2/catch_test_macros.hpp>
#include <cerrno>
#include <uprobe_attach_private_data.hpp>
#if defined(__linux__)
#include <frida_uprobe_attach_impl.hpp>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#endif
using namespace bpftime;
using namespace bpftime::attach;

TEST_CASE("Test illegal parsing")
{
	uprobe_attach_private_data priv;
	SECTION("Test bad strings")
	{
		REQUIRE(priv.initialize_from_string("aaa:") == -EINVAL);
	}
	SECTION("Malformed numeric strings return -EINVAL without throwing")
	{
		REQUIRE(priv.initialize_from_string("not-a-number") == -EINVAL);
		REQUIRE(priv.initialize_from_string("12abc") == -EINVAL);
		REQUIRE(priv.initialize_from_string("") == -EINVAL);
		REQUIRE(priv.initialize_from_string(
				"99999999999999999999999999") == -EINVAL);
	}
	SECTION("Plain decimal addresses still resolve")
	{
		REQUIRE(priv.initialize_from_string("123456") == 0);
		REQUIRE(priv.addr == 123456);
	}
}

#if defined(__linux__)
static bool self_maps_contain(const char *needle)
{
	FILE *maps = std::fopen("/proc/self/maps", "re");
	REQUIRE(maps != nullptr);
	char line[4096];
	bool found = false;
	while (std::fgets(line, sizeof(line), maps) != nullptr) {
		if (std::strstr(line, needle) != nullptr) {
			found = true;
			break;
		}
	}
	std::fclose(maps);
	return found;
}

TEST_CASE(
	"Unmapped module resolution fails without force-loading the shared object")
{
	frida_attach_impl ctx;
	uprobe_attach_private_data priv;
	REQUIRE(priv.initialize_from_string(
			"/bpftime-nonexistent-unmapped-module.so:16") == -ENOENT);
	char candidate[PATH_MAX];
	REQUIRE(realpath(BPFTIME_FRIDA_UNMAPPED_DUMMY_PATH, candidate) !=
		nullptr);
	char spec[PATH_MAX + 16];
	std::snprintf(spec, sizeof(spec), "%s:16", candidate);
	REQUIRE_FALSE(self_maps_contain(candidate));
	REQUIRE(priv.initialize_from_string(spec) == -ENOENT);
	REQUIRE_FALSE(self_maps_contain(candidate));
	void *handle = dlopen(candidate, RTLD_NOW | RTLD_LOCAL);
	REQUIRE(handle != nullptr);
	REQUIRE(priv.initialize_from_string(spec) == 0);
	REQUIRE(dlclose(handle) == 0);
}
#endif
