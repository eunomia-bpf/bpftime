#include "catch2/catch_message.hpp"
#include "frida_attach_utils.hpp"
#include <catch2/catch_test_macros.hpp>
#if defined(__APPLE__)
#include <frida_uprobe_attach_impl.hpp>
#endif
#include <cstdlib>
#include <cstring>
#if defined(__linux__)
#include <cstdio>
#include <sys/mman.h>
#include <unistd.h>
#include <dlfcn.h>
#endif
using namespace bpftime::attach;

extern "C" int __func_reolve_test(int a, int b)
{
	return a + b;
}
#if defined(__linux__)
// Owns a mkstemp file of two pages; closes and unlinks on destruction.
struct temp_mapping_file {
	char path[64];
	int fd = -1;
	explicit temp_mapping_file(const char *templ)
	{
		std::strcpy(path, templ);
		fd = mkstemp(path);
		REQUIRE(fd >= 0);
		const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
		REQUIRE(ftruncate(fd, static_cast<off_t>(page_size * 2)) == 0);
	}
	~temp_mapping_file()
	{
		if (fd >= 0) {
			close(fd);
			unlink(path);
		}
	}
};
#endif

TEST_CASE("Test internal function resolve")
{
#if defined(__APPLE__)
	frida_attach_impl man;
#endif
	void *addr = bpftime_attach_rs_find_function_addr_by_name("__func_reolve_test");
	REQUIRE(addr == (void *)&__func_reolve_test);
}

TEST_CASE("Test external function resolve")
{
#if defined(__APPLE__)
	frida_attach_impl man;
#endif
	void *addr = bpftime_attach_rs_find_function_addr_by_name("malloc");
	REQUIRE(addr == (void *)&malloc);
}

TEST_CASE("Module offset resolution enforces module and extent boundaries")
{
#if defined(__APPLE__)
	frida_attach_impl man;
#endif
	void *base = bpftime_attach_rs_get_module_base_addr("");
	REQUIRE(base != nullptr);
	const auto valid = (uintptr_t)&__func_reolve_test - (uintptr_t)base;
	const auto extent = bpftime_attach_rs_module_mapped_extent(reinterpret_cast<const uint8_t *>(std::string_view("").data()), std::string_view("").size());
	REQUIRE(extent > 0);
	REQUIRE(valid < extent);
	REQUIRE(bpftime_attach_rs_resolve_function_addr_by_module_offset(reinterpret_cast<const uint8_t *>(std::string_view("").data()), std::string_view("").size(), valid) ==
		(void *)&__func_reolve_test);
	REQUIRE(bpftime_attach_rs_resolve_function_addr_by_module_offset(reinterpret_cast<const uint8_t *>(std::string_view("/bpftime-nonexistent-module-for-resolution-test.so").data()), std::string_view("/bpftime-nonexistent-module-for-resolution-test.so").size(), 0) ==
		nullptr);
#if defined(__linux__)
	// Both main-executable spellings enumerate the same mappings.
	REQUIRE(bpftime_attach_rs_resolve_function_addr_by_module_offset(reinterpret_cast<const uint8_t *>(std::string_view("/proc/self/exe").data()), std::string_view("/proc/self/exe").size(), valid) ==
		(void *)&__func_reolve_test);
	char exe_path[4096];
	const ssize_t len =
		readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
	REQUIRE(len > 0);
	exe_path[len] = '\0';
	REQUIRE(bpftime_attach_rs_get_module_base_addr(exe_path) != nullptr);
	REQUIRE(bpftime_attach_rs_resolve_function_addr_by_module_offset(reinterpret_cast<const uint8_t *>(std::string_view(exe_path).data()), std::string_view(exe_path).size(), valid) ==
		(void *)&__func_reolve_test);
	REQUIRE(bpftime_attach_rs_resolve_function_addr_by_module_offset(reinterpret_cast<const uint8_t *>(std::string_view(exe_path).data()), std::string_view(exe_path).size(), UINTPTR_MAX) ==
		nullptr);
#endif
	// Unchecked wrapped offsets used to land anywhere in the address space.
	REQUIRE(bpftime_attach_rs_resolve_function_addr_by_module_offset(reinterpret_cast<const uint8_t *>(std::string_view("").data()), std::string_view("").size(), UINTPTR_MAX) ==
		nullptr);
	REQUIRE(bpftime_attach_rs_resolve_function_addr_by_module_offset(reinterpret_cast<const uint8_t *>(std::string_view("").data()), std::string_view("").size(), extent) == nullptr);
	REQUIRE(bpftime_attach_rs_resolve_function_addr_by_module_offset(reinterpret_cast<const uint8_t *>(std::string_view("").data()), std::string_view("").size(), extent - 1) !=
		nullptr);
}

#if defined(__linux__)
TEST_CASE("Mapped module paths survive VMA splitting")
{
	temp_mapping_file file("/tmp/bpftime-map \xff-XXXXXX");
	const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
	void *mapping = mmap(nullptr, page_size * 2, PROT_READ, MAP_PRIVATE,
			     file.fd, 0);
	REQUIRE(mapping != MAP_FAILED);
	// Split the file mapping into two VMAs; callers may still carry a
	// map_files range describing the pre-split mapping.
	REQUIRE(mprotect(static_cast<char *>(mapping) + page_size, page_size,
			 PROT_NONE) == 0);
	char module_name[128];
	snprintf(module_name, sizeof(module_name),
		 "/proc/%d/map_files/%lx-%lx", getpid(),
		 reinterpret_cast<uintptr_t>(mapping),
		 reinterpret_cast<uintptr_t>(mapping) + page_size * 2);
	char resolved[4096];
	const int len = bpftime_attach_rs_resolve_mapped_module_path(reinterpret_cast<const uint8_t *>(module_name), strlen(module_name), resolved, sizeof(resolved));
	REQUIRE(munmap(mapping, page_size * 2) == 0);
	REQUIRE(len >= 0);
	REQUIRE(std::string(resolved) == file.path);
}

// An address past the module's own mappings must not count as mapped, even
// though it lies inside the outer [base, base+extent) span a bounds-only check
// would accept.
TEST_CASE("Module membership rejects an address in a VMA gap")
{
#if defined(__APPLE__)
	frida_attach_impl man;
#endif
	// Keep the protected page inside this module's own file-backed data,
	// with readable pages on each side (including 64K pages).
	alignas(65536) static const unsigned char pages[3 * 65536] = { 1 };
	const auto page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
	REQUIRE(page_size <= 65536);
	void *gap = const_cast<unsigned char *>(pages + 65536);
	const auto address = reinterpret_cast<uintptr_t>(gap);
	REQUIRE(bpftime_attach_rs_module_contains_address(reinterpret_cast<const uint8_t *>(std::string_view("").data()), std::string_view("").size(), address));
	REQUIRE(mprotect(gap, page_size, PROT_NONE) == 0);
	const bool accepted_gap = bpftime_attach_rs_module_contains_address(reinterpret_cast<const uint8_t *>(std::string_view("").data()), std::string_view("").size(), address);
	REQUIRE(mprotect(gap, page_size, PROT_READ) == 0);
	REQUIRE_FALSE(accepted_gap);
}

TEST_CASE("File offset resolves through executable VMA when p_vaddr != p_offset")
{
#if defined(__APPLE__)
	frida_attach_impl man;
#endif
	temp_mapping_file file("/tmp/bpftime-separate-code-XXXXXX");
	const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
	// Mirror an ELF linked with -z separate-code: an r--p mapping covers
	// file [0, 2*page_size) while the r-xp segment starts at file offset
	// page_size in a separate VMA.
	void *ro_map = mmap(nullptr, page_size * 2, PROT_READ, MAP_PRIVATE,
			    file.fd, 0);
	REQUIRE(ro_map != MAP_FAILED);
	void *exec_map = mmap(nullptr, page_size, PROT_READ | PROT_EXEC,
			      MAP_PRIVATE, file.fd,
			      static_cast<off_t>(page_size));
	REQUIRE(exec_map != MAP_FAILED);
	void *resolved = bpftime_attach_rs_resolve_function_addr_by_module_offset(reinterpret_cast<const uint8_t *>(std::string_view(file.path).data()), std::string_view(file.path).size(), page_size + 0x123);
	REQUIRE(munmap(exec_map, page_size) == 0);
	REQUIRE(munmap(ro_map, page_size * 2) == 0);
	REQUIRE(resolved ==
		reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(exec_map) +
					 0x123));
}
#endif
