/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
// Frida-free symbol and module resolution shared by every userspace uprobe
// backend. On Linux the loaded object list comes from dl_iterate_phdr(), the
// ELF symbol tables are scanned directly and live mappings are read from
// /proc/self/maps, so the code never depends on frida-gum or a disassembler.
// Darwin has no /proc or ELF: the Frida backend supplies the functions marked
// below with its own gum-based definitions under the same signatures.
#ifndef _BPFTIME_UPROBE_ATTACH_UTILS_HPP
#define _BPFTIME_UPROBE_ATTACH_UTILS_HPP

#include "proc_maps_utils.hpp"
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace bpftime
{
namespace attach
{
// Resolve /proc/<pid>/map_files/<start>-<end> to the underlying mapped path.
// Other module names are returned unchanged.
inline std::optional<std::string>
resolve_mapped_module_path(std::string_view module_name)
{
	return proc_maps::resolve_mapped_module_path(module_name);
}

// Address at which file offset 0 of `module_name` is mapped. An empty name
// selects the main executable. Returns nullptr when the module is not loaded.
void *get_module_base_addr(const char *module_name);

// Translate a file offset inside a module into a runtime address.
void *resolve_function_addr_by_module_offset(std::string_view module_name,
					     uintptr_t func_offset);

// Look a function up by name across every loaded module. Both the dynamic
// and the regular symbol table are consulted, so non exported functions of
// unstripped binaries are found as well.
void *find_function_addr_by_name(const char *name);

// Size of the module's mapped extent, used to bound a spec-supplied offset.
// Returns 0 when the ranges cannot be determined.
uintptr_t module_mapped_extent(std::string_view module_name);

// Whether @address falls inside one of the module's readable mappings.
bool module_contains_address(std::string_view module_name, uintptr_t address);

// Whether the module is present in the current process's loaded objects.
bool is_module_mapped(const char *module_name);

#if __linux__
// Find an exported symbol of a specific module.
void *find_module_export_by_name(const char *module_name,
				 const char *symbol_name);
#endif

} // namespace attach
} // namespace bpftime

#if __linux__

#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <elf.h>
#include <filesystem>
#include <fcntl.h>
#include <link.h>
#include <spdlog/spdlog.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace bpftime
{
namespace attach
{
namespace detail
{
inline bool same_file(const std::string &a, const std::string &b)
{
	if (a == b)
		return true;
	std::error_code ec;
	bool eq = std::filesystem::equivalent(a, b, ec);
	return !ec && eq;
}

inline std::string basename_of(const std::string &path)
{
	auto pos = path.find_last_of('/');
	return pos == std::string::npos ? path : path.substr(pos + 1);
}

// Whether a mapped path is the wanted module or, when the spec gives a bare
// file name, the same base name (e.g. "libc.so.6").
inline bool module_path_matches(const std::string &mapped,
				const std::string &wanted)
{
	if (same_file(mapped, wanted))
		return true;
	return wanted.find('/') == std::string::npos &&
	       basename_of(mapped) == wanted;
}

struct loaded_module {
	std::string path;
	// Difference between link-time and runtime addresses
	uintptr_t load_bias;
	// Runtime address of file offset 0
	uintptr_t base;
};

// Walk every loaded ELF object. dlpi_addr is the load bias (link-time vaddr
// subtracted from the runtime address); base is the runtime address
// corresponding to file offset 0, derived from PT_LOAD headers.
inline std::vector<loaded_module> enumerate_modules()
{
	std::vector<loaded_module> result;
	dl_iterate_phdr(
		[](struct dl_phdr_info *info, size_t, void *data) -> int {
			auto &out = *(std::vector<loaded_module> *)data;
			loaded_module m;
			m.path = info->dlpi_name ? info->dlpi_name : "";
			m.load_bias = info->dlpi_addr;
			uintptr_t base = 0;
			bool found = false;
			for (int i = 0; i < info->dlpi_phnum; i++) {
				const auto &ph = info->dlpi_phdr[i];
				if (ph.p_type != PT_LOAD)
					continue;
				// bias + p_vaddr - p_offset = runtime addr of
				// file offset 0 for this segment.
				uintptr_t start = info->dlpi_addr + ph.p_vaddr -
						  ph.p_offset;
				if (!found || start < base) {
					base = start;
					found = true;
				}
			}
			m.base = found ? base : info->dlpi_addr;
			out.push_back(std::move(m));
			return 0;
		},
		&result);
	// The first entry is the main executable and has an empty name.
	if (!result.empty() && result[0].path.empty())
		result[0].path = proc_maps::get_executable_path();
	return result;
}

inline bool module_matches(const loaded_module &m, const std::string &wanted)
{
	if (wanted.empty())
		return false;
	return module_path_matches(m.path, wanted);
}

// Scan SHT_SYMTAB and SHT_DYNSYM of the ELF file backing `m` for a function
// symbol called `name`. Returns the runtime address (load_bias + st_value)
// or nullptr.
inline void *lookup_symbol_in_file(const loaded_module &m, const char *name)
{
	int fd = open(m.path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return nullptr;
	struct stat st;
	if (fstat(fd, &st) < 0 || st.st_size < (off_t)sizeof(Elf64_Ehdr)) {
		close(fd);
		return nullptr;
	}
	size_t size = (size_t)st.st_size;
	void *map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
	close(fd);
	if (map == MAP_FAILED)
		return nullptr;
	void *result = nullptr;
	const auto *bytes = (const uint8_t *)map;
	const auto *ehdr = (const Elf64_Ehdr *)bytes;
	if (std::memcmp(ehdr->e_ident, ELFMAG, SELFMAG) == 0 &&
	    ehdr->e_ident[EI_CLASS] == ELFCLASS64 && ehdr->e_shoff != 0 &&
	    ehdr->e_shentsize == sizeof(Elf64_Shdr) &&
	    ehdr->e_shoff + (size_t)ehdr->e_shnum * sizeof(Elf64_Shdr) <=
		    size) {
		const auto *shdrs = (const Elf64_Shdr *)(bytes + ehdr->e_shoff);
		for (unsigned i = 0; i < ehdr->e_shnum && !result; i++) {
			const auto &sh = shdrs[i];
			if (sh.sh_type != SHT_SYMTAB &&
			    sh.sh_type != SHT_DYNSYM)
				continue;
			if (sh.sh_link >= ehdr->e_shnum ||
			    sh.sh_entsize != sizeof(Elf64_Sym) ||
			    sh.sh_offset + sh.sh_size > size)
				continue;
			const auto &strsh = shdrs[sh.sh_link];
			if (strsh.sh_offset + strsh.sh_size > size)
				continue;
			const char *strtab =
				(const char *)(bytes + strsh.sh_offset);
			const auto *syms =
				(const Elf64_Sym *)(bytes + sh.sh_offset);
			size_t count = sh.sh_size / sizeof(Elf64_Sym);
			for (size_t j = 0; j < count; j++) {
				const auto &sym = syms[j];
				unsigned type = ELF64_ST_TYPE(sym.st_info);
				if (sym.st_shndx == SHN_UNDEF ||
				    sym.st_value == 0)
					continue;
				if (type != STT_FUNC && type != STT_NOTYPE)
					continue;
				if (sym.st_name >= strsh.sh_size)
					continue;
				if (std::strcmp(strtab + sym.st_name, name) !=
				    0)
					continue;
				result = (void *)(m.load_bias + sym.st_value);
				break;
			}
		}
	}
	munmap(map, size);
	return result;
}

// Normalize an empty spec to the main executable path.
inline std::string target_module_path(std::string_view module_name)
{
	return module_name.empty() ? proc_maps::get_executable_path() :
				     std::string(module_name);
}

// Visit every readable file-backed VMA of `wanted` in /proc/self/maps.
template <typename F>
void visit_module_ranges(const std::string &wanted, F &&visit)
{
	FILE *maps = fopen("/proc/self/maps", "re");
	if (!maps)
		return;
	char *line = nullptr;
	size_t cap = 0;
	while (getline(&line, &cap, maps) > 0) {
		unsigned long lo, hi;
		char perms[8] = {};
		char *path = nullptr;
		if (sscanf(line, "%lx-%lx %4s %*s %*s %*s %ms", &lo, &hi, perms,
			   &path) != 4)
			continue;
		std::string mapped(path ? path : "");
		free(path);
		if (perms[0] != 'r' || mapped.empty() ||
		    mapped.front() != '/' ||
		    !module_path_matches(mapped, wanted))
			continue;
		visit((uintptr_t)lo, (uintptr_t)hi);
	}
	free(line);
	fclose(maps);
}
} // namespace detail

inline void *get_module_base_addr(const char *module_name)
{
	std::string wanted = module_name ? module_name : "";
	auto modules = detail::enumerate_modules();
	if (modules.empty())
		return nullptr;
	if (wanted.empty() || detail::same_file(wanted, modules[0].path))
		return (void *)modules[0].base;
	for (const auto &m : modules) {
		if (detail::module_matches(m, wanted))
			return (void *)m.base;
	}
	return nullptr;
}

inline void *
resolve_function_addr_by_module_offset(std::string_view module_name,
				       uintptr_t func_offset)
{
	const std::string exec_path = proc_maps::get_executable_path();
	std::error_code ec;
	// Resolve the executable alias the same way for the base and its VMAs.
	const std::string resolved_name =
		(module_name.empty() ||
		 std::filesystem::equivalent(module_name, exec_path, ec)) ?
			"" :
			std::string(module_name);
	const std::string &target_path =
		resolved_name.empty() ? exec_path : resolved_name;
	if (void *vma_addr = proc_maps::resolve_exec_vma_by_file_offset(
		    target_path, func_offset)) {
		return vma_addr;
	}
	void *module_base_addr = get_module_base_addr(resolved_name.c_str());
	if (!module_base_addr) {
		// It's not a bug, it might be an attach to an unrelated
		// process when using LD_PRELOAD.
		SPDLOG_INFO("Failed to find module base address for {}",
			    module_name);
		return nullptr;
	}
	// Reject both integer overflow and unmapped gaps. Missing mappings
	// fail closed: an unchecked address must never reach a trampoline
	// writer.
	const auto base = reinterpret_cast<uintptr_t>(module_base_addr);
	if (func_offset > UINTPTR_MAX - base ||
	    !module_contains_address(resolved_name, base + func_offset)) {
		SPDLOG_ERROR("Module offset 0x{:x} is not mapped in {}",
			     func_offset, module_name);
		return nullptr;
	}
	return reinterpret_cast<void *>(base + func_offset);
}

inline void *find_function_addr_by_name(const char *name)
{
	if (!name)
		return nullptr;
	if (void *p = dlsym(RTLD_DEFAULT, name); p)
		return p;
	for (const auto &m : detail::enumerate_modules()) {
		if (m.path.empty())
			continue;
		if (void *p = detail::lookup_symbol_in_file(m, name); p)
			return p;
	}
	return nullptr;
}

inline void *find_module_export_by_name(const char *module_name,
					const char *symbol_name)
{
	if (!symbol_name)
		return nullptr;
	if (!module_name || module_name[0] == '\0')
		return dlsym(RTLD_DEFAULT, symbol_name);
	void *handle = dlopen(module_name, RTLD_LAZY | RTLD_NOLOAD);
	if (!handle)
		return nullptr;
	void *result = dlsym(handle, symbol_name);
	dlclose(handle);
	return result;
}

inline uintptr_t module_mapped_extent(std::string_view module_name)
{
	const std::string wanted = detail::target_module_path(module_name);
	uintptr_t begin = UINTPTR_MAX;
	uintptr_t end = 0;
	detail::visit_module_ranges(wanted, [&](uintptr_t lo, uintptr_t hi) {
		begin = std::min(begin, lo);
		end = std::max(end, hi);
	});
	return end > begin ? end - begin : 0;
}

inline bool module_contains_address(std::string_view module_name,
				    uintptr_t address)
{
	const std::string wanted = detail::target_module_path(module_name);
	bool found = false;
	detail::visit_module_ranges(wanted, [&](uintptr_t lo, uintptr_t hi) {
		if (address >= lo && address < hi)
			found = true;
	});
	return found;
}

inline bool is_module_mapped(const char *module_name)
{
	if (!module_name || module_name[0] == '\0')
		return true;
	return get_module_base_addr(module_name) != nullptr;
}

} // namespace attach
} // namespace bpftime

#endif // __linux__

#endif
