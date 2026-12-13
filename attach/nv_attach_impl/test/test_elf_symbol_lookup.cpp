#include "nv_elf_introspect.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include <elf.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace bpftime::attach::elf_introspect;

namespace
{
constexpr const char *kStub = "__device_stub__Z6kernelPi";

// Minimal ELF64 with only .symtab/.strtab: `_fini` (zero-sized), then a
// `$x` mapping symbol sharing the stub's address, the sized kernel host
// stub, and a zero-sized local label inside the stub.
std::filesystem::path write_fixture_elf()
{
	const std::string strtab =
		std::string("\0_fini\0$x\0", 10) + kStub + std::string("\0label\0", 7);
	const auto name_off = [&](const char *n) {
		return (Elf64_Word)strtab.find(std::string(n) + '\0', 1);
	};
	auto sym = [](Elf64_Word name, Elf64_Addr value, Elf64_Xword size,
		      unsigned char bind, unsigned char type) {
		Elf64_Sym s{};
		s.st_name = name;
		s.st_value = value;
		s.st_size = size;
		s.st_info = ELF64_ST_INFO(bind, type);
		s.st_shndx = 1;
		return s;
	};
	const std::vector<Elf64_Sym> syms = {
		Elf64_Sym{},
		sym(name_off("_fini"), 0x1000, 0, STB_GLOBAL, STT_FUNC),
		sym(name_off("$x"), 0x2000, 0, STB_LOCAL, STT_NOTYPE),
		sym(name_off(kStub), 0x2000, 0x40, STB_GLOBAL, STT_FUNC),
		sym(name_off("label"), 0x2008, 0, STB_LOCAL, STT_NOTYPE),
	};

	const std::size_t strtab_off = sizeof(Elf64_Ehdr);
	const std::size_t symtab_off = (strtab_off + strtab.size() + 7) & ~7ul;
	const std::size_t symtab_size = syms.size() * sizeof(Elf64_Sym);
	const std::size_t shoff = symtab_off + symtab_size;

	Elf64_Ehdr eh{};
	std::memcpy(eh.e_ident, ELFMAG, SELFMAG);
	eh.e_ident[EI_CLASS] = ELFCLASS64;
	eh.e_ident[EI_DATA] = ELFDATA2LSB;
	eh.e_ident[EI_VERSION] = EV_CURRENT;
	eh.e_type = ET_DYN;
	eh.e_version = EV_CURRENT;
	eh.e_ehsize = sizeof(Elf64_Ehdr);
	eh.e_shoff = shoff;
	eh.e_shentsize = sizeof(Elf64_Shdr);
	eh.e_shnum = 3;

	Elf64_Shdr sh[3]{};
	sh[1].sh_type = SHT_SYMTAB;
	sh[1].sh_offset = symtab_off;
	sh[1].sh_size = symtab_size;
	sh[1].sh_link = 2;
	sh[1].sh_entsize = sizeof(Elf64_Sym);
	sh[2].sh_type = SHT_STRTAB;
	sh[2].sh_offset = strtab_off;
	sh[2].sh_size = strtab.size();

	auto path = std::filesystem::temp_directory_path() /
		    ("bpftime_nv_elf_fixture_" + std::to_string(getpid()));
	std::ofstream out(path, std::ios::binary | std::ios::trunc);
	out.write((const char *)&eh, sizeof(eh));
	out.write(strtab.data(), strtab.size());
	out.write("\0\0\0\0\0\0\0", symtab_off - strtab_off - strtab.size());
	out.write((const char *)syms.data(), symtab_size);
	out.write((const char *)sh, sizeof(sh));
	return path;
}
} // namespace

TEST_CASE("host stub address does not resolve to a preceding zero-sized symbol")
{
	const auto path = write_fixture_elf();
	constexpr std::uintptr_t base = 0x10000000;
	auto syms = read_function_symbols(path.string(), base);
	std::filesystem::remove(path);

	// `$x` is dropped; `_fini`, the stub and the label remain.
	REQUIRE(syms.size() == 3);
	for (const auto &s : syms)
		REQUIRE(s.name[0] != '$');

	const auto name_at = [&](std::uintptr_t off) -> std::string {
		const auto *s = find_symbol(syms, base + off);
		return s ? s->name : std::string("<none>");
	};
	REQUIRE(name_at(0x2000) == kStub);
	REQUIRE(name_at(0x2010) == kStub);
	REQUIRE(name_at(0x1000) == "_fini");
	REQUIRE(name_at(0x1800) == "<none>");
	REQUIRE(name_at(0x2040) == "<none>");
}
