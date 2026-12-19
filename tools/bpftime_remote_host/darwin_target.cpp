/* SPDX-License-Identifier: MIT
 * Darwin target backend: Mach-O / dyld_shared_cache symbol + DOF reader,
 * EM_AARCH64 ET_DYN stub ELF synthesizer (.eh_frame, .note.stapsdt), and
 * virtualized proc maps.
 */
#ifdef __APPLE__
#include "remote_host.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <frida-gum.h>
#include <libproc.h>
#include <mach-o/dyld.h>
#include <mach-o/fat.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>
#include <signal.h>
#include <spdlog/spdlog.h>
#include <sys/dtrace.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <set>
#include <unordered_map>

namespace bpftime::remote
{

namespace
{

constexpr const char *kDyldPrefix = "/bpftime-dyld";
constexpr const char *kLibSystemVirtual =
	"/bpftime-dyld/usr/lib/libSystem.B.dylib";
constexpr const char *kLibSystemReal = "/usr/lib/libSystem.B.dylib";
constexpr uint64_t kUmbrellaSynthBase = 0x10000000ULL,
		   kUmbrellaSynthStride = 16;

struct SymbolEntry {
	std::string name;
	uint64_t offset;
};
struct StapSdtEntry {
	uint64_t addr;
	std::string provider, probe, argfmt;
};
struct ModuleSymbols {
	std::string canonical_path;
	uint64_t text_size = 0;
	std::vector<SymbolEntry> symbols;
	std::vector<StapSdtEntry> sdt_notes;
};
struct UmbrellaIndex {
	std::unordered_map<uint64_t, std::pair<std::string, uint64_t>>
		translations;
	ModuleSymbols stub;
};

// The umbrella index memoizes the expensive dyld_shared_cache enumeration.
std::mutex g_symbol_mutex;
UmbrellaIndex g_umbrella;
bool g_umbrella_built = false;

template <typename T> const T *at(const uint8_t *base, size_t off = 0)
{
	return reinterpret_cast<const T *>(base + off);
}
bool is_dyld_virtual_path(const std::string &p)
{
	return p.rfind(kDyldPrefix, 0) == 0;
}
std::string dyld_virtual_to_real(const std::string &p)
{
	return is_dyld_virtual_path(p) ? p.substr(strlen(kDyldPrefix)) : p;
}
std::string normalize_symbol(const char *raw)
{
	return !raw ? std::string{} :
		      std::string(raw[0] == '_' ? raw + 1 : raw);
}
inline uintptr_t strip_pac(uintptr_t p)
{
	return p & 0x0000007fffffffffULL;
}

struct MappedFile {
	const uint8_t *data = nullptr;
	size_t size = 0;
	FdGuard fd;
	~MappedFile()
	{
		if (data && data != MAP_FAILED)
			munmap(const_cast<uint8_t *>(data), size);
	}
	bool open(const std::string &path)
	{
		fd.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
		struct stat st {};
		if (fd.fd < 0 || fstat(fd.fd, &st) != 0 ||
		    st.st_size < off_t(sizeof(uint32_t)))
			return false;
		size = size_t(st.st_size);
		data = static_cast<const uint8_t *>(
			mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd.fd, 0));
		return data && data != MAP_FAILED;
	}
};

void parse_dof_section(const uint8_t *dof, size_t dof_size,
		       uint64_t sect_vmaddr, uint64_t text_vmaddr,
		       std::vector<StapSdtEntry> &out)
{
	if (dof_size < sizeof(dof_hdr_t))
		return;
	const auto *hdr = at<dof_hdr_t>(dof);
	if (hdr->dofh_ident[DOF_ID_MAG0] != DOF_MAG_MAG0 ||
	    hdr->dofh_ident[DOF_ID_MAG1] != DOF_MAG_MAG1 ||
	    hdr->dofh_ident[DOF_ID_MAG2] != DOF_MAG_MAG2 ||
	    hdr->dofh_ident[DOF_ID_MAG3] != DOF_MAG_MAG3 ||
	    hdr->dofh_secsize < sizeof(dof_sec_t) ||
	    hdr->dofh_secoff + uint64_t(hdr->dofh_secnum) * hdr->dofh_secsize >
		    dof_size)
		return;

	auto get_sec = [&](uint32_t idx) -> const dof_sec_t * {
		if (idx >= hdr->dofh_secnum)
			return nullptr;
		const auto *s = at<dof_sec_t>(
			dof,
			hdr->dofh_secoff + uint64_t(idx) * hdr->dofh_secsize);
		return s->dofs_offset + s->dofs_size <= dof_size ? s : nullptr;
	};

	for (uint32_t i = 0; i < hdr->dofh_secnum; i++) {
		const auto *pv_sec = get_sec(i);
		if (!pv_sec || pv_sec->dofs_type != DOF_SECT_PROVIDER ||
		    pv_sec->dofs_size < sizeof(dof_provider_t))
			continue;
		const auto *pv = at<dof_provider_t>(dof, pv_sec->dofs_offset);
		const auto *str_sec = get_sec(pv->dofpv_strtab);
		const auto *prb_sec = get_sec(pv->dofpv_probes);
		const auto *off_sec = get_sec(pv->dofpv_proffs);
		if (!str_sec || !prb_sec || !off_sec ||
		    prb_sec->dofs_entsize < sizeof(dof_probe_t))
			continue;

		const char *strs = at<char>(dof, str_sec->dofs_offset);
		auto safe_str = [&](uint32_t idx) -> std::string {
			return idx < str_sec->dofs_size ?
				       std::string(strs + idx,
						   strnlen(strs + idx,
							   str_sec->dofs_size -
								   idx)) :
				       std::string{};
		};
		std::string provider = safe_str(pv->dofpv_name);
		if (provider.empty())
			continue;

		const auto *offs = at<uint32_t>(dof, off_sec->dofs_offset);
		size_t total_offs = off_sec->dofs_size / sizeof(uint32_t);
		size_t nprobes = prb_sec->dofs_size / prb_sec->dofs_entsize;
		for (size_t pi = 0; pi < nprobes; pi++) {
			const auto *pr = at<dof_probe_t>(
				dof, prb_sec->dofs_offset +
					     pi * prb_sec->dofs_entsize);
			std::string probe = safe_str(pr->dofpr_name);
			if (probe.empty())
				continue;
			std::string argfmt;
			for (uint8_t a = 0;
			     a < std::min<uint8_t>(pr->dofpr_nargc, 8); a++)
				argfmt += (a ? " 8@x" : "8@x") +
					  std::to_string(a);
			uint64_t base_vm =
				pr->dofpr_addr ? pr->dofpr_addr : sect_vmaddr;
			for (uint16_t k = 0; k < pr->dofpr_noffs; k++) {
				size_t oidx = size_t(pr->dofpr_offidx) + k;
				if (oidx >= total_offs)
					break;
				uint64_t site_vm = uint64_t(
					int64_t(base_vm) + int32_t(offs[oidx]));
				if (site_vm >= text_vmaddr)
					out.push_back({ site_vm - text_vmaddr,
							provider, probe,
							argfmt });
			}
		}
	}
}

void parse_macho_64(const uint8_t *base, size_t size, ModuleSymbols &out)
{
	if (size < sizeof(mach_header_64))
		return;
	const auto *mh = at<mach_header_64>(base);
	if (mh->magic != MH_MAGIC_64 || mh->cputype != CPU_TYPE_ARM64)
		return;
	const uint8_t *p = base + sizeof(mach_header_64);
	const symtab_command *symtab = nullptr;
	std::vector<const section_64 *> dof_sections;
	uint64_t text_vmaddr = 0;
	for (uint32_t i = 0;
	     i < mh->ncmds && p + sizeof(load_command) <= base + size; i++) {
		const auto *cmd = at<load_command>(p);
		if (cmd->cmdsize < sizeof(load_command) ||
		    p + cmd->cmdsize > base + size)
			break;
		if (cmd->cmd == LC_SEGMENT_64) {
			const auto *seg = at<segment_command_64>(p);
			if (strcmp(seg->segname, "__TEXT") == 0) {
				text_vmaddr = seg->vmaddr;
				out.text_size = seg->vmsize;
			}
			const auto *sect =
				at<section_64>(p, sizeof(segment_command_64));
			for (uint32_t s = 0; s < seg->nsects; s++, sect++)
				if (strncmp(sect->sectname, "__dof", 5) == 0)
					dof_sections.push_back(sect);
		} else if (cmd->cmd == LC_SYMTAB) {
			symtab = at<symtab_command>(p);
		}
		p += cmd->cmdsize;
	}
	if (symtab &&
	    size_t(symtab->symoff) + size_t(symtab->nsyms) * sizeof(nlist_64) <=
		    size &&
	    size_t(symtab->stroff) + symtab->strsize <= size) {
		const char *strtab = at<char>(base, symtab->stroff);
		const auto *syms = at<nlist_64>(base, symtab->symoff);
		std::set<std::string> seen;
		for (uint32_t i = 0; i < symtab->nsyms; i++) {
			const nlist_64 &n = syms[i];
			if ((n.n_type & (N_STAB | N_PEXT)) ||
			    (n.n_type & N_TYPE) != N_SECT || !n.n_value ||
			    !n.n_un.n_strx ||
			    n.n_un.n_strx >= symtab->strsize ||
			    n.n_value < text_vmaddr ||
			    (out.text_size &&
			     n.n_value - text_vmaddr >= out.text_size))
				continue;
			if (std::string name =
				    normalize_symbol(strtab + n.n_un.n_strx);
			    !name.empty() && seen.insert(name).second)
				out.symbols.push_back(
					{ std::move(name),
					  n.n_value - text_vmaddr });
		}
	}
	for (const section_64 *sect : dof_sections)
		if (size_t(sect->offset) + sect->size <= size)
			parse_dof_section(base + sect->offset, sect->size,
					  sect->addr, text_vmaddr,
					  out.sdt_notes);
}

ModuleSymbols parse_disk_macho(const std::string &path)
{
	ModuleSymbols out;
	out.canonical_path = path;
	MappedFile file;
	if (!file.open(path)) {
		SPDLOG_WARN("synth_elf: cannot open {}", path);
		return out;
	}
	uint32_t magic = 0;
	memcpy(&magic, file.data, sizeof(magic));
	if (magic == MH_MAGIC_64) {
		parse_macho_64(file.data, file.size, out);
	} else if (magic == FAT_CIGAM || magic == FAT_MAGIC) {
		bool be = (magic == FAT_CIGAM);
		auto rd = [&](uint32_t v) { return be ? ntohl(v) : v; };
		uint32_t n = rd(at<fat_header>(file.data)->nfat_arch);
		const auto *archs = at<fat_arch>(file.data, sizeof(fat_header));
		for (uint32_t i = 0;
		     i < n &&
		     sizeof(fat_header) + size_t(i + 1) * sizeof(fat_arch) <=
			     file.size;
		     i++) {
			if (rd(archs[i].cputype) != CPU_TYPE_ARM64)
				continue;
			uint32_t off = rd(archs[i].offset),
				 sz = rd(archs[i].size);
			if (size_t(off) + sz <= file.size)
				parse_macho_64(file.data + off, sz, out);
			break;
		}
	} else {
		SPDLOG_WARN("synth_elf: bad Mach-O magic 0x{:x} in {}", magic,
			    path);
	}
	std::sort(out.symbols.begin(), out.symbols.end(),
		  [](const auto &a, const auto &b) { return a.name < b.name; });
	return out;
}

uint64_t find_loaded_text_size(const std::string &real_path)
{
	for (uint32_t i = 0; i < _dyld_image_count(); i++) {
		const char *img = _dyld_get_image_name(i);
		if (!img || real_path != img)
			continue;
		const auto *mh = reinterpret_cast<const mach_header_64 *>(
			_dyld_get_image_header(i));
		if (!mh || mh->magic != MH_MAGIC_64)
			break;
		const uint8_t *p = reinterpret_cast<const uint8_t *>(mh) +
				   sizeof(mach_header_64);
		for (uint32_t c = 0; c < mh->ncmds; c++) {
			const auto *cmd = at<load_command>(p);
			if (cmd->cmd == LC_SEGMENT_64 &&
			    strcmp(at<segment_command_64>(p)->segname,
				   "__TEXT") == 0)
				return at<segment_command_64>(p)->vmsize;
			p += cmd->cmdsize;
		}
		break;
	}
	return 0;
}

struct SymCollectCtx {
	std::vector<SymbolEntry> symbols;
	std::set<std::string> seen;
	uintptr_t base;
	uint64_t max_span;
	bool normalize;

	void add(const char *raw, uintptr_t raw_addr, bool norm, bool dedup)
	{
		if (!raw || !raw_addr)
			return;
		uintptr_t addr = strip_pac(raw_addr);
		if (addr < base || addr - base >= max_span)
			return;
		std::string name =
			norm ? normalize_symbol(raw) : std::string(raw);
		if (!name.empty() && (!dedup || seen.insert(name).second))
			symbols.push_back(
				{ std::move(name), uint64_t(addr - base) });
	}
};

gboolean export_cb(const GumExportDetails *d, gpointer ud)
{
	if (d->type == GUM_EXPORT_FUNCTION)
		static_cast<SymCollectCtx *>(ud)->add(
			d->name, uintptr_t(d->address), true, false);
	return TRUE;
}

gboolean symbol_cb(const GumSymbolDetails *d, gpointer ud)
{
	auto *c = static_cast<SymCollectCtx *>(ud);
	c->add(d->name, uintptr_t(d->address), c->normalize, true);
	return TRUE;
}

ModuleSymbols enumerate_runtime(const std::string &real_path, bool raw_symbols)
{
	ModuleSymbols out;
	out.canonical_path = real_path;
	void *h = dlopen(real_path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
	if (!h)
		h = dlopen(real_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
	if (!h)
		return out;
	out.text_size = find_loaded_text_size(real_path);
	const char *slash = strrchr(real_path.c_str(), '/');
	GumModule *module = gum_process_find_module_by_name(real_path.c_str());
	if (!module && slash)
		module = gum_process_find_module_by_name(slash + 1);
	if (!module)
		return out;
	const GumMemoryRange *range = gum_module_get_range(module);
	uintptr_t base = range ? strip_pac(uintptr_t(range->base_address)) : 0;
	if (!base)
		return out;
	uint64_t max_span = out.text_size ? out.text_size : (64ULL << 20);
	SymCollectCtx ctx{ {}, {}, base, max_span, !raw_symbols };
	if (raw_symbols) {
		gum_module_enumerate_symbols(module, symbol_cb, &ctx);
	} else {
		gum_module_enumerate_exports(module, export_cb, &ctx);
		if (ctx.symbols.empty() && slash)
			if (GumModule *named =
				    gum_process_find_module_by_name(slash + 1))
				gum_module_enumerate_exports(named, export_cb,
							     &ctx);
		if (real_path.rfind("/usr/lib/system/", 0) == 0)
			gum_module_enumerate_symbols(module, symbol_cb, &ctx);
		std::sort(ctx.symbols.begin(), ctx.symbols.end(),
			  [](const auto &a, const auto &b) {
				  return a.name < b.name;
			  });
		ctx.symbols.erase(std::unique(ctx.symbols.begin(),
					      ctx.symbols.end(),
					      [](const auto &a, const auto &b) {
						      return a.name == b.name;
					      }),
				  ctx.symbols.end());
	}
	out.symbols = std::move(ctx.symbols);
	return out;
}

UmbrellaIndex build_libsystem_umbrella(const std::string &virtual_path)
{
	static constexpr const char *kChildren[] = {
		"/usr/lib/system/libsystem_malloc.dylib",
		"/usr/lib/system/libsystem_c.dylib",
		"/usr/lib/system/libsystem_kernel.dylib",
		"/usr/lib/system/libsystem_pthread.dylib",
		"/usr/lib/system/libsystem_platform.dylib",
	};
	UmbrellaIndex idx;
	idx.stub.canonical_path = virtual_path;
	idx.stub.text_size = find_loaded_text_size(kLibSystemReal);

	// Resolve PAC re-export veneers to their deep allocator
	// implementations.
	const std::string malloc_lib = kChildren[0];
	auto malloc_syms = enumerate_runtime(malloc_lib, true).symbols;
	std::unordered_map<std::string, uint64_t> deep_off;
	auto pick_deep = [&](const char *pub,
			     std::initializer_list<const char *> cands) {
		for (const char *c : cands)
			for (const auto &e : malloc_syms)
				if (e.name == c) {
					deep_off[pub] = e.offset;
					return;
				}
	};
	pick_deep("malloc", { "_xzm_xzone_malloc", "malloc_type_zone_malloc",
			      "szone_malloc", "nanov2_malloc", "malloc" });
	pick_deep("free", { "_xzm_free", "szone_free", "nanov2_free", "free" });

	std::set<std::string> seen;
	uint64_t synth_off = kUmbrellaSynthBase;
	for (const char *child : kChildren) {
		for (const auto &sym :
		     enumerate_runtime(child, false).symbols) {
			if (!seen.insert(sym.name).second)
				continue;
			auto d = deep_off.find(sym.name);
			idx.translations[synth_off] =
				d != deep_off.end() ?
					std::make_pair(malloc_lib, d->second) :
					std::make_pair(std::string(child),
						       sym.offset);
			idx.stub.symbols.push_back({ sym.name, synth_off });
			synth_off += kUmbrellaSynthStride;
		}
	}
	std::sort(idx.stub.symbols.begin(), idx.stub.symbols.end(),
		  [](const auto &a, const auto &b) { return a.name < b.name; });
	return idx;
}

struct Elf64_Ehdr_D {
	uint8_t e_ident[16];
	uint16_t e_type, e_machine;
	uint32_t e_version;
	uint64_t e_entry, e_phoff, e_shoff;
	uint32_t e_flags;
	uint16_t e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum,
		e_shstrndx;
};
struct Elf64_Phdr_D {
	uint32_t p_type, p_flags;
	uint64_t p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align;
};
struct Elf64_Shdr_D {
	uint32_t sh_name, sh_type;
	uint64_t sh_flags, sh_addr, sh_offset, sh_size;
	uint32_t sh_link, sh_info;
	uint64_t sh_addralign, sh_entsize;
};
struct Elf64_Sym_D {
	uint32_t st_name;
	uint8_t st_info, st_other;
	uint16_t st_shndx;
	uint64_t st_value, st_size;
};

// Little-endian stub; every supported host (arm64/x86_64) is LE.
template <typename T> void append_le(std::vector<uint8_t> &out, T v)
{
	size_t off = out.size();
	out.resize(off + sizeof(T));
	memcpy(out.data() + off, &v, sizeof(T));
}
void append_bytes(std::vector<uint8_t> &out, const void *p, size_t n)
{
	const auto *b = static_cast<const uint8_t *>(p);
	out.insert(out.end(), b, b + n);
}
void pad_to(std::vector<uint8_t> &out, size_t align)
{
	if (size_t rem = out.size() % align)
		out.resize(out.size() + (align - rem), 0);
}
uint32_t add_str(std::vector<uint8_t> &tab, const std::string &s)
{
	uint32_t off = uint32_t(tab.size());
	tab.insert(tab.end(), s.begin(), s.end());
	tab.push_back(0);
	return off;
}

std::vector<uint8_t> build_stapsdt_notes(const std::vector<StapSdtEntry> &notes)
{
	std::vector<uint8_t> out;
	static constexpr char kOwner[] = "stapsdt";
	for (const auto &n : notes) {
		std::vector<uint8_t> desc;
		append_le<uint64_t>(desc, n.addr);
		append_le<uint64_t>(desc, 0);
		append_le<uint64_t>(desc, 0);
		for (const auto *s : { &n.provider, &n.probe, &n.argfmt })
			append_bytes(desc, s->c_str(), s->size() + 1);
		append_le<uint32_t>(out, sizeof(kOwner));
		append_le<uint32_t>(out, uint32_t(desc.size()));
		append_le<uint32_t>(out, 3); // NT_STAPSDT
		append_bytes(out, kOwner, sizeof(kOwner));
		pad_to(out, 4);
		append_bytes(out, desc.data(), desc.size());
		pad_to(out, 4);
	}
	return out;
}

std::vector<uint8_t>
build_arm64_eh_frame(const std::vector<uint64_t> &sorted_offsets,
		     uint64_t text_span)
{
	static constexpr uint8_t kCie[24] = {
		20, 0,	  0,  0, 0, 0, 0, 0, 1, 0, 4, 0x78,
		30, 0x0c, 31, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	};
	static constexpr uint8_t kOpsEntry[8] = { 0x41, 0x0c, 29,   16,
						  0x9d, 2,    0x9e, 1 };
	static constexpr uint8_t kOpsBody[8] = { 0x0c, 29,   16, 0x9d,
						 2,    0x9e, 1,	 0x00 };
	static constexpr uint8_t kOpsStub[8] = {};

	std::vector<uint8_t> out(kCie, kCie + sizeof(kCie));
	auto emit_fde = [&](uint64_t start, uint64_t end, bool is_sym_start) {
		if (start == 0)
			start = 4;
		if (end <= start)
			return;
		uint32_t fde_pos = uint32_t(out.size());
		append_le<uint32_t>(out, 28);
		append_le<uint32_t>(out, fde_pos + 4);
		append_le<uint64_t>(out, start);
		append_le<uint64_t>(out, end - start);
		append_bytes(out,
			     !is_sym_start     ? kOpsBody :
			     (end - start) > 4 ? kOpsEntry :
						 kOpsStub,
			     8);
	};

	auto end_it = std::lower_bound(sorted_offsets.begin(),
				       sorted_offsets.end(), text_span);
	if (end_it == sorted_offsets.begin()) {
		emit_fde(4, text_span, false);
	} else {
		if (sorted_offsets.front() > 4)
			emit_fde(4, sorted_offsets.front(), false);
		for (auto it = sorted_offsets.begin(); it != end_it; ++it)
			emit_fde(*it, (it + 1 < end_it) ? *(it + 1) : text_span,
				 *it != 0);
	}
	append_le<uint32_t>(out, 0);
	return out;
}

std::vector<uint8_t> build_stub_elf(const ModuleSymbols &module)
{
	std::vector<uint64_t> sorted_offsets;
	sorted_offsets.reserve(module.symbols.size());
	for (const auto &s : module.symbols)
		sorted_offsets.push_back(s.offset);
	std::sort(sorted_offsets.begin(), sorted_offsets.end());
	sorted_offsets.erase(std::unique(sorted_offsets.begin(),
					 sorted_offsets.end()),
			     sorted_offsets.end());

	constexpr uint64_t kDefaultFuncSize = 32;
	auto size_for = [&](uint64_t off) -> uint64_t {
		auto it = std::upper_bound(sorted_offsets.begin(),
					   sorted_offsets.end(), off);
		if (it == sorted_offsets.end())
			return module.text_size > off ?
				       std::max(kDefaultFuncSize,
						module.text_size - off) :
				       kDefaultFuncSize;
		return (*it > off) ? (*it - off) : kDefaultFuncSize;
	};

	uint64_t text_span = std::max<uint64_t>(16, module.text_size);
	for (const auto &s : module.symbols)
		text_span = std::max(text_span, s.offset + size_for(s.offset));
	for (const auto &n : module.sdt_notes)
		text_span = std::max(text_span, n.addr + 8);
	text_span = (text_span + 15u) & ~uint64_t(15);
	const bool back_text = text_span <= (1u << 20);

	std::vector<uint8_t> symstr{ 0 }, shstr{ 0 };
	std::vector<Elf64_Sym_D> syms(1);
	syms.reserve(module.symbols.size() + 1);
	for (const auto &s : module.symbols)
		syms.push_back({ add_str(symstr, s.name), (1u << 4) | 2u, 0, 1,
				 s.offset, size_for(s.offset) });

	auto note_bytes = build_stapsdt_notes(module.sdt_notes);
	const bool has_notes = !note_bytes.empty();
	const uint64_t eh_span = std::max<uint64_t>(
		16, module.text_size ?
			    ((module.text_size + 15u) & ~uint64_t(15)) :
			    std::min<uint64_t>(text_span, 64ULL << 20));
	auto eh_frame = build_arm64_eh_frame(sorted_offsets, eh_span);

	static constexpr const char *kSecNames[8] = {
		".text",   ".note.stapsdt", ".eh_frame", ".dynsym",
		".dynstr", ".symtab",	    ".strtab",	 ".shstrtab"
	};
	uint32_t sn[8];
	for (int i = 0; i < 8; i++)
		sn[i] = add_str(shstr, kSecNames[i]);

	const uint16_t shnum = has_notes ? 9 : 8;
	Elf64_Ehdr_D eh{ { 0x7f, 'E', 'L', 'F', 2, 1, 1 },
			 3,
			 183,
			 1,
			 0,
			 sizeof(Elf64_Ehdr_D),
			 0,
			 0,
			 sizeof(Elf64_Ehdr_D),
			 sizeof(Elf64_Phdr_D),
			 uint16_t(has_notes ? 2 : 1),
			 sizeof(Elf64_Shdr_D),
			 shnum,
			 uint16_t(shnum - 1) };
	Elf64_Phdr_D ph_load{ 1, 5, 0, 0, 0, 0, 0, 0x1000 };
	Elf64_Phdr_D ph_note{ 4, 4, 0, 0, 0, 0, 0, 4 };

	std::vector<uint8_t> buf;
	append_bytes(buf, &eh, sizeof(eh));
	size_t ph_load_idx = buf.size();
	append_bytes(buf, &ph_load, sizeof(ph_load));
	size_t ph_note_idx = buf.size();
	if (has_notes)
		append_bytes(buf, &ph_note, sizeof(ph_note));

	size_t text_off = buf.size();
	if (back_text)
		buf.resize(text_off + size_t(text_span), 0);
	else
		pad_to(buf, 16);

	auto emit_sec = [&](const void *p, size_t n, size_t align) {
		pad_to(buf, align);
		size_t off = buf.size();
		append_bytes(buf, p, n);
		return off;
	};
	size_t note_off =
		has_notes ? emit_sec(note_bytes.data(), note_bytes.size(), 8) :
			    0;
	size_t eh_off = emit_sec(eh_frame.data(), eh_frame.size(), 8);
	size_t syms_bytes = syms.size() * sizeof(Elf64_Sym_D);
	size_t dynsym_off = emit_sec(syms.data(), syms_bytes, 8);
	size_t dynstr_off = emit_sec(symstr.data(), symstr.size(), 1);
	size_t symtab_off = emit_sec(syms.data(), syms_bytes, 8);
	size_t strtab_off = emit_sec(symstr.data(), symstr.size(), 1);
	size_t shstr_off = emit_sec(shstr.data(), shstr.size(), 1);

	pad_to(buf, 8);
	size_t shoff = buf.size();
	auto add_shdr = [&](uint32_t name, uint32_t type, uint64_t flags,
			    uint64_t addr, uint64_t off, uint64_t size,
			    uint64_t align, uint32_t link = 0,
			    uint32_t info = 0, uint64_t entsize = 0) {
		Elf64_Shdr_D sh{ name, type, flags, addr,  off,
				 size, link, info,  align, entsize };
		append_bytes(buf, &sh, sizeof(sh));
	};

	uint32_t idx_dynsym = has_notes ? 4 : 3;
	add_shdr(0, 0, 0, 0, 0, 0, 0);
	add_shdr(sn[0], 1, 6, text_off, text_off, text_span, 8);
	if (has_notes)
		add_shdr(sn[1], 7, 0, 0, note_off, note_bytes.size(), 4);
	add_shdr(sn[2], 1, 2, eh_off, eh_off, eh_frame.size(), 8);
	add_shdr(sn[3], 11, 2, dynsym_off, dynsym_off, syms_bytes, 8,
		 idx_dynsym + 1, 1, sizeof(Elf64_Sym_D));
	add_shdr(sn[4], 3, 2, dynstr_off, dynstr_off, symstr.size(), 1);
	add_shdr(sn[5], 2, 0, 0, symtab_off, syms_bytes, 8, idx_dynsym + 3, 1,
		 sizeof(Elf64_Sym_D));
	add_shdr(sn[6], 3, 0, 0, strtab_off, symstr.size(), 1);
	add_shdr(sn[7], 3, 0, 0, shstr_off, shstr.size(), 1);

	eh.e_shoff = shoff;
	ph_load.p_filesz = buf.size();
	uint64_t span_page = (text_span + 0xfff) & ~uint64_t(0xfff);
	ph_load.p_memsz = back_text ? buf.size() :
				      std::max<uint64_t>(buf.size(), span_page);
	memcpy(buf.data(), &eh, sizeof(eh));
	memcpy(buf.data() + ph_load_idx, &ph_load, sizeof(ph_load));
	if (has_notes) {
		ph_note.p_offset = ph_note.p_vaddr = ph_note.p_paddr = note_off;
		ph_note.p_filesz = ph_note.p_memsz = note_bytes.size();
		memcpy(buf.data() + ph_note_idx, &ph_note, sizeof(ph_note));
	}
	return buf;
}

const UmbrellaIndex &libsystem_umbrella_locked()
{
	if (!g_umbrella_built) {
		g_umbrella = build_libsystem_umbrella(kLibSystemVirtual);
		g_umbrella_built = true;
	}
	return g_umbrella;
}

ModuleSymbols resolve_module_symbols(const std::string &path)
{
	std::lock_guard<std::mutex> guard(g_symbol_mutex);
	if (is_dyld_virtual_path(path)) {
		std::string real = dyld_virtual_to_real(path);
		if (real == kLibSystemReal)
			return libsystem_umbrella_locked().stub;
		ModuleSymbols mod = enumerate_runtime(real, false);
		mod.canonical_path = path;
		return mod;
	}
	return parse_disk_macho(path);
}

// Per-user snapshot under the user's own dir, never a world-writable /tmp path.
std::string maps_snapshot_path(pid_t pid)
{
	if (const char *xdg = std::getenv("XDG_RUNTIME_DIR"); xdg && *xdg)
		return std::string(xdg) + "/bpftime/maps-" +
		       std::to_string(pid) + ".txt";
	const char *home = std::getenv("HOME");
	std::string base = (home && *home) ?
				   std::string(home) + "/.cache/bpftime" :
				   ".bpftime";
	return base + "/maps-" + std::to_string(pid) + ".txt";
}

} // namespace

void platform_init()
{
	gum_init_embedded();
}

ProcCheckResult platform_proc_check(pid_t pid)
{
	ProcCheckResult r;
	if (pid <= 0 || kill(pid, 0) != 0)
		return r;
	r.alive = true;
	char path[PROC_PIDPATHINFO_MAXSIZE] = {};
	if (proc_pidpath(pid, path, sizeof(path)) > 0) {
		r.exe = path;
		size_t slash = r.exe.find_last_of('/');
		r.comm = slash == std::string::npos ? r.exe :
						      r.exe.substr(slash + 1);
	}
	return r;
}

std::string platform_proc_maps(pid_t pid)
{
	std::ifstream f(maps_snapshot_path(pid));
	if (!f)
		return {};
	std::string line, out;
	while (std::getline(f, line)) {
		for (const char *pref : { "/usr/lib/", "/System/Library/" }) {
			if (size_t p = line.find(pref);
			    p != std::string::npos) {
				line.insert(p, kDyldPrefix);
				break;
			}
		}
		out += line;
		out.push_back('\n');
	}
	return out;
}

std::vector<uint8_t> platform_fetch_elf(const std::string &path,
					std::string &canonical_path)
{
	ModuleSymbols mod = resolve_module_symbols(path);
	if (mod.symbols.empty())
		SPDLOG_WARN("fetch_elf: no symbols extracted for {}", path);
	canonical_path = mod.canonical_path.empty() ? path : mod.canonical_path;
	return build_stub_elf(mod);
}

bool platform_translate_uprobe(std::string &module, uint64_t &offset)
{
	if (module == kLibSystemVirtual || module == kLibSystemReal) {
		std::lock_guard<std::mutex> guard(g_symbol_mutex);
		const auto &tr = libsystem_umbrella_locked().translations;
		if (auto it = tr.find(offset); it != tr.end()) {
			module = it->second.first;
			offset = it->second.second;
			return true;
		}
	} else if (is_dyld_virtual_path(module)) {
		module = dyld_virtual_to_real(module);
		return true;
	}
	return false;
}

void platform_refresh_agent(pid_t)
{
}

} // namespace bpftime::remote
#endif
