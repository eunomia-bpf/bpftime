#include "gpu_verifier.hpp"
#include "gpu_abi.hpp"
#include "asm_syntax.hpp"
#include "asm_unmarshal.hpp"
#include "crab_verifier.hpp"
#include "ebpf_vm_isa.hpp"
#include "helpers.hpp"
#include "linux/linux_platform.hpp"
#include "platform.hpp"
#include "spec_type_descriptors.hpp"
#include <linux/bpf.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

// GPU (SIMT) eBPF verifier. One TU combines the GPU helper/map platform shim, a
// lane-uniformity dataflow analysis, the SIMT safety rules, and a PREVAIL
// shadow run for the generic eBPF safety checks.
namespace bpftime::verifier::gpu
{
namespace
{
enum class Uniformity { UNKNOWN, UNIFORM, VARYING };
enum class PtrRegion { NONE, UNKNOWN, STACK, MAP_VALUE };
enum class HelperUniformity { UNIFORM, VARYING };
enum class ArgSemantics { NONE, PTR_TO_U64_OUT };
enum class EffectClass { NONE, PROHIBITED };
enum class Behavior { GENERIC, MAP_LOOKUP, MAP_UPDATE, MAP_DELETE };
constexpr int STACK_SIZE = 512;
constexpr int32_t ATOMIC_FETCH = 0x01, ATOMIC_CMPXCHG = 0xf1;
// GPU helper/map ABI ranges come from the shared gpu_abi.hpp header.
struct PointerProvenance {
	PtrRegion region = PtrRegion::NONE;
	std::optional<int32_t> constant_offset{};
	Uniformity offset_uniformity = Uniformity::UNKNOWN,
		   pointee_uniformity = Uniformity::UNKNOWN;
	bool may_target_shared_map = false;
	bool operator==(const PointerProvenance &) const = default;
};
struct UniformityState {
	std::array<Uniformity, 11> regs{};
	std::array<PointerProvenance, 11> pointers{};
	std::array<std::optional<int32_t>, 11> map_fds{};
	std::array<Uniformity, STACK_SIZE> stack_bytes{};
	std::map<int32_t, PointerProvenance> stack_pointer_slots{};
};
struct GpuHelper {
	const char *name;
	ebpf_return_type_t return_type;
	std::array<ebpf_argument_type_t, 5> args{};
	HelperUniformity return_uniformity = HelperUniformity::UNIFORM;
	std::array<ArgSemantics, 5> out_args{};
	EffectClass effect = EffectClass::NONE;
	Behavior behavior = Behavior::GENERIC;
};
using ArgTypes = std::array<ebpf_argument_type_t, 5>;
using OutArgs = std::array<ArgSemantics, 5>;
// Short aliases keep the helper table within the 80-column limit.
constexpr auto R_MAP_VALUE = ::EBPF_RETURN_TYPE_PTR_TO_MAP_VALUE_OR_NULL;
constexpr auto R_INTEGER = ::EBPF_RETURN_TYPE_INTEGER;
constexpr auto R_OR_NORET = ::EBPF_RETURN_TYPE_INTEGER_OR_NO_RETURN_IF_SUCCEED;
constexpr auto A_MAP = ::EBPF_ARGUMENT_TYPE_PTR_TO_MAP;
constexpr auto A_KEY = ::EBPF_ARGUMENT_TYPE_PTR_TO_MAP_KEY;
constexpr auto A_VALUE = ::EBPF_ARGUMENT_TYPE_PTR_TO_MAP_VALUE;
constexpr auto A_ANY = ::EBPF_ARGUMENT_TYPE_ANYTHING;
constexpr auto A_RMEM = ::EBPF_ARGUMENT_TYPE_PTR_TO_READABLE_MEM;
constexpr auto A_CSIZE = ::EBPF_ARGUMENT_TYPE_CONST_SIZE;
constexpr auto A_CSZ0 = ::EBPF_ARGUMENT_TYPE_CONST_SIZE_OR_ZERO;
constexpr auto U_UNIFORM = HelperUniformity::UNIFORM;
constexpr auto U_VARYING = HelperUniformity::VARYING;
constexpr auto E_PROHIBITED = EffectClass::PROHIBITED;
constexpr auto B_LOOKUP = Behavior::MAP_LOOKUP;
constexpr auto B_UPDATE = Behavior::MAP_UPDATE;
constexpr auto B_DELETE = Behavior::MAP_DELETE;
// Wrapper enums shadow PREVAIL's global helper enums, so qualify with ::.
constexpr ArgTypes ARGS_MAP_KEY{ A_MAP, A_KEY };
constexpr OutArgs OUT3{ ArgSemantics::PTR_TO_U64_OUT,
			ArgSemantics::PTR_TO_U64_OUT,
			ArgSemantics::PTR_TO_U64_OUT };
struct HelperEntry {
	int32_t id;
	GpuHelper helper;
};
constexpr std::array<HelperEntry, 17> GPU_HELPERS{ {
	{ 1,
	  { "bpf_map_lookup_elem",
	    R_MAP_VALUE,
	    ARGS_MAP_KEY,
	    U_UNIFORM,
	    {},
	    EffectClass::NONE,
	    B_LOOKUP } },
	{ 2,
	  { "bpf_map_update_elem",
	    R_INTEGER,
	    { A_MAP, A_KEY, A_VALUE, A_ANY },
	    U_VARYING,
	    {},
	    EffectClass::NONE,
	    B_UPDATE } },
	{ 3,
	  { "bpf_map_delete_elem",
	    R_INTEGER,
	    ARGS_MAP_KEY,
	    U_VARYING,
	    {},
	    EffectClass::NONE,
	    B_DELETE } },
	{ 6, { "trace_printk", R_INTEGER, { A_RMEM, A_CSIZE }, U_VARYING } },
	{ 14, { "bpf_get_current_pid_tgid", R_INTEGER, {}, U_UNIFORM } },
	{ 25,
	  { "perf_event_output",
	    R_INTEGER,
	    { A_ANY, A_MAP, A_ANY, A_RMEM, A_CSZ0 },
	    U_VARYING } },
	{ 501,
	  { "ebpf_puts", R_INTEGER, { A_RMEM }, U_UNIFORM, {}, E_PROHIBITED } },
	{ 502, { "bpf_get_globaltimer", R_INTEGER, {}, U_UNIFORM } },
	{ 503, { "bpf_get_block_idx", R_INTEGER, {}, U_UNIFORM, OUT3 } },
	{ 504, { "bpf_get_block_dim", R_INTEGER, {}, U_UNIFORM, OUT3 } },
	{ 505, { "bpf_get_thread_idx", R_INTEGER, {}, U_VARYING, OUT3 } },
	{ 506,
	  { "bpf_gpu_membar", R_INTEGER, {}, U_UNIFORM, {}, E_PROHIBITED } },
	{ 507, { "bpf_cuda_exit", R_OR_NORET, {}, U_UNIFORM } },
	{ 508, { "bpf_get_grid_dim", R_INTEGER, {}, U_UNIFORM, OUT3 } },
	{ 509, { "bpf_get_sm_id", R_INTEGER, {}, U_VARYING } },
	{ 510, { "bpf_get_warp_id", R_INTEGER, {}, U_UNIFORM } },
	{ 511, { "bpf_get_lane_id", R_INTEGER, {}, U_VARYING } },
} };
// Every GPU-only helper in the table must stay inside the shared ABI range.
constexpr bool gpu_helper_ids_in_range()
{
	for (const auto &e : GPU_HELPERS)
		if (e.id >= GPU_HELPER_ID_BEGIN && !is_gpu_helper_id(e.id))
			return false;
	return true;
}
static_assert(gpu_helper_ids_in_range());

// PREVAIL rejects unknown helpers before the uniformity analysis runs, so a
// null result here means the stream never reaches those callers.
const GpuHelper *find_helper(int32_t id)
{
	for (const auto &e : GPU_HELPERS)
		if (e.id == id)
			return &e.helper;
	return nullptr;
}
// Fd-indexed descriptors reserve a GPU_MAP_DESCRIPTOR_DISABLED slot for a
// disabled map.
const BpftimeMapDescriptor *
find_map(const std::vector<BpftimeMapDescriptor> &maps, int32_t fd)
{
	if (fd < 0 || static_cast<size_t>(fd) >= maps.size())
		return nullptr;
	return maps[fd].type == GPU_MAP_DESCRIPTOR_DISABLED ? nullptr :
							      &maps[fd];
}
// GPU map ids are offsets from the shared base; only the map types the runtime
// creates are modelled.
constexpr struct GpuMapMapping {
	uint32_t offset;
	uint32_t map_type;
} GPU_MAP_MAPPINGS[] = {
	{ 1, BPF_MAP_TYPE_HASH },     { 2, BPF_MAP_TYPE_ARRAY },
	{ 3, BPF_MAP_TYPE_ARRAY },    { 4, BPF_MAP_TYPE_ARRAY },
	{ 12, BPF_MAP_TYPE_ARRAY },   { 13, BPF_MAP_TYPE_ARRAY },
	{ 27, BPF_MAP_TYPE_RINGBUF },
};
std::optional<EbpfMapType> try_get_gpu_map_type(uint32_t type)
{
	for (const auto &m : GPU_MAP_MAPPINGS)
		if (type == GPU_MAP_TYPE_BEGIN + m.offset)
			return g_ebpf_platform_linux.get_map_type(m.map_type);
	return std::nullopt;
}
// ---- GPU platform shim for the PREVAIL verifier ----
constexpr ebpf_context_descriptor_t GPU_NO_CONTEXT = { 0, -1, -1, -1 };
bool is_gpu_section(std::string_view s)
{
	return s.find("cuda__") != std::string_view::npos ||
	       s.find("__memcapture") != std::string_view::npos;
}
EbpfProgramType gpu_get_program_type(const std::string &sec,
				     const std::string &)
{
	if (!is_gpu_section(sec))
		throw std::runtime_error("Unsupported GPU section: " + sec);
	auto t = g_ebpf_platform_linux.get_program_type("kprobe/__gpu__", "");
	t.name = "bpftime_gpu";
	t.context_descriptor = &GPU_NO_CONTEXT;
	return t;
}
EbpfHelperPrototype gpu_get_helper_prototype(int32_t id)
{
	const auto *h = find_helper(id);
	if (!h)
		throw std::runtime_error("Unusable GPU helper: " +
					 std::to_string(id));
	EbpfHelperPrototype p{ h->name, h->return_type, {}, false, nullptr };
	std::copy(h->args.begin(), h->args.end(), p.argument_type);
	return p;
}
EbpfMapDescriptor &gpu_get_map_descriptor(int fd)
{
	for (auto &d : global_program_info->map_descriptors)
		if (d.original_fd == fd)
			return d;
	throw std::runtime_error("Invalid map fd: " + std::to_string(fd));
}
// Unsupported GPU map types are rejected up front in verify_gpu_program().
EbpfMapType gpu_get_map_type(uint32_t type)
{
	if (auto m = try_get_gpu_map_type(type))
		return *m;
	return g_ebpf_platform_linux.get_map_type(type);
}
ebpf_platform_t gpu_platform_spec{
	&gpu_get_program_type,
	&gpu_get_helper_prototype,
	[](int32_t id) { return find_helper(id) != nullptr; },
	g_ebpf_platform_linux.map_record_size,
	g_ebpf_platform_linux.parse_maps_section,
	&gpu_get_map_descriptor,
	&gpu_get_map_type,
	[](std::vector<EbpfMapDescriptor> &maps) {
		g_ebpf_platform_linux.resolve_inner_map_references(maps);
	},
};
// ---- Lane-uniformity dataflow ----
constexpr size_t access_width(uint8_t op)
{
	constexpr size_t widths[4] = { 4, 2, 1, 8 };
	return widths[(op & INST_SIZE_MASK) >> 3];
}
constexpr bool in_stack_bounds(int32_t off, size_t w)
{
	return w > 0 && off >= -STACK_SIZE && off <= -1 &&
	       w <= static_cast<size_t>(-off);
}
constexpr size_t stack_idx(int32_t off)
{
	return static_cast<size_t>(STACK_SIZE + off);
}
std::optional<int32_t> add_offset(int32_t off, int64_t delta)
{
	const int64_t r = static_cast<int64_t>(off) + delta;
	if (r < std::numeric_limits<int32_t>::min() ||
	    r > std::numeric_limits<int32_t>::max())
		return std::nullopt;
	return static_cast<int32_t>(r);
}
bool is_lddw_continuation(const ebpf_inst *insns, size_t pc)
{
	return pc > 0 && insns[pc - 1].opcode == INST_OP_LDDW_IMM;
}
bool is_conditional_jump(const ebpf_inst &i)
{
	const uint8_t cls = i.opcode & INST_CLS_MASK;
	return (cls == INST_CLS_JMP || cls == INST_CLS_JMP32) &&
	       i.opcode != INST_OP_CALL && i.opcode != INST_OP_EXIT &&
	       i.opcode != INST_OP_JA;
}
bool is_atomic(const ebpf_inst &i)
{
	return (i.opcode & INST_CLS_MASK) == INST_CLS_STX &&
	       (i.opcode & INST_MODE_MASK) == (INST_XADD << 5);
}
Uniformity join_uniformity(Uniformity a, Uniformity b)
{
	if (a == Uniformity::UNKNOWN)
		return b;
	return (b == Uniformity::UNKNOWN || a == b) ? a : Uniformity::VARYING;
}
void clear_reg(UniformityState &s, uint8_t r)
{
	s.regs[r] = Uniformity::UNKNOWN;
	s.pointers[r] = {};
	s.map_fds[r].reset();
}
void write_stack_slot(UniformityState &s, int32_t off, size_t width,
		      Uniformity val)
{
	const int64_t end = static_cast<int64_t>(off) + width;
	for (auto it = s.stack_pointer_slots.begin();
	     it != s.stack_pointer_slots.end();) {
		const int64_t slot = it->first;
		it = (slot < end && off < slot + 8) ?
			     s.stack_pointer_slots.erase(it) :
			     std::next(it);
	}
	if (in_stack_bounds(off, width))
		std::fill_n(s.stack_bytes.begin() +
				    static_cast<ptrdiff_t>(stack_idx(off)),
			    width, val);
}
void invalidate_stack(UniformityState &s)
{
	s.stack_pointer_slots.clear();
	s.stack_bytes.fill(Uniformity::VARYING);
}
std::optional<int32_t> resolved_stack_offset(const PointerProvenance &p,
					     int16_t insn_off, size_t w)
{
	if (p.region != PtrRegion::STACK || !p.constant_offset ||
	    p.offset_uniformity != Uniformity::UNIFORM)
		return std::nullopt;
	const auto off = add_offset(*p.constant_offset, insn_off);
	return off && in_stack_bounds(*off, w) ? off : std::nullopt;
}
PointerProvenance join_pointer(const PointerProvenance &a,
			       const PointerProvenance &b)
{
	if (a.region == PtrRegion::NONE)
		return b;
	if (b.region == PtrRegion::NONE)
		return a;
	PointerProvenance r{
		a.region == b.region ? a.region : PtrRegion::UNKNOWN,
		std::nullopt,
		join_uniformity(a.offset_uniformity, b.offset_uniformity),
		join_uniformity(a.pointee_uniformity, b.pointee_uniformity),
		a.may_target_shared_map || b.may_target_shared_map,
	};
	if (a.constant_offset && a.constant_offset == b.constant_offset &&
	    r.offset_uniformity != Uniformity::VARYING)
		r.constant_offset = a.constant_offset;
	else if (a.constant_offset != b.constant_offset)
		r.offset_uniformity = Uniformity::VARYING;
	return r;
}
bool merge_state(UniformityState &dst, const UniformityState &src)
{
	bool changed = false;
	auto update = [&](auto &cur, auto next) {
		if (cur != next) {
			cur = std::move(next);
			changed = true;
		}
	};
	for (size_t i = 0; i < dst.regs.size(); ++i) {
		update(dst.regs[i], join_uniformity(dst.regs[i], src.regs[i]));
		update(dst.pointers[i],
		       join_pointer(dst.pointers[i], src.pointers[i]));
		if (dst.map_fds[i] != src.map_fds[i] && dst.map_fds[i]) {
			dst.map_fds[i].reset();
			changed = true;
		}
	}
	for (size_t i = 0; i < dst.stack_bytes.size(); ++i)
		update(dst.stack_bytes[i],
		       join_uniformity(dst.stack_bytes[i], src.stack_bytes[i]));
	for (auto it = dst.stack_pointer_slots.begin();
	     it != dst.stack_pointer_slots.end();) {
		auto sit = src.stack_pointer_slots.find(it->first);
		auto joined = sit == src.stack_pointer_slots.end() ?
				      PointerProvenance{} :
				      join_pointer(it->second, sit->second);
		if (joined.region == PtrRegion::NONE) {
			it = dst.stack_pointer_slots.erase(it);
			changed = true;
		} else {
			update(it->second, joined);
			++it;
		}
	}
	return changed;
}
Uniformity query_stack_uniformity(const UniformityState &s, int32_t start,
				  size_t width)
{
	if (!in_stack_bounds(start, width))
		return Uniformity::UNKNOWN;
	Uniformity r = Uniformity::UNIFORM;
	for (size_t i = 0; i < width; ++i)
		r = join_uniformity(r, s.stack_bytes[stack_idx(start) + i]);
	return r;
}
Uniformity query_pointer_uniformity(const UniformityState &s, uint8_t reg,
				    size_t width)
{
	if (reg >= s.pointers.size())
		return Uniformity::UNKNOWN;
	const auto &p = s.pointers[reg];
	if (p.region == PtrRegion::NONE)
		return s.regs[reg];
	if (p.offset_uniformity == Uniformity::VARYING)
		return Uniformity::VARYING;
	if (p.region == PtrRegion::STACK)
		return p.constant_offset ?
			       query_stack_uniformity(s, *p.constant_offset,
						      width) :
			       Uniformity::UNKNOWN;
	return p.region == PtrRegion::UNKNOWN ? Uniformity::UNKNOWN :
						s.regs[reg];
}
Uniformity query_map_arg_uniformity(
	const UniformityState &s, const std::vector<BpftimeMapDescriptor> &maps,
	std::optional<int32_t> map_fd, uint8_t reg, bool use_value_size = false)
{
	size_t width = 0;
	if (map_fd)
		if (const auto *m = find_map(maps, *map_fd))
			width = use_value_size ? m->value_size : m->key_size;
	if (width == 0) {
		// Fall back to the contiguous initialized run rooted at a stack
		// pointer.
		const auto &p = s.pointers[reg];
		if (reg < s.pointers.size() && p.region == PtrRegion::STACK &&
		    p.offset_uniformity == Uniformity::UNIFORM &&
		    p.constant_offset)
			for (int32_t off = *p.constant_offset;
			     in_stack_bounds(off, 1) &&
			     s.stack_bytes[stack_idx(off)] !=
				     Uniformity::UNKNOWN;
			     ++off)
				++width;
		width = std::max<size_t>(1, width);
	}
	return query_pointer_uniformity(s, reg, width);
}
UniformityState transfer(const ebpf_inst *insns, size_t count, size_t pc,
			 const UniformityState &in,
			 const std::vector<BpftimeMapDescriptor> &maps)
{
	UniformityState out = in;
	if (pc >= count || is_lddw_continuation(insns, pc))
		return out;
	const auto &insn = insns[pc];
	const uint8_t cls = insn.opcode & INST_CLS_MASK, dst = insn.dst,
		      src = insn.src;
	if (insn.opcode == INST_OP_LDDW_IMM) {
		clear_reg(out, dst);
		out.regs[dst] = Uniformity::UNIFORM;
		if (src == 1)
			out.map_fds[dst] = insn.imm;
		return out;
	}
	if (cls == INST_CLS_ALU || cls == INST_CLS_ALU64) {
		const uint8_t op = insn.opcode & INST_ALU_OP_MASK;
		const bool is_reg = (insn.opcode & INST_SRC_REG) != 0;
		if (op == INST_ALU_OP_MOV) {
			if (!is_reg) {
				clear_reg(out, dst);
				out.regs[dst] = Uniformity::UNIFORM;
			} else {
				out.regs[dst] = in.regs[src];
				out.pointers[dst] = in.pointers[src];
				out.map_fds[dst] = in.map_fds[src];
			}
			return out;
		}
		out.map_fds[dst].reset();
		const bool ptr_arith =
			(op == INST_ALU_OP_ADD || op == INST_ALU_OP_SUB) &&
			in.pointers[dst].region != PtrRegion::NONE;
		out.pointers[dst] =
			ptr_arith ? in.pointers[dst] : PointerProvenance{};
		auto &p = out.pointers[dst];
		if (is_reg) {
			out.regs[dst] =
				join_uniformity(in.regs[dst], in.regs[src]);
			if (ptr_arith) {
				p.constant_offset.reset();
				p.offset_uniformity = join_uniformity(
					p.offset_uniformity, in.regs[src]);
				out.regs[dst] = p.offset_uniformity;
			}
		} else if (ptr_arith && p.constant_offset) {
			p.constant_offset =
				add_offset(*p.constant_offset,
					   op == INST_ALU_OP_SUB ?
						   -int64_t{ insn.imm } :
						   int64_t{ insn.imm });
		}
		return out;
	}
	if (cls == INST_CLS_ST || cls == INST_CLS_STX) {
		const size_t w = access_width(insn.opcode);
		const bool stx = cls == INST_CLS_STX, atomic = is_atomic(insn);
		const auto &base = in.pointers[dst];
		if (auto off = resolved_stack_offset(base, insn.offset, w)) {
			const Uniformity val =
				!stx ? Uniformity::UNIFORM :
				       (atomic ? Uniformity::VARYING :
						 in.regs[src]);
			write_stack_slot(out, *off, w, val);
			if (stx && !atomic && w == 8 &&
			    in.pointers[src].region != PtrRegion::NONE)
				out.stack_pointer_slots[*off] =
					in.pointers[src];
		} else if (base.region == PtrRegion::STACK ||
			   base.region == PtrRegion::UNKNOWN)
			invalidate_stack(out);
		if (atomic) {
			const uint8_t target =
				insn.imm == ATOMIC_CMPXCHG ? 0 : src;
			if (insn.imm == ATOMIC_CMPXCHG ||
			    (insn.imm & ATOMIC_FETCH) != 0) {
				clear_reg(out, target);
				out.regs[target] = Uniformity::VARYING;
			}
		}
		return out;
	}
	if (cls == INST_CLS_LDX) {
		const size_t w = access_width(insn.opcode);
		const auto &base = in.pointers[src];
		clear_reg(out, dst);
		out.regs[dst] = Uniformity::VARYING;
		if (base.region == PtrRegion::STACK &&
		    base.offset_uniformity != Uniformity::VARYING) {
			auto off = base.constant_offset ?
					   add_offset(*base.constant_offset,
						      insn.offset) :
					   std::nullopt;
			out.regs[dst] =
				off ? query_stack_uniformity(in, *off, w) :
				      Uniformity::UNKNOWN;
			if (off && w == 8)
				if (auto it = in.stack_pointer_slots.find(*off);
				    it != in.stack_pointer_slots.end())
					out.pointers[dst] = it->second;
		} else if (base.region == PtrRegion::MAP_VALUE &&
			   base.offset_uniformity == Uniformity::UNIFORM &&
			   base.pointee_uniformity != Uniformity::UNKNOWN)
			out.regs[dst] = base.pointee_uniformity;
		return out;
	}
	if (insn.opcode == INST_OP_CALL) {
		const GpuHelper *h = find_helper(insn.imm);
		if (!h)
			return out;
		const Uniformity ret_u =
			h->behavior == Behavior::MAP_LOOKUP ?
				query_map_arg_uniformity(in, maps,
							 in.map_fds[1], 2) :
				(h->return_uniformity ==
						 HelperUniformity::VARYING ?
					 Uniformity::VARYING :
					 Uniformity::UNIFORM);
		for (uint8_t r = 0; r <= 5; ++r)
			clear_reg(out, r);
		out.regs[0] = ret_u;
		if (h->behavior == Behavior::MAP_LOOKUP) {
			const auto *mp =
				in.map_fds[1] ? find_map(maps, *in.map_fds[1]) :
						nullptr;
			const bool per_thread =
				!mp || is_per_thread_gpu_map_type(mp->type);
			out.pointers[0] = {
				PtrRegion::MAP_VALUE, 0,
				per_thread ? Uniformity::VARYING :
					     Uniformity::UNIFORM,
				per_thread ? Uniformity::VARYING : ret_u,
				!mp || !is_per_thread_gpu_map_type(mp->type)
			};
		}
		for (size_t i = 0; i < h->out_args.size(); ++i) {
			if (h->out_args[i] != ArgSemantics::PTR_TO_U64_OUT)
				continue;
			const auto &p = in.pointers[i + 1];
			if (p.region != PtrRegion::STACK &&
			    p.region != PtrRegion::UNKNOWN)
				continue;
			if (!p.constant_offset ||
			    p.offset_uniformity != Uniformity::UNIFORM)
				invalidate_stack(out);
			else
				write_stack_slot(
					out, *p.constant_offset, 8,
					h->return_uniformity ==
							HelperUniformity::VARYING ?
						Uniformity::VARYING :
						Uniformity::UNIFORM);
		}
	}
	return out;
}
// Worklist fixpoint over the intra-procedural CFG (the entry rejects null/empty
// streams).
struct Analysis {
	std::vector<UniformityState> states;
	std::vector<bool> reachable;
};
Analysis analyze_uniformity(const ebpf_inst *insns, size_t count,
			    const std::vector<BpftimeMapDescriptor> &maps)
{
	Analysis res;
	res.states.resize(count);
	res.reachable.resize(count, false);
	std::vector<bool> queued(count, false);
	std::deque<size_t> worklist{ 0 };
	res.states[0].regs[10] = Uniformity::UNIFORM;
	res.states[0].pointers[10] = { PtrRegion::STACK, 0, Uniformity::UNIFORM,
				       Uniformity::UNKNOWN, false };
	res.reachable[0] = queued[0] = true;
	while (!worklist.empty()) {
		const size_t pc = worklist.front();
		worklist.pop_front();
		queued[pc] = false;
		if (!res.reachable[pc] || is_lddw_continuation(insns, pc))
			continue;
		const UniformityState out =
			transfer(insns, count, pc, res.states[pc], maps);
		auto visit = [&](size_t succ) {
			bool changed = !res.reachable[succ];
			if (changed) {
				res.states[succ] = out;
				res.reachable[succ] = true;
			} else
				changed = merge_state(res.states[succ], out);
			if (changed && !queued[succ]) {
				queued[succ] = true;
				worklist.push_back(succ);
			}
		};
		auto visit_jump = [&](int16_t off) {
			const int64_t t = static_cast<int64_t>(pc) + 1 + off;
			if (t >= 0 && t < static_cast<int64_t>(count))
				visit(static_cast<size_t>(t));
		};
		const auto &insn = insns[pc];
		if (insn.opcode == INST_OP_LDDW_IMM) {
			if (pc + 2 < count)
				visit(pc + 2);
		} else if (insn.opcode == INST_OP_JA) {
			visit_jump(insn.offset);
		} else if (insn.opcode != INST_OP_EXIT) {
			if (pc + 1 < count)
				visit(pc + 1);
			if (is_conditional_jump(insn))
				visit_jump(insn.offset);
		}
	}
	return res;
}
// ---- SIMT safety rules: empty result means every rule passed ----
bool is_uniform_operand(const UniformityState &s, uint8_t reg,
			bool allow_const_stack)
{
	if (s.regs[reg] != Uniformity::UNIFORM)
		return false;
	const auto &p = s.pointers[reg];
	if (p.region == PtrRegion::NONE)
		return true;
	if (p.region == PtrRegion::UNKNOWN ||
	    p.offset_uniformity != Uniformity::UNIFORM)
		return false;
	return p.region != PtrRegion::STACK ||
	       (allow_const_stack && p.constant_offset.has_value());
}
std::string check_simt_safety(const ebpf_inst *insns, size_t count,
			      const Analysis &u,
			      const std::vector<BpftimeMapDescriptor> &maps)
{
	constexpr const char *BRANCH = "Warp-Uniform Branch Conditions";
	constexpr const char *PROHIBITED = "Prohibited Helpers",
			     *ATOMIC = "Atomic Operations on Uniform Addresses";
	constexpr const char *MAP_KEY = "Map Helper Key Uniformity",
			     *MAP_VALUE = "Shared Map Value Uniformity";
	constexpr const char *HOST_BRIDGE = "Host Bridge Payload Uniformity";
	std::ostringstream out;
	auto fail = [&](size_t pc, const char *check, const std::string &msg) {
		out << check << " at instruction " << pc << ": " << msg << '\n';
	};
	for (size_t pc = 0; pc < count; ++pc) {
		if (is_lddw_continuation(insns, pc) || !u.reachable[pc])
			continue;
		const auto &insn = insns[pc];
		const auto &st = u.states[pc];
		if (is_conditional_jump(insn) &&
		    (st.regs[insn.dst] != Uniformity::UNIFORM ||
		     ((insn.opcode & INST_SRC_REG) != 0 &&
		      st.regs[insn.src] != Uniformity::UNIFORM)))
			fail(pc, BRANCH, "branch predicate is lane-varying");
		if (is_atomic(insn) && !is_uniform_operand(st, insn.dst, true))
			fail(pc, ATOMIC,
			     "atomic target address is not warp-uniform");
		if ((insn.opcode & INST_CLS_MASK) == INST_CLS_STX &&
		    !is_atomic(insn) &&
		    st.pointers[insn.dst].may_target_shared_map &&
		    st.regs[insn.src] != Uniformity::UNIFORM)
			fail(pc, MAP_VALUE,
			     "shared map store value is lane-varying");
		if (insn.opcode != INST_OP_CALL)
			continue;
		const GpuHelper *h = find_helper(insn.imm);
		if (!h)
			continue;
		for (size_t i = 0; i < h->out_args.size(); ++i)
			if (h->out_args[i] == ArgSemantics::PTR_TO_U64_OUT &&
			    st.pointers[i + 1].may_target_shared_map &&
			    h->return_uniformity == HelperUniformity::VARYING)
				fail(pc, MAP_VALUE,
				     "shared map helper output is lane-varying");
		if (h->effect == EffectClass::PROHIBITED)
			fail(pc, PROHIBITED,
			     std::string("helper ") + h->name +
				     " is prohibited in SIMT mode");
		const auto b = h->behavior;
		if ((b == Behavior::MAP_LOOKUP || b == Behavior::MAP_UPDATE ||
		     b == Behavior::MAP_DELETE) &&
		    query_map_arg_uniformity(st, maps, st.map_fds[1], 2) !=
			    Uniformity::UNIFORM)
			fail(pc, MAP_KEY, "map key bytes are lane-varying");
		if (b == Behavior::MAP_UPDATE) {
			if (!is_uniform_operand(st, 4, false))
				fail(pc, MAP_KEY,
				     "map update flags are lane-varying");
			const auto *smp =
				st.map_fds[1] ? find_map(maps, *st.map_fds[1]) :
						nullptr;
			const bool shared =
				!st.map_fds[1] || !smp ||
				!is_per_thread_gpu_map_type(smp->type);
			if (shared && query_map_arg_uniformity(
					      st, maps, st.map_fds[1], 3,
					      true) != Uniformity::UNIFORM)
				fail(pc, MAP_VALUE,
				     "shared map update value is lane-varying");
		}
		if (insn.imm == 6 &&
		    (query_map_arg_uniformity(st, maps, std::nullopt, 1) !=
			     Uniformity::UNIFORM ||
		     !is_uniform_operand(st, 2, false) ||
		     !is_uniform_operand(st, 3, false) ||
		     !is_uniform_operand(st, 4, false) ||
		     !is_uniform_operand(st, 5, false)))
			fail(pc, HOST_BRIDGE,
			     "trace_printk payload is lane-varying");
	}
	return out.str();
}
// ---- PREVAIL shadow run for the generic eBPF safety checks ----
ebpf_verifier_options_t gpu_verifier_options = [] {
	ebpf_verifier_options_t o{};
	o.check_termination = o.assume_assertions = o.print_failures = true;
	o.no_simplify = o.print_line_info = true;
	return o;
}();
bool has_outparams(int32_t id)
{
	const auto *h = find_helper(id);
	return h &&
	       std::any_of(h->out_args.begin(), h->out_args.end(), [](auto s) {
		       return s == ArgSemantics::PTR_TO_U64_OUT;
	       });
}
void model_prevail_outparams(InstructionSeq &instructions)
{
	for (auto &labeled : instructions) {
		auto *call = std::get_if<Call>(&std::get<1>(labeled));
		const auto *h = call ? find_helper(call->func) : nullptr;
		if (!h)
			continue;
		for (size_t i = 0; i < h->out_args.size(); ++i)
			if (h->out_args[i] == ArgSemantics::PTR_TO_U64_OUT)
				call->pairs.push_back(
					{ ArgPair::Kind::PTR_TO_WRITABLE_MEM,
					  Reg{ static_cast<uint8_t>(i + 1) },
					  Reg{ 0 }, false });
	}
}
// PREVAIL's atomic model (a no-op LockAdd) does not fit a GPU stack slot, so
// every atomic is lowered to same-width ordinary memory ops whose address and
// width still exercise its generic checks. The uniformity analysis runs on the
// original insns, so no SIMT rule is weakened.
std::vector<ebpf_inst> build_prevail_shadow_program(const ebpf_inst *insns,
						    size_t count)
{
	std::vector<size_t> entry(count + 1, 0);
	bool changed = false;
	for (size_t pc = 0; pc < count; ++pc) {
		const ebpf_inst &i = insns[pc];
		const bool out_call =
			i.opcode == INST_OP_CALL && has_outparams(i.imm);
		const bool expand_atomic =
			is_atomic(i) &&
			((i.imm & ATOMIC_FETCH) || i.imm == ATOMIC_CMPXCHG);
		// A no-fetch atomic is rewritten one-for-one, so an unchanged
		// instruction count does not mean the stream passes through.
		changed |= out_call || is_atomic(i);
		entry[pc + 1] = entry[pc] + 1 + (out_call || expand_atomic);
	}
	if (!changed)
		return std::vector<ebpf_inst>(insns, insns + count);
	std::vector<ebpf_inst> shadow;
	shadow.reserve(entry.back());
	for (size_t pc = 0; pc < count; ++pc) {
		const ebpf_inst &orig = insns[pc];
		if (orig.opcode == INST_OP_CALL && has_outparams(orig.imm))
			// The helper overwrites R0, which carries the out
			// width.
			shadow.push_back({ INST_CLS_ALU64 | INST_SRC_IMM |
						   INST_ALU_OP_MOV,
					   0, 0, 0, sizeof(uint64_t) });
		if (is_atomic(orig)) {
			const uint8_t width = orig.opcode & INST_SIZE_MASK;
			const auto stx = (uint8_t)(INST_CLS_STX | width |
						   (INST_MEM << 5));
			const auto ldx = (uint8_t)(INST_CLS_LDX | width |
						   (INST_MEM << 5));
			if (orig.imm == ATOMIC_CMPXCHG) {
				// R0 takes the old value, then Rsrc is stored.
				shadow.push_back(
					{ ldx, 0, orig.dst, orig.offset, 0 });
				shadow.push_back({ stx, orig.dst, orig.src,
						   orig.offset, 0 });
			} else {
				shadow.push_back({ stx, orig.dst, orig.src,
						   orig.offset, 0 });
				// A fetch returns the old value in Rsrc.
				if (orig.imm & ATOMIC_FETCH)
					shadow.push_back({ ldx, orig.src,
							   orig.dst,
							   orig.offset, 0 });
			}
			continue;
		}
		ebpf_inst insn = orig;
		if (insn.opcode == INST_OP_JA || is_conditional_jump(insn)) {
			const int64_t target =
				static_cast<int64_t>(pc) + 1 + insn.offset;
			if (target < 0 || target > static_cast<int64_t>(count))
				throw std::runtime_error(
					"Invalid jump target while building PREVAIL shadow program");
			const int64_t off =
				static_cast<int64_t>(
					entry[static_cast<size_t>(target)]) -
				static_cast<int64_t>(entry[pc + 1]);
			if (off < std::numeric_limits<int16_t>::min() ||
			    off > std::numeric_limits<int16_t>::max())
				throw std::runtime_error(
					"PREVAIL shadow jump offset overflow");
			insn.offset = static_cast<int16_t>(off);
		}
		shadow.push_back(insn);
	}
	return shadow;
}
std::optional<std::string>
run_prevail(const ebpf_inst *insns, size_t count,
	    const std::string &section_name,
	    const std::vector<BpftimeMapDescriptor> &maps)
{
	ebpf_verifier_stats_t stats{};
	try {
		std::vector<EbpfMapDescriptor> pmaps;
		pmaps.reserve(maps.size());
		for (const auto &m : maps) {
			if (m.type == GPU_MAP_DESCRIPTOR_DISABLED)
				continue;
			pmaps.push_back({ m.original_fd, m.type, m.key_size,
					  m.value_size, m.max_entries,
					  m.inner_map_fd });
		}
		raw_program program{
			"BPFTIME_GPU_VERIFIER",
			section_name,
			build_prevail_shadow_program(insns, count),
			{ &gpu_platform_spec, std::move(pmaps),
			  gpu_platform_spec.get_program_type(section_name,
							     "") },
		};
		std::vector<std::vector<std::string>> notes;
		auto unmarshaled = unmarshal(program, notes);
		if (auto *err = std::get_if<std::string>(&unmarshaled))
			return *err;
		auto seq = std::get<InstructionSeq>(std::move(unmarshaled));
		model_prevail_outparams(seq);
		std::ostringstream msg;
		if (!ebpf_verify_program(msg, seq, program.info,
					 &gpu_verifier_options, &stats))
			return msg.str();
	} catch (const std::exception &ex) {
		return ex.what();
	} catch (...) {
		return "unknown PREVAIL exception";
	}
	return std::nullopt;
}
} // namespace

std::optional<std::string>
verify_gpu_program(const void *raw_instructions, size_t num_instructions,
		   const std::string &section_name,
		   const std::vector<BpftimeMapDescriptor> &maps)
{
	static_assert(sizeof(ebpf_inst) == sizeof(uint64_t));
	static_assert(std::is_trivially_copyable_v<ebpf_inst>);
	try {
		if (num_instructions == 0)
			return "empty instruction stream";
		if (!raw_instructions)
			return "null instruction stream";
		std::vector<ebpf_inst> insns(num_instructions);
		std::memcpy(insns.data(), raw_instructions,
			    num_instructions * sizeof(ebpf_inst));
		for (const auto &m : maps)
			if (m.type != GPU_MAP_DESCRIPTOR_DISABLED &&
			    is_gpu_map_type(m.type) &&
			    !try_get_gpu_map_type(m.type))
				return "unsupported GPU map type " +
				       std::to_string(m.type);
		if (auto err = run_prevail(insns.data(), insns.size(),
					   section_name, maps))
			return err;
		const auto uniformity =
			analyze_uniformity(insns.data(), insns.size(), maps);
		if (auto err = check_simt_safety(insns.data(), insns.size(),
						 uniformity, maps);
		    !err.empty())
			return err;
	} catch (const std::exception &ex) {
		return "GPU verifier exception: " + std::string(ex.what());
	} catch (...) {
		return "unknown GPU verifier exception";
	}
	return std::nullopt;
}
} // namespace bpftime::verifier::gpu
