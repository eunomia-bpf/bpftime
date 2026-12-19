#include <bpftime-verifier.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <ebpf_vm_isa.hpp>
#include <gpu_verifier.hpp>
#include <optional>
#include <string>
#include <vector>
using namespace bpftime;
using namespace bpftime::verifier;
using namespace bpftime::verifier::gpu;
namespace
{
using Prog = std::vector<ebpf_inst>;
using Maps = std::vector<BpftimeMapDescriptor>;
constexpr ebpf_inst I(uint8_t op, uint8_t d = 0, uint8_t s = 0, int16_t o = 0,
		      int32_t v = 0)
{
	return { op, d, s, o, v };
}
constexpr ebpf_inst alu(uint8_t op, uint8_t sf, uint8_t d, uint8_t s, int32_t v)
{
	return I(INST_CLS_ALU64 | sf | op, d, s, 0, v);
}
constexpr ebpf_inst movi(uint8_t d, int32_t v)
{
	return alu(INST_ALU_OP_MOV, INST_SRC_IMM, d, 0, v);
}
constexpr ebpf_inst movr(uint8_t d, uint8_t s)
{
	return alu(INST_ALU_OP_MOV, INST_SRC_REG, d, s, 0);
}
constexpr ebpf_inst addi(uint8_t d, int32_t v)
{
	return alu(INST_ALU_OP_ADD, INST_SRC_IMM, d, 0, v);
}
constexpr ebpf_inst call(int32_t id)
{
	return I(INST_OP_CALL, 0, 0, 0, id);
}
constexpr ebpf_inst stdw(uint8_t d, int16_t o, int32_t v)
{
	return I(INST_CLS_ST | INST_SIZE_DW | (INST_MEM << 5), d, 0, o, v);
}
constexpr ebpf_inst atomic(uint8_t d, uint8_t s, int32_t op, int16_t off = -8)
{
	return I(INST_CLS_STX | INST_SIZE_DW | (INST_XADD << 5), d, s, off, op);
}
constexpr ebpf_inst jeqi(uint8_t d, int32_t v, int16_t o)
{
	return I(INST_CLS_JMP | INST_SRC_IMM | 0x10, d, 0, o, v);
}
constexpr ebpf_inst ldxdw(uint8_t d, uint8_t s, int16_t o)
{
	return I(INST_CLS_LDX | INST_SIZE_DW | (INST_MEM << 5), d, s, o);
}
constexpr ebpf_inst exit_op()
{
	return I(INST_OP_EXIT);
}
Prog out3(std::initializer_list<ebpf_inst> t) // Three 8-byte out slots for
					      // block/thread index helpers.
{
	Prog h{ movr(1, 10),  addi(1, -8), movr(2, 10),
		addi(2, -16), movr(3, 10), addi(3, -24) };
	h.insert(h.end(), t.begin(), t.end());
	return h;
}
Prog map_lookup(int32_t fd, std::initializer_list<ebpf_inst> t)
{
	Prog h{ I(INST_OP_LDDW_IMM, 1, 1, 0, fd),
		{},
		stdw(10, -8, 0),
		movr(2, 10),
		addi(2, -8),
		call(1) };
	h.insert(h.end(), t.begin(), t.end());
	return h;
}
BpftimeMapDescriptor gpu_map(int fd, uint32_t type)
{
	return { fd, type, 4, 8, 16, static_cast<unsigned int>(-1) };
}
void check(const Prog &p, bool pass, const char *needle = nullptr,
	   const Maps &m = {}, const std::string &s = "cuda__integration")
{
	const auto r = verify_gpu_program(p.data(), p.size(), s, m);
	INFO(r.value_or(""));
	REQUIRE(static_cast<bool>(r) == !pass);
	if (r)
		REQUIRE_FALSE(r->empty());
	if (needle)
		REQUIRE(r->find(needle) != std::string::npos);
}
constexpr const char *BRANCH = "Warp-Uniform Branch Conditions";
} // namespace

TEST_CASE(
	"GPU SIMT verifier enforces uniform, divergent and ABI-breaking programs",
	"[gpu][simt]")
{
	const Maps shared{ gpu_map(1, 1501) };
	for (const Prog &ok : std::vector<Prog>{
		     { movi(0, 0), exit_op() },
		     { movi(0, 1), jeqi(0, 1, 1), movi(0, 0), exit_op() },
		     out3({ call(503), jeqi(0, 0, 1), movi(0, 0), exit_op() }),
		     { call(510), jeqi(0, 0, 1), movi(0, 0), exit_op() },
		     out3({ call(503), movr(1, 10), addi(1, -8), ldxdw(0, 1, 0),
			    exit_op() }),
		     out3({ I(INST_OP_JA, 0, 0, 1), call(503), call(503),
			    exit_op() }) })
		check(ok, true);
	// Atomics on an initialized uniform stack slot cover lock-add,
	// fetch-add, a no-fetch bitwise op and cmpxchg; PREVAIL only models
	// lock-add, so the shadow builder lowers the other three without
	// weakening a SIMT rule.
	for (const Prog &a : std::vector<Prog>{
		     { stdw(10, -8, 0), movi(1, 7), atomic(10, 1, 0),
		       movi(0, 0), exit_op() },
		     { stdw(10, -8, 0), movi(1, 7), atomic(10, 1, 1),
		       movi(0, 0), exit_op() },
		     { stdw(10, -8, 0), movi(1, 7), atomic(10, 1, 0x50),
		       movi(0, 0), exit_op() },
		     { stdw(10, -8, 0), movi(0, 1), movi(1, 7),
		       atomic(10, 1, 0xf1), movi(0, 0), exit_op() } })
		check(a, true);
	// A fetch through a per-thread map value cannot pass: the dereferenced
	// map-value address is lane-varying on the SIMT/atomic rules.
	check(map_lookup(2, { movi(1, 7), atomic(0, 1, 1, 0), movi(0, 0),
			      exit_op() }),
	      false, nullptr, { gpu_map(2, 1502) });
	for (int32_t id : { 509, 511 }) // Lane-varying helper ids feeding a
					// branch.
		check({ call(id), jeqi(0, 0, 1), movi(0, 1), exit_op() }, false,
		      BRANCH);
	check(out3({ call(505), jeqi(0, 0, 1), movi(0, 1), exit_op() }), false,
	      BRANCH);
	for (int32_t h : { 1, 2, 3 }) // Lane-varying key/flags into every map
				      // helper.
		check({ call(511), movr(2, 0), movi(4, 0), call(h), exit_op() },
		      false);
	// Section-level ABI failures are reported before any SIMT dataflow
	// rule.
	check({ movi(0, 0), exit_op() }, false, "unsupported GPU map type",
	      { gpu_map(1, 1505) }, "cuda__unknown_map");
	check({ ldxdw(0, 1, 0), exit_op() }, false, nullptr, {},
	      "cuda__no_context");
	const struct Named {
		Prog p;
		const char *needle;
		Maps m;
	} named[] = {
		// Lane id (511) feeds a stack address then a branch: the
		// stack-derived value stays varying.
		{ { stdw(10, -8, 0), call(511), movr(4, 0),
		    alu(INST_ALU_OP_AND, INST_SRC_IMM, 4, 0, 7), movr(1, 10),
		    addi(1, -15), alu(INST_ALU_OP_ADD, INST_SRC_REG, 1, 4, 0),
		    movr(2, 10), addi(2, -24), movr(3, 10), addi(3, -32),
		    call(505), ldxdw(0, 10, -8), jeqi(0, 0, 1), movi(0, 0),
		    exit_op() },
		  BRANCH,
		  {} },
		{ map_lookup(1, { jeqi(0, 0, 6), movr(1, 0), movr(2, 10),
				  addi(2, -16), movr(3, 10), addi(3, -24),
				  call(505), movi(0, 0), exit_op() }),
		  "Shared Map Value Uniformity", shared },
		{ { call(506), exit_op() }, "Prohibited Helpers", {} },
		{ { call(511), movr(3, 0), stdw(10, -8, 0), movr(1, 10),
		    addi(1, -8), movi(2, 8), movi(4, 0), movi(5, 0), call(6),
		    exit_op() },
		  "Host Bridge Payload Uniformity",
		  {} },
	};
	for (const auto &c : named)
		check(c.p, false, c.needle, c.m);
	// Rejections whose exact rule string is covered by the named cases
	// above.
	for (const Prog &p : std::vector<Prog>{
		     { stdw(10, -8, 0), movr(1, 10), addi(1, -8), call(501),
		       exit_op() },
		     { stdw(10, -8, 0), movr(2, 10), addi(2, -8), movr(3, 2),
		       movi(4, 10), call(2), exit_op() },
		     out3({ call(505), movr(1, 10), addi(1, -8), ldxdw(0, 1, 0),
			    jeqi(0, 0, 1), movi(0, 1), exit_op() }),
		     out3({ call(505), ldxdw(4, 10, -8), movr(6, 10),
			    alu(INST_ALU_OP_ADD, INST_SRC_REG, 6, 4, 0),
			    ldxdw(5, 6, -8), movi(0, 0), exit_op() }),
		     { movi(1, 0), ldxdw(0, 1, 0), exit_op() } })
		check(p, false, nullptr, shared);
}

TEST_CASE("GPU verifier integrates PREVAIL and honors helper overrides",
	  "[gpu][integration]")
{
	const ebpf_inst sentinel{};
	REQUIRE(verify_gpu_program(&sentinel, 0, "cuda__empty") ==
		"empty instruction stream");
	const Prog bad{ movi(1, 0), movi(2, 0), movi(3, 0), call(505),
			exit_op() };
	const auto bad_out = verify_gpu_program(bad.data(), bad.size(),
						"cuda__integration", {});
	REQUIRE(bad_out); // Modelled out-param width: fails on pointer type,
			  // not an optional-access crash.
	REQUIRE(bad_out->find("r1.type in {stack, packet, shared}") !=
		std::string::npos);
	REQUIRE(bad_out->find("bad optional access") == std::string::npos);
	set_available_helpers({ 7 });
	REQUIRE(verify_gpu_program(Prog{ call(7), exit_op() }.data(), 2,
				   "cuda__cpu_helper", {}));
	set_available_helpers({ 1 });
	set_non_kernel_helpers(
		{ { 1,
		    { "ambient_override", EBPF_RETURN_TYPE_INTEGER, {} } } });
	REQUIRE(verify_gpu_program(Prog{ call(1), exit_op() }.data(), 2,
				   "cuda__prototype", {}));
	set_available_helpers({});
	set_non_kernel_helpers({});
}
