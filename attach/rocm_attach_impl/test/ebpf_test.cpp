// SPDX-License-Identifier: MIT
#include "rocm_attach_impl.hpp"
#include "rocm_ebpf_compiler.hpp"
#include <llvm/IR/Verifier.h>
#include <llvm/IR/Instructions.h>
#include <spdlog/spdlog.h>
#include <cstdio>
#include <cerrno>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(x)                                                               \
	do {                                                                   \
		if (!(x)) {                                                    \
			std::fprintf(stderr, "check failed at %d: %s\n",       \
				     __LINE__, #x);                            \
			return 1;                                              \
		}                                                              \
	} while (false)
using namespace bpftime::attach;
int main()
{
	spdlog::set_level(spdlog::level::off);
	CHECK(!has_rocm_probes());
	rocm_attach_impl backend;
	rocm_attach_data data;
	data.func_name = "kernel";
	data.instructions = { { EBPF_OP_STW, 10, 0, -8, 0x6968 },
			      { EBPF_OP_MOV64_REG, 1, 10, 0, 0 },
			      { EBPF_OP_ADD64_IMM, 1, 0, 0, -8 },
			      { EBPF_OP_CALL, 0, 0, 0, 506 },
			      { EBPF_OP_MOV64_IMM, 0, 0, 0, 0 },
			      { EBPF_OP_EXIT, 0, 0, 0, 0 } };
	const auto simple = data;
	// Before the parent attaches any ROCm probe, a forked child can still claim and use ROCm.
	const pid_t pre_pid = fork();
	CHECK(pre_pid >= 0);
	if (pre_pid == 0) {
		alarm(2);
		const int child_id = backend.attach(simple);
		const bool ok = child_id > 0 && has_rocm_probes() &&
				backend.detach_by_id(child_id) == 0;
		_exit(ok ? 0 : 1);
	}
	int pre_status = 0;
	CHECK(waitpid(pre_pid, &pre_status, 0) == pre_pid);
	CHECK(WIFEXITED(pre_status) && WEXITSTATUS(pre_status) == 0);
	const int entry = backend.attach(data);
	CHECK(entry > 0);
	data.is_ret_probe = true;
	const int exit = backend.attach(data);
	CHECK(exit > entry);
	CHECK(has_rocm_probes());
	auto snapshot = snapshot_rocm_probes();
	CHECK(snapshot.probes.size() == 2);
	CHECK(!snapshot.probes[0]->at_return && snapshot.probes[1]->at_return);
	llvm::LLVMContext context;
	auto module = create_rocm_module(snapshot, context);
	if (!module) {
		std::fprintf(stderr, "%s\n",
			     llvm::toString(module.takeError()).c_str());
		return 1;
	}
	CHECK(!llvm::verifyModule(**module));
	auto *function = (*module)->getFunction(snapshot.probes[0]->entry);
	CHECK(function && !function->isDeclaration());
	CHECK(!(*module)->getFunction("_bpf_helper_ext_0506")->isDeclaration());
	unsigned allocas = 0;
	for (auto &block : *function)
		for (auto &inst : block)
			if (auto *a = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
				CHECK(a->getAddressSpace() == 5);
				++allocas;
			}
	CHECK(allocas > 0);
	data.instructions[3].imm = 14;
	CHECK(backend.attach(data) == -EINVAL);
	CHECK(snapshot_rocm_probes().generation == snapshot.generation);
	// Reject invalid stack accesses, map relocations and control flow.
	for (const std::vector<ebpf_inst> &bad :
	     { std::vector<ebpf_inst>{ { EBPF_OP_STDW, 10, 0, -520, 0 },
				       { EBPF_OP_EXIT, 0, 0, 0, 0 } },
	       std::vector<ebpf_inst>{ { EBPF_OP_LDXW, 0, 10, -2, 0 },
				       { EBPF_OP_EXIT, 0, 0, 0, 0 } },
	       std::vector<ebpf_inst>{ { EBPF_ATOMIC_OPCODE_64, 10, 1, 0, 0 },
				       { EBPF_OP_EXIT, 0, 0, 0, 0 } },
	       std::vector<ebpf_inst>{ { EBPF_OP_LDDW, 1, 1, 0, 0 },
				       {},
				       { EBPF_OP_EXIT, 0, 0, 0, 0 } },
	       std::vector<ebpf_inst>{ { EBPF_OP_LDDW, 1, 0, 0, 0 } },
	       std::vector<ebpf_inst>{ { EBPF_OP_JA, 0, 0, 1, 0 },
				       { EBPF_OP_LDDW, 1, 0, 0, 0 },
				       {},
				       { EBPF_OP_EXIT, 0, 0, 0, 0 } },
	       std::vector<ebpf_inst>{ { EBPF_OP_CALL, 0, 1, 0, 506 },
				       { EBPF_OP_EXIT, 0, 0, 0, 0 } } }) {
		data.instructions = bad;
		CHECK(backend.attach(data) == -EINVAL);
	}
	CHECK(snapshot_rocm_probes().generation == snapshot.generation);
	CHECK(backend.detach_by_id(entry) == 0);
	CHECK(backend.detach_by_id(entry) == -ENOENT);
	CHECK(snapshot_rocm_probes().generation > snapshot.generation);
	CHECK(snapshot_rocm_probes().probes.size() == 1);
	CHECK(backend.detach_by_id(exit) == 0);
	CHECK(!has_rocm_probes());
	// Snapshots taken for an in-flight dispatch remain valid after detach.
	CHECK(snapshot.probes.size() == 2 && !snapshot.probes[0]->ir.empty());
	// A map fd is a symbolic token, never a CPU address in generated IR.
	rocm_map_binding array{};
	array.fd = 42;
	array.info = { true, 4, 8, 2, 2, nullptr };
	array.invoke = [](unsigned, uint32_t, const void *, uint64_t) {
		return uint64_t(0);
	};
	data.maps = { array };
	data.instructions = { { EBPF_OP_LDDW, 1, 1, 0, 42 },
			      {},
			      { EBPF_OP_STW, 10, 0, -4, 0 },
			      { EBPF_OP_MOV64_REG, 2, 10, 0, 0 },
			      { EBPF_OP_ADD64_IMM, 2, 0, 0, -4 },
			      { EBPF_OP_CALL, 0, 0, 0, 1 },
			      { EBPF_OP_EXIT, 0, 0, 0, 0 } };
	const int map_probe = backend.attach(data);
	CHECK(map_probe > 0);
	auto map_snapshot = snapshot_rocm_probes();
	auto unbound = create_rocm_module(map_snapshot, context);
	CHECK(!unbound);
	llvm::consumeError(unbound.takeError());
	auto bound = create_rocm_module(map_snapshot, context, 0x1000,
					{ { 42, 1 } });
	CHECK(bool(bound));
	CHECK(!llvm::verifyModule(**bound));
	CHECK(!(*bound)->getNamedGlobal("__llvmbpf_pseudo_map_fd_0000002a"));
	CHECK(!(*bound)->getFunction("_bpf_helper_ext_0001")->isDeclaration());
	data.maps[0].info.map_type = 1;
	const int hash_probe = backend.attach(data);
	CHECK(hash_probe > 0);
	CHECK(backend.detach_by_id(hash_probe) == 0);
	data.maps[0].info.map_type = 9; // LRU Hash is unsupported.
	CHECK(backend.attach(data) == -EINVAL);
	data.maps[0].info.map_type = 2;
	data.maps[0].info.value_size = 4097;
	CHECK(backend.attach(data) == -EINVAL);
	CHECK(backend.detach_by_id(map_probe) == 0);

	int blocked_entry = 0;
	std::thread compiler([&] { blocked_entry = backend.attach(simple); });
	usleep(50000);
	const pid_t pid = fork();
	CHECK(pid >= 0);
	if (pid == 0) {
		alarm(2);
		bool valid = !has_rocm_probes() && snapshot_rocm_probes().probes.empty();
		valid = backend.attach(simple) == -EPERM && valid;
		valid = backend.detach_by_id(entry) == -EPERM && valid;
		_exit(valid ? 0 : 1);
	}
	int fork_status = 0;
	CHECK(waitpid(pid, &fork_status, 0) == pid);
	compiler.join();
	CHECK(WIFEXITED(fork_status) && WEXITSTATUS(fork_status) == 0);
	CHECK(blocked_entry > 0 && backend.detach_by_id(blocked_entry) == 0);
	return 0;
}
