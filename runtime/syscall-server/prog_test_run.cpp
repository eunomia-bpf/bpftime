/* SPDX-License-Identifier: MIT */
#include "syscall_context.hpp"
#if defined(__linux__)
#include "bpftime_shm_internal.hpp"
#include "bpftime_helper_group.hpp"
#include <linux/bpf.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <fcntl.h>
#include <algorithm>
#include <chrono>

using namespace bpftime;
namespace
{
// A straight entry prefix can prove that the original context is discarded.
// Every read/escape/control transfer before that discard remains unsupported.
bool discards_context(const bpf_prog_handler::inst_vector &code)
{
	bool discarded = false;
	for (size_t i = 0; i < code.size(); ++i) {
		const auto &in = code[i];
		unsigned cls = BPF_CLASS(in.code), op = BPF_OP(in.code);
		if (in.code == (BPF_LD | BPF_DW | BPF_IMM)) {
			if (i + 1 == code.size())
				return false;
			if (in.dst_reg == 1)
				discarded = true;
			++i;
			continue;
		}
		if (cls == BPF_LD && (BPF_MODE(in.code) == BPF_ABS ||
				      BPF_MODE(in.code) == BPF_IND))
			return false;
		if (discarded)
			continue;
		if ((cls == BPF_ALU || cls == BPF_ALU64) && op == BPF_MOV &&
		    in.dst_reg == 1 &&
		    (BPF_SRC(in.code) == BPF_K || in.src_reg != 1)) {
			discarded = true;
			continue;
		}
		if (cls == BPF_LDX && in.dst_reg == 1 && in.src_reg != 1) {
			discarded = true;
			continue;
		}
		if (cls == BPF_JMP || cls == BPF_JMP32)
			return op == BPF_EXIT;
		if ((cls == BPF_LDX && in.src_reg == 1) ||
		    ((cls == BPF_ST || cls == BPF_STX) && in.dst_reg == 1) ||
		    (cls == BPF_STX && in.src_reg == 1) ||
		    ((cls == BPF_ALU || cls == BPF_ALU64) &&
		     (in.dst_reg == 1 ||
		      (BPF_SRC(in.code) == BPF_X && in.src_reg == 1))))
			return false;
	}
	return discarded;
}
} // namespace

long syscall_context::handle_prog_test_run(union bpf_attr *attr,
					   size_t attr_size)
{
	auto transfer = [&](void *local, uint64_t remote, size_t bytes,
			    bool output) {
		if (!bytes)
			return true;
		iovec here{ local, bytes },
			there{ reinterpret_cast<void *>(remote), bytes };
		if (orig_syscall_fn(output ? SYS_process_vm_writev :
					     SYS_process_vm_readv,
				    getpid(), &here, 1UL, &there, 1UL,
				    0UL) == static_cast<long>(bytes))
			return true;
		errno = EFAULT;
		return false;
	};
	const long page = sysconf(_SC_PAGESIZE);
	if (attr_size > static_cast<size_t>(page)) {
		errno = E2BIG;
		return -1;
	}
	union bpf_attr *output = attr;
	try {
		std::vector<uint8_t> bytes(attr_size);
		if (!transfer(bytes.data(), reinterpret_cast<uintptr_t>(attr),
			      attr_size, false))
			return -1;
		union bpf_attr request{};
		if (attr_size)
			memcpy(&request, bytes.data(),
			       std::min(attr_size, sizeof(request)));
		if (attr_size > sizeof(request) &&
		    std::any_of(bytes.begin() + sizeof(request), bytes.end(),
				[](uint8_t b) { return b != 0; })) {
			errno = E2BIG;
			return -1;
		}
		constexpr size_t last =
			offsetof(union bpf_attr, test.batch_size) +
			sizeof(request.test.batch_size);
		const auto *raw = reinterpret_cast<const uint8_t *>(&request);
		if (std::any_of(raw + last, raw + sizeof(request),
				[](uint8_t b) { return b != 0; })) {
			errno = EINVAL;
			return -1;
		}
		attr = &request;
		if ((attr->test.ctx_size_in && !attr->test.ctx_in) ||
		    (!attr->test.ctx_size_in && attr->test.ctx_in) ||
		    (attr->test.ctx_size_out && !attr->test.ctx_out) ||
		    (!attr->test.ctx_size_out && attr->test.ctx_out)) {
			errno = EINVAL;
			return -1;
		}
		// Reuse the existing control mutex to keep the program and its
		// directly referenced maps live through execution while close
		// uses the same scope.
		std::unique_lock ownership(deferred_map_close_mutex);
		if (orig_syscall_fn(SYS_fcntl, attr->test.prog_fd, F_GETFD) < 0)
			return -1;
		auto *manager = shm_holder.global_shared_memory.get_manager();
		if (!manager || !manager->is_allocated(attr->test.prog_fd)) {
			ownership.unlock();
			return orig_syscall_fn(SYS_bpf, BPF_PROG_TEST_RUN,
					       output, attr_size);
		}
		auto *program = std::get_if<bpf_prog_handler>(
			&manager->get_handler(attr->test.prog_fd));
		if (!program) {
			errno = EINVAL;
			return -1;
		}
		if (program->type !=
		    bpftime::bpf_prog_type::BPF_PROG_TYPE_SOCKET_FILTER) {
			errno = 524; // Kernel ENOTSUPP for an absent test_run
				     // callback.
			return -1;
		}
		if ((attr->test.flags & ~(1U << 2)) || attr->test.cpu ||
		    attr->test.batch_size) {
			errno = EINVAL;
			return -1;
		}
		if (attr->test.flags || attr->test.ctx_in ||
		    attr->test.ctx_out || attr->test.ctx_size_in ||
		    attr->test.ctx_size_out) {
			errno = EOPNOTSUPP;
			return -1;
		}
		uint32_t size = attr->test.data_size_in;
		if (size < 14) {
			errno = EINVAL;
			return -1;
		}
		// Admit a conservative packet-size envelope; the full SKB
		// adapter also supplies the remaining native packet-size
		// contracts.
		if (size > static_cast<uint32_t>(page / 2) ||
		    !discards_context(program->insns)) {
			errno = EOPNOTSUPP;
			return -1;
		}
		std::vector<uint8_t> packet(size);
		if (!transfer(packet.data(), attr->test.data_in, size, false))
			return -1;
		bpftime_prog vm(program->insns.data(), program->insns.size(),
				"bpf_prog_test_run");
		const auto &config = bpftime_get_runtime_config();
		if ((config.enable_kernel_helper_group &&
		     bpftime_helper_group::get_kernel_utils_helper_group()
				     .add_helper_group_to_prog(&vm) < 0) ||
		    (config.enable_shm_maps_helper_group &&
		     bpftime_helper_group::get_shm_maps_helper_group()
				     .add_helper_group_to_prog(&vm) < 0) ||
		    vm.bpftime_prog_load(config.jit_enabled) < 0) {
			errno = EOPNOTSUPP;
			return -1;
		}
		uint64_t retval = 0;
		uint32_t repeat = std::max(1U, attr->test.repeat);
		const auto start = std::chrono::steady_clock::now();
		for (uint32_t i = 0; i < repeat; ++i)
			if (vm.bpftime_prog_exec(nullptr, 0, &retval) < 0) {
				errno = EFAULT;
				return -1;
			}
		auto elapsed =
			std::chrono::duration_cast<std::chrono::nanoseconds>(
				std::chrono::steady_clock::now() - start)
				.count();
		ownership.unlock();
		uint32_t duration = static_cast<uint64_t>(elapsed) / repeat,
			 result = retval;
		// Socket-filter test_run removes Ethernet, then restores a
		// zeroed header.
		std::fill(packet.begin(), packet.begin() + 14, 0);
		const auto capacity = attr->test.data_size_out;
		const bool truncated = capacity && capacity < size;
		if (attr->test.data_out &&
		    !transfer(packet.data(), attr->test.data_out,
			      truncated ? capacity : size, true))
			return -1;
		if (!transfer(&size,
			      reinterpret_cast<uintptr_t>(
				      &output->test.data_size_out),
			      sizeof(size), true) ||
		    !transfer(&result,
			      reinterpret_cast<uintptr_t>(&output->test.retval),
			      sizeof(result), true) ||
		    !transfer(
			    &duration,
			    reinterpret_cast<uintptr_t>(&output->test.duration),
			    sizeof(duration), true))
			return -1;
		if (truncated) {
			errno = ENOSPC;
			return -1;
		}
		return 0;
	} catch (const std::bad_alloc &) {
		errno = ENOMEM;
		return -1;
	} catch (...) {
		errno = EOPNOTSUPP;
		return -1;
	}
}
#endif
