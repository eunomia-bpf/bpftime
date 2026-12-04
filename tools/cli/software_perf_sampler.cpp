// SPDX-License-Identifier: MIT
#include "software_perf_sampler.hpp"
#include <cerrno>
#include <cstdio>
#include <spdlog/spdlog.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__linux__) && defined(__x86_64__)
#include "bpf_attach_ctx.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include "bpftime_shm_internal.hpp"
#include <asm/perf_regs.h>
#include <linux/bpf_perf_event.h>
#include <linux/bpf.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/uio.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <array>
#include <boost/scope_exit.hpp>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <vector>
extern "C" {
#include <thread_db.h>
#include <proc_service.h>
}

// libthread_db uses this ordinary process-service interface. Reads are bounded
// per lookup; operations that stop or modify a process return their error.
struct ps_prochandle {
	pid_t pid;
	int fd;
	unsigned reads = 0;
};
extern "C" {
ps_err_e ps_pdread(ps_prochandle *p, psaddr_t address, void *out, size_t size)
{
	if (++p->reads > 4096)
		return PS_ERR;
	return pread(p->fd, out, size, (off_t)(uintptr_t)address) ==
			       (ssize_t)size ?
		       PS_OK :
		       PS_BADADDR;
}
ps_err_e ps_ptread(ps_prochandle *p, psaddr_t a, void *b, size_t n)
{
	return ps_pdread(p, a, b, n);
}
ps_err_e ps_pdwrite(ps_prochandle *, psaddr_t, const void *, size_t)
{
	return PS_ERR;
}
ps_err_e ps_ptwrite(ps_prochandle *, psaddr_t, const void *, size_t)
{
	return PS_ERR;
}
pid_t ps_getpid(ps_prochandle *p)
{
	return p->pid;
}
ps_err_e ps_lgetregs(ps_prochandle *, lwpid_t, prgregset_t)
{
	return PS_ERR;
}
ps_err_e ps_lsetregs(ps_prochandle *, lwpid_t, const prgregset_t)
{
	return PS_ERR;
}
ps_err_e ps_lgetfpregs(ps_prochandle *, lwpid_t, prfpregset_t *)
{
	return PS_ERR;
}
ps_err_e ps_lsetfpregs(ps_prochandle *, lwpid_t, const prfpregset_t *)
{
	return PS_ERR;
}
ps_err_e ps_get_thread_area(ps_prochandle *, lwpid_t, int, psaddr_t *)
{
	return PS_ERR;
}
ps_err_e ps_pstop(ps_prochandle *)
{
	return PS_ERR;
}
ps_err_e ps_pcontinue(ps_prochandle *)
{
	return PS_ERR;
}
ps_err_e ps_lstop(ps_prochandle *, lwpid_t)
{
	return PS_ERR;
}
ps_err_e ps_lcontinue(ps_prochandle *, lwpid_t)
{
	return PS_ERR;
}
ps_err_e ps_pglobal_lookup(ps_prochandle *p, const char *, const char *symbol,
			   psaddr_t *out)
{
	void *local = dlsym(RTLD_DEFAULT, symbol);
	Dl_info module{};
	struct stat local_stat;
	if (!local || !dladdr(local, &module) ||
	    stat(module.dli_fname, &local_stat))
		return PS_NOSYM;
	std::ifstream maps("/proc/" + std::to_string(p->pid) + "/maps");
	std::string line;
	while (std::getline(maps, line)) {
		unsigned long begin, end, offset, inode;
		unsigned major_id, minor_id;
		char mode[8];
		if (sscanf(line.c_str(), "%lx-%lx %7s %lx %x:%x %lu", &begin,
			   &end, mode, &offset, &major_id, &minor_id,
			   &inode) == 7 &&
		    inode == local_stat.st_ino &&
		    makedev(major_id, minor_id) == local_stat.st_dev) {
			*out = (psaddr_t)(begin - offset + (uintptr_t)local -
					  (uintptr_t)module.dli_fbase);
			return PS_OK;
		}
	}
	return PS_NOSYM;
}
}

namespace
{
using namespace bpftime;
struct owned_fd {
	int value = -1;
	~owned_fd()
	{
		if (value >= 0)
			close(value);
	}
};
struct process_memory {
	ps_prochandle process;
	td_thragent_t *threads = nullptr;
	std::map<uint32_t, uintptr_t> thread_pointers;
	std::set<uint32_t> live_threads;
	std::map<uint32_t, std::array<char, 16>> names;
	uint64_t exec_time = 0;
	explicit process_memory(pid_t pid) : process{ pid, -1 }
	{
	}
	~process_memory()
	{
		if (threads)
			td_ta_delete(threads);
		if (process.fd >= 0)
			close(process.fd);
	}
	void open_memory()
	{
		if (process.fd < 0)
			process.fd = open(("/proc/" +
					   std::to_string(process.pid) + "/mem")
						  .c_str(),
					  O_RDONLY | O_CLOEXEC);
	}
	uintptr_t thread_pointer(uint32_t tid)
	{
		if (auto it = thread_pointers.find(tid);
		    it != thread_pointers.end())
			return it->second;
		open_memory();
		process.reads = 0;
		if (process.fd < 0 ||
		    (!threads && td_ta_new(&process, &threads) != TD_OK))
			return 0;
		struct lookup {
			uint32_t tid;
			uintptr_t result;
		} query{ tid, 0 };
		td_ta_thr_iter(
			threads,
			[](const td_thrhandle_t *th, void *raw) {
				auto &q = *static_cast<lookup *>(raw);
				td_thrinfo_t info;
				if (td_thr_get_info(th, &info) != TD_OK)
					return 1;
				if ((uint32_t)info.ti_lid != q.tid)
					return 0;
				q.result = (uintptr_t)th->th_unique;
				return 1;
			},
			&query, TD_THR_ANY_STATE, TD_THR_LOWEST_PRIORITY,
			TD_SIGNO_MASK, TD_THR_ANY_USER_FLAGS);
		if (query.result && process.reads <= 4096)
			thread_pointers[tid] = query.result;
		return process.reads <= 4096 ? query.result : 0;
	}
	std::array<char, 16> comm(uint32_t tid)
	{
		if (auto it = names.find(tid); it != names.end())
			return it->second;
		std::array<char, 16> name{};
		std::ifstream file("/proc/" + std::to_string(process.pid) +
				   "/task/" + std::to_string(tid) + "/comm");
		std::string line;
		if (std::getline(file, line))
			memcpy(name.data(), line.data(),
			       std::min(line.size(), name.size() - 1));
		names[tid] = name;
		return name;
	}
};
struct sample_context {
	uint64_t identity, monotonic_time, boot_time, task, numa_node;
	uint32_t namespace_pid, namespace_tid;
	uint64_t stack_base;
	const char *stack;
	size_t stack_size;
	const uint64_t *callchain;
	size_t callchain_size;
	std::array<char, 16> comm;
	struct stat pid_namespace;
	pid_t pid;
	std::array<char, 128> read_ahead;
	uintptr_t read_base = 0;
	size_t read_size = 0;
};
static sample_context *active_sample;
static bpf_attach_ctx *attach_context;
static uint64_t sample_pid(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	return active_sample->identity;
}
static uint64_t sample_time(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	return active_sample->monotonic_time;
}
static uint64_t sample_boot(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	return active_sample->boot_time;
}
static uint64_t sample_task(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	return active_sample->task;
}
static uint64_t sample_node(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	return active_sample->numa_node;
}
static uint64_t sample_comm(uint64_t out, uint64_t size, uint64_t, uint64_t,
			    uint64_t)
{
	if (!size)
		return uint64_t(-EINVAL);
	memset((void *)out, 0, size);
	memcpy((void *)out, active_sample->comm.data(),
	       std::min<size_t>(size - 1,
				strnlen(active_sample->comm.data(), 16)));
	return 0;
}
static uint64_t sample_namespace(uint64_t dev, uint64_t inode, uint64_t out,
				 uint64_t size, uint64_t)
{
	memset((void *)out, 0, size);
	if (size != 8 || !active_sample->namespace_pid ||
	    !active_sample->namespace_tid)
		return uint64_t(-EINVAL);
	if (dev != (uint64_t)active_sample->pid_namespace.st_dev ||
	    inode != active_sample->pid_namespace.st_ino)
		return uint64_t(-EINVAL);
	uint32_t ids[2] = { active_sample->namespace_tid,
			    active_sample->namespace_pid };
	memcpy((void *)out, ids, sizeof(ids));
	return 0;
}
static uint64_t sample_read(uint64_t destination, uint64_t size,
			    uint64_t source, uint64_t, uint64_t)
{
	if (size == 0)
		return 0;
	auto &s = *active_sample;
	if (source >= s.stack_base && source - s.stack_base <= s.stack_size &&
	    size <= s.stack_size - (source - s.stack_base)) {
		memcpy((void *)destination, s.stack + source - s.stack_base,
		       size);
		return 0;
	}
	if (source >= s.read_base && source - s.read_base <= s.read_size &&
	    size <= s.read_size - (source - s.read_base)) {
		memcpy((void *)destination,
		       s.read_ahead.data() + source - s.read_base, size);
		return 0;
	}
	iovec remote{ (void *)source,
		      size_t(size <= s.read_ahead.size() ? s.read_ahead.size() :
							   size) };
	iovec local{ size <= s.read_ahead.size() ? s.read_ahead.data() :
						   (void *)destination,
		     remote.iov_len };
	int saved_errno = errno;
	ssize_t n = process_vm_readv(s.pid, &local, 1, &remote, 1, 0);
	errno = saved_errno;
	if (n >= 0 && (uint64_t)n >= size) {
		if (size <= s.read_ahead.size()) {
			s.read_base = source;
			s.read_size = n;
			memcpy((void *)destination, s.read_ahead.data(), size);
		}
		return 0;
	}
	memset((void *)destination, 0, size);
	return uint64_t(-EFAULT);
}
static uint64_t sample_stack(uint64_t, uint64_t out, uint64_t size,
			     uint64_t flags, uint64_t)
{
	memset((void *)out, 0, size);
	if (flags & ~(uint64_t(BPF_F_SKIP_FIELD_MASK) | BPF_F_USER_STACK |
		      BPF_F_USER_BUILD_ID))
		return uint64_t(-EINVAL);
	bool user = flags & BPF_F_USER_STACK,
	     build_id = flags & BPF_F_USER_BUILD_ID;
	if ((!user && build_id) ||
	    size % (build_id ? sizeof(bpf_stack_build_id) : 8))
		return uint64_t(-EINVAL);
	if (build_id)
		return uint64_t(-EOPNOTSUPP);
	size_t kernel_count = 0;
	while (kernel_count < active_sample->callchain_size &&
	       active_sample->callchain[kernel_count] !=
		       (uint64_t)PERF_CONTEXT_USER)
		++kernel_count;
	size_t begin = user ? kernel_count : 0;
	size_t length =
		user ? active_sample->callchain_size - begin : kernel_count;
	size_t skip = flags & BPF_F_SKIP_FIELD_MASK;
	if (skip > length)
		return uint64_t(-EFAULT);
	size_t bytes = std::min<uint64_t>(length - skip, size / 8) * 8;
	memcpy((void *)out, active_sample->callchain + begin + skip, bytes);
	return bytes;
}
static bool supported_helper(int helper)
{
	switch (helper) {
	case 1:
	case 2:
	case 3:
	case 5:
	case 6:
	case 7:
	case 8:
	case 12:
	case 14:
	case 16:
	case 25:
	case 35:
	case 42:
	case 67:
	case 112:
	case 113:
	case 120:
	case 125:
	case 130:
	case 131:
	case 132:
	case 133:
	case 134:
	case 158:
	case 174:
		return true;
	default:
		return false;
	}
}
static bool
prepare_program(bpftime_prog &prog,
		const std::array<bpftime_helper_info, 10> &sample_helpers)
{
	prog.bpftime_prog_unload();
	std::set<int> used_helpers;
	const auto &insns = prog.get_insns();
	for (size_t i = 0; i < insns.size(); ++i) {
		if (insns[i].code == 0x18) {
			++i;
			continue;
		}
		if (insns[i].code == 0x8d)
			return false;
		if (insns[i].code == 0x85 && insns[i].src_reg == 0) {
			if (!supported_helper(insns[i].imm))
				return false;
			used_helpers.insert(insns[i].imm);
		}
	}
	for (const auto &info : sample_helpers) {
		if (!used_helpers.contains(info.index))
			continue;
		int error = prog.bpftime_prog_register_raw_helper(info);
		// LLVM keeps the contextual binding installed before initial
		// load; uBPF lets us restore it after the default helper groups
		// are added.
		if (error && error != -EEXIST)
			throw std::runtime_error(
				"software-clock helper registration failed");
	}
	if (prog.bpftime_prog_load(true))
		throw std::runtime_error(
			"software-clock BPF program admission failed");
	return true;
}

constexpr uint64_t register_mask =
	((1ULL << PERF_REG_X86_64_MAX) - 1) &
	~((1ULL << PERF_REG_X86_DS) | (1ULL << PERF_REG_X86_ES) |
	  (1ULL << PERF_REG_X86_FS) | (1ULL << PERF_REG_X86_GS));
struct clock_event {
	owned_fd fd;
	void *mapping = MAP_FAILED;
	size_t mapping_size = 0;
	int cpu;
	bool enabled = false;
	bpftime_prog *program;
	software_perf_event_weak_ptr event;
	std::optional<uint64_t> cookie;
	clock_event(pid_t child, int cpu, bpftime_prog *program,
		    const software_perf_event_shared_ptr &source,
		    std::optional<uint64_t> cookie)
		: cpu(cpu), program(program), event(source), cookie(cookie)
	{
		perf_event_attr attr{};
		attr.size = sizeof(attr);
		attr.type = PERF_TYPE_SOFTWARE;
		attr.config = source->config;
		attr.disabled = 1;
		attr.exclude_kernel = 1;
		attr.exclude_hv = 1;
		attr.use_clockid = 1;
		attr.clockid = CLOCK_MONOTONIC;
		attr.inherit = source->pid == -1 || source->inherit;
		attr.freq = source->frequency;
		attr.sample_period = source->sample_interval;
		attr.task = attr.comm = attr.comm_exec = attr.sample_id_all = 1;
		attr.sample_type = PERF_SAMPLE_IP | PERF_SAMPLE_TID |
				   PERF_SAMPLE_TIME | PERF_SAMPLE_CALLCHAIN |
				   PERF_SAMPLE_CPU | PERF_SAMPLE_PERIOD |
				   PERF_SAMPLE_REGS_USER |
				   PERF_SAMPLE_STACK_USER;
		attr.sample_regs_user = register_mask;
		attr.sample_stack_user = 16384;
		attr.sample_max_stack = 127;
		attr.exclude_callchain_kernel = 1;
		if (!program) {
			constexpr uint64_t ids = PERF_SAMPLE_TID |
						 PERF_SAMPLE_TIME |
						 PERF_SAMPLE_CPU;
			if (uint32_t(source->sample_type) & ~ids)
				throw std::runtime_error(
					"mapping event uses unsupported sample-id fields");
			attr.watermark = 1;
			attr.wakeup_watermark = 1;
			attr.freq = 0;
			attr.sample_period = 0;
			attr.task = attr.comm = attr.comm_exec = 0;
			attr.sample_type = ids;
			attr.sample_regs_user = attr.sample_stack_user = 0;
			attr.mmap = source->mmap;
			attr.mmap2 = source->mmap2;
		}
		fd.value = syscall(SYS_perf_event_open, &attr, child, cpu, -1,
				   PERF_FLAG_FD_CLOEXEC);
		if (fd.value < 0) {
			const int error = errno;
			throw std::system_error(
				error, std::generic_category(),
				error == EPERM || error == EACCES ?
					"perf_event_open denied; per-task sampling "
					"requires native perf permission; Docker's default "
					"seccomp profile blocks this syscall" :
					"native perf_event_open failed");
		}
		mapping_size = size_t(getpagesize()) * 17;
		mapping = mmap(nullptr, mapping_size, PROT_READ | PROT_WRITE,
			       MAP_SHARED, fd.value, 0);
		if (mapping == MAP_FAILED)
			throw std::runtime_error(
				"native software-clock mmap failed");
	}
	~clock_event()
	{
		if (mapping != MAP_FAILED)
			munmap(mapping, mapping_size);
	}
	bool update()
	{
		auto source = event.lock();
		if (!source)
			return false;
		bool requested =
			source->enabled.load(std::memory_order_acquire);
		if (requested != enabled) {
			if (ioctl(fd.value,
				  requested ? PERF_EVENT_IOC_ENABLE :
					      PERF_EVENT_IOC_DISABLE,
				  0))
				return false;
			enabled = requested;
		}
		return true;
	}
};
struct record {
	clock_event *clock;
	uint64_t time;
	std::vector<char> bytes;
};
static uint64_t u64(const char *p)
{
	uint64_t value;
	memcpy(&value, p, 8);
	return value;
}
static void copy_ring(void *destination, size_t size, const char *ring,
		      size_t capacity, uint64_t position)
{
	size_t begin = position % capacity,
	       first = std::min(size, capacity - begin);
	memcpy(destination, ring + begin, first);
	memcpy((char *)destination + first, ring, size - first);
}
static void drain(clock_event &clock, std::vector<record> &records)
{
	auto *page = static_cast<perf_event_mmap_page *>(clock.mapping);
	uint64_t head = __atomic_load_n(&page->data_head, __ATOMIC_ACQUIRE),
		 tail = page->data_tail;
	size_t offset = page->data_offset, size = page->data_size;
	if (!size || offset > clock.mapping_size ||
	    size > clock.mapping_size - offset || head - tail > size)
		throw std::runtime_error("native perf ring bounds");
	const char *ring = (char *)clock.mapping + offset;
	while (tail < head) {
		perf_event_header header;
		copy_ring(&header, sizeof(header), ring, size, tail);
		if (head - tail < sizeof(header) ||
		    header.size < sizeof(header) || header.size > head - tail)
			throw std::runtime_error("native perf record bounds");
		record item{ &clock, 0, std::vector<char>(header.size) };
		copy_ring(item.bytes.data(), item.bytes.size(), ring, size,
			  tail);
		if (header.type == PERF_RECORD_SAMPLE && header.size >= 32)
			item.time = u64(item.bytes.data() + 24);
		else if (header.size >= 32)
			item.time = u64(item.bytes.data() + header.size - 16);
		records.emplace_back(std::move(item));
		tail += header.size;
	}
	__atomic_store_n(&page->data_tail, tail, __ATOMIC_RELEASE);
}
static void fill_registers(bpf_perf_event_data &context, const uint64_t *values)
{
	std::array<uint64_t, PERF_REG_X86_64_MAX> r{};
	for (unsigned i = 0; i < r.size(); ++i)
		if ((register_mask >> i) & 1)
			r[i] = *values++;
	auto &v = context.regs;
	v.rax = r[PERF_REG_X86_AX];
	v.rbx = r[PERF_REG_X86_BX];
	v.rcx = r[PERF_REG_X86_CX];
	v.rdx = r[PERF_REG_X86_DX];
	v.rsi = r[PERF_REG_X86_SI];
	v.rdi = r[PERF_REG_X86_DI];
	v.rbp = r[PERF_REG_X86_BP];
	v.rsp = r[PERF_REG_X86_SP];
	v.rip = r[PERF_REG_X86_IP];
	v.eflags = r[PERF_REG_X86_FLAGS];
	v.cs = r[PERF_REG_X86_CS];
	v.ss = r[PERF_REG_X86_SS];
	v.r8 = r[PERF_REG_X86_R8];
	v.r9 = r[PERF_REG_X86_R9];
	v.r10 = r[PERF_REG_X86_R10];
	v.r11 = r[PERF_REG_X86_R11];
	v.r12 = r[PERF_REG_X86_R12];
	v.r13 = r[PERF_REG_X86_R13];
	v.r14 = r[PERF_REG_X86_R14];
	v.r15 = r[PERF_REG_X86_R15];
	v.orig_rax = uint64_t(-1);
}
static uint64_t nanoseconds(clockid_t clock)
{
	timespec time{};
	if (clock_gettime(clock, &time))
		throw std::runtime_error("clock_gettime");
	return uint64_t(time.tv_sec) * 1000000000 + time.tv_nsec;
}
static void
dispatch(record &item,
	 std::map<pid_t, std::unique_ptr<process_memory>> &processes)
{
	auto *header = (perf_event_header *)item.bytes.data();
	const char *raw = item.bytes.data();
	size_t size = item.bytes.size();
	if (!item.clock->program) {
		auto source = item.clock->event.lock();
		if (!source ||
		    !source->enabled.load(std::memory_order_acquire) ||
		    item.time < source->enabled_since.load(
					std::memory_order_relaxed))
			return;
		// Native sideband records include TID/TIME/CPU for ordering.
		// Keep exactly the fields requested by the loader in the
		// forwarded ABI.
		if (size < sizeof(perf_event_header) + 24)
			throw std::runtime_error("short mapping event trailer");
		size_t cursor = size - 24, end = cursor;
		for (uint64_t bit :
		     { uint64_t(PERF_SAMPLE_TID), uint64_t(PERF_SAMPLE_TIME),
		       uint64_t(PERF_SAMPLE_CPU) }) {
			if (source->sample_id_all &&
			    (source->sample_type & bit)) {
				memmove(item.bytes.data() + end, raw + cursor,
					8);
				end += 8;
			}
			cursor += 8;
		}
		header->size = end;
		source->output_record(item.bytes.data(), end);
		return;
	}
	if (header->type == PERF_RECORD_LOST) {
		fprintf(stderr, "bpftime sample: native perf records lost\n");
		return;
	}
	if (header->type != PERF_RECORD_SAMPLE &&
	    header->type != PERF_RECORD_COMM &&
	    header->type != PERF_RECORD_FORK &&
	    header->type != PERF_RECORD_EXIT)
		return;
	if (size < 16)
		throw std::runtime_error("short perf identity");
	uint32_t pid, tid;
	if (header->type == PERF_RECORD_SAMPLE) {
		if (size < 40)
			throw std::runtime_error("short perf sample");
		memcpy(&pid, raw + 16, 4);
		memcpy(&tid, raw + 20, 4);
	} else {
		memcpy(&pid, raw + 8, 4);
		memcpy(&tid, raw + 12, 4);
	}
	if (header->type == PERF_RECORD_FORK ||
	    header->type == PERF_RECORD_EXIT) {
		if (size < 32)
			throw std::runtime_error("short perf task event");
		memcpy(&tid, raw + 16, 4);
		if (header->type == PERF_RECORD_FORK) {
			auto &process = processes[pid];
			if (!process)
				process = std::make_unique<process_memory>(pid);
			process->live_threads.insert(tid);
		} else if (auto it = processes.find(pid);
			   it != processes.end()) {
			it->second->thread_pointers.erase(tid);
			it->second->names.erase(tid);
			it->second->live_threads.erase(tid);
			if (it->second->live_threads.empty())
				processes.erase(it);
		}
		return;
	}
	if (header->type == PERF_RECORD_COMM &&
	    (header->misc & PERF_RECORD_MISC_COMM_EXEC))
		processes.erase(pid);
	auto &memory = processes[pid];
	if (!memory)
		memory = std::make_unique<process_memory>(pid);
	if (header->type == PERF_RECORD_COMM) {
		if (size < 40)
			throw std::runtime_error("short perf comm event");
		std::array<char, 16> comm{};
		memcpy(comm.data(), raw + 16, std::min<size_t>(15, size - 40));
		memory->names[tid] = comm;
		if (header->misc & PERF_RECORD_MISC_COMM_EXEC) {
			memory->exec_time = item.time;
			memory->live_threads.insert(tid);
		}
		return;
	}
	// IP precedes TID in PERF_RECORD_SAMPLE.
	if (size < 40)
		throw std::runtime_error("short perf sample");
	memcpy(&pid, raw + 16, 4);
	memcpy(&tid, raw + 20, 4);
	SPDLOG_TRACE("software sample pid={} tid={} monotonic_ns={} native_cpu={} ip={}",
		     pid, tid, item.time, item.clock->cpu, u64(raw + 8));

	auto &target = processes[pid];
	if (!target)
		target = std::make_unique<process_memory>(pid);
	if (item.time < target->exec_time)
		return;
	auto event = item.clock->event.lock();
	if (!event || !event->enabled.load(std::memory_order_acquire) ||
	    item.time < event->enabled_since.load(std::memory_order_relaxed))
		return;
	if (size < 56)
		throw std::runtime_error("perf sample header bounds");
	bpf_perf_event_data context{};
	context.sample_period = u64(raw + 40);
	size_t cursor = 56;
	uint64_t chain_size = u64(raw + 48);
	if (chain_size > (size - cursor) / 8)
		throw std::runtime_error("perf callchain bounds");
	const auto *chain = (const uint64_t *)(raw + cursor);
	cursor += chain_size * 8;
	if (size - cursor < 8)
		throw std::runtime_error("perf register header bounds");
	uint64_t abi = u64(raw + cursor);
	cursor += 8;
	if (abi != PERF_SAMPLE_REGS_ABI_64)
		return;
	size_t registers_size = __builtin_popcountll(register_mask) * 8;
	if (size - cursor < registers_size + 8)
		throw std::runtime_error("perf register bounds");
	fill_registers(context, (const uint64_t *)(raw + cursor));
	cursor += registers_size;
	uint64_t bytes = u64(raw + cursor);
	cursor += 8;
	if (bytes > size - cursor || size - cursor - bytes < 8)
		throw std::runtime_error("perf stack bounds");
	uint64_t used = u64(raw + cursor + bytes);
	if (used > bytes)
		throw std::runtime_error("perf stack length");
	cpu_set_t cpu;
	CPU_ZERO(&cpu);
	CPU_SET(item.clock->cpu, &cpu);
	if (sched_setaffinity(0, sizeof(cpu), &cpu))
		return;
	unsigned node = 0;
	if (syscall(SYS_getcpu, nullptr, &node, nullptr))
		return;
	uintptr_t tp = target->thread_pointer(tid);
	uint64_t task = tp ? bpftime_get_current_task_with_tpbase(tp) : 0;
	sample_context sample{};
	sample.identity = (uint64_t(pid) << 32) | tid;
	sample.monotonic_time = item.time;
	sample.boot_time = item.time + nanoseconds(CLOCK_BOOTTIME) -
			   nanoseconds(CLOCK_MONOTONIC);
	sample.task = task;
	sample.numa_node = node;
	sample.pid = pid;
	sample.stack_base = context.regs.rsp;
	sample.stack = raw + cursor;
	sample.stack_size = used;
	sample.callchain = chain;
	sample.callchain_size = chain_size;
	sample.comm = target->comm(tid);
	if (stat(("/proc/" + std::to_string(pid) + "/ns/pid").c_str(),
		 &sample.pid_namespace))
		return;
	sample.namespace_pid = 0;
	sample.namespace_tid = 0;
	std::ifstream status_file("/proc/" + std::to_string(pid) + "/task/" +
				  std::to_string(tid) + "/status");
	std::string status_line;
	while (std::getline(status_file, status_line)) {
		std::istringstream fields(status_line);
		std::string key;
		fields >> key;
		uint32_t id;
		if (key == "NStgid:")
			while (fields >> id)
				sample.namespace_pid = id;
		if (key == "NSpid:")
			while (fields >> id)
				sample.namespace_tid = id;
	}
	if (!event->enabled.load(std::memory_order_acquire) ||
	    item.time < event->enabled_since.load(std::memory_order_relaxed))
		return;
	attach::attach_callback_scope event_scope;
	if (!event_scope.entered())
		return;
	auto previous_sample = active_sample;
	auto previous_cookie = current_thread_bpf_cookie;
	active_sample = &sample;
	current_thread_bpf_cookie = item.clock->cookie;
	BOOST_SCOPE_EXIT_ALL(&)
	{
		active_sample = previous_sample;
		current_thread_bpf_cookie = previous_cookie;
	};
	uint64_t result;
	int error = item.clock->program->bpftime_prog_exec(
		&context, sizeof(context), &result);
	if (error)
		throw std::runtime_error("software-clock BPF execution failed");
}
} // namespace

bpftime::bpf_attach_ctx &get_global_attach_ctx()
{
	if (!attach_context)
		throw std::runtime_error(
			"software sampler attach context is inactive");
	return *attach_context;
}

int wait_with_software_perf_sampling(pid_t child, int admission_fd)
{
	cpu_set_t original;
	bool affinity_saved =
		!sched_getaffinity(0, sizeof(original), &original);
	int status = -1;
	try {
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_OPEN_ONLY);
		// This standalone controller owns SHM reference counts during
		// sampling.
		shm_write_window_guard window(shm_holder.global_shared_memory);
		td_init();
		bpftime::bpf_attach_ctx context;
		attach_context = &context;
		const std::array<bpftime_helper_info, 10> sample_helpers = { {
			{ 5, "sample_time", (void *)sample_time },
			{ 14, "sample_pid", (void *)sample_pid },
			{ 16, "sample_comm", (void *)sample_comm },
			{ 35, "sample_task", (void *)sample_task },
			{ 42, "sample_node", (void *)sample_node },
			{ 67, "sample_stack", (void *)sample_stack },
			{ 112, "sample_read", (void *)sample_read },
			{ 120, "sample_namespace", (void *)sample_namespace },
			{ 125, "sample_boot", (void *)sample_boot },
			{ 158, "sample_task_btf", (void *)sample_task },
		} };
		for (const auto &helper : sample_helpers)
			context.register_helper(helper);
		auto config = bpftime::bpftime_get_runtime_config();
		config.jit_enabled = false;
		if (context.init_attach_ctx_from_handlers(config) < 0)
			throw std::runtime_error(
				"software-clock shared-memory session changed");
		auto *manager =
			bpftime::shm_holder.global_shared_memory.get_manager();
		if (!manager)
			throw std::runtime_error(
				"software-clock shared memory unavailable");
		std::set<int> admitted;
		for (size_t i = 0; i < manager->size(); ++i)
			if (auto *program = context.find_instantiated_prog(i);
			    program &&
			    prepare_program(*program, sample_helpers))
				admitted.insert(i);
		std::vector<std::unique_ptr<clock_event>> clocks;
		auto add_clock = [&](const software_perf_event_shared_ptr
					     &source,
				     bpftime_prog *program,
				     std::optional<uint64_t> cookie) {
			if (source->pid != -1 && source->pid != child)
				return;
			if (source->cpu >= 0) {
				if (affinity_saved &&
				    source->cpu < CPU_SETSIZE &&
				    CPU_ISSET(source->cpu, &original))
					clocks.emplace_back(
						std::make_unique<clock_event>(
							child, source->cpu,
							program, source,
							cookie));
			} else if (affinity_saved) {
				for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
					if (CPU_ISSET(cpu, &original))
						clocks.emplace_back(
							std::make_unique<
								clock_event>(
								child, cpu,
								program, source,
								cookie));
			}
		};
		for (size_t i = 0; i < manager->size(); ++i) {
			const auto &handler = manager->get_handler(i);
			if (auto *perf = std::get_if<bpf_perf_event_handler>(
				    &handler)) {
				if (auto *source = std::get_if<
					    software_perf_event_shared_ptr>(
					    &perf->data);
				    source &&
				    (*source)->config == PERF_COUNT_SW_DUMMY &&
				    (*source)->mmap)
					add_clock(*source, nullptr, {});
			}
			auto *link = std::get_if<bpftime::bpf_link_handler>(
				&handler);
			if (!link ||
			    !manager->is_allocated(link->attach_target_id))
				continue;
			auto *perf =
				std::get_if<bpftime::bpf_perf_event_handler>(
					&manager->get_handler(
						link->attach_target_id));
			if (!perf)
				continue;
			auto *pointer = std::get_if<
				bpftime::software_perf_event_shared_ptr>(
				&perf->data);
			if (!pointer ||
			    ((*pointer)->config != PERF_COUNT_SW_CPU_CLOCK &&
			     (*pointer)->config != PERF_COUNT_SW_TASK_CLOCK))
				continue;
			auto source = *pointer;
			if (!source->sample_interval)
				continue;
			auto *program =
				context.find_instantiated_prog(link->prog_id);
			if (!program || !admitted.contains(link->prog_id))
				throw std::runtime_error(
					"software-clock program uses an unsupported helper");
			add_clock(source, program, link->attach_cookie);
		}
		if (clocks.empty())
			throw std::runtime_error(
				"load software-clock links or mapping events before starting the sampled workload");
		for (auto &clock : clocks)
			clock->update();
		close(admission_fd);
		admission_fd = -1;
		std::map<pid_t, std::unique_ptr<process_memory>> processes;
		for (;;) {
			std::vector<record> records;
			for (auto it = clocks.begin(); it != clocks.end();) {
				if (!(*it)->update()) {
					it = clocks.erase(it);
					continue;
				}
				drain(**it, records);
				++it;
			}
			std::stable_sort(records.begin(), records.end(),
					 [](const record &a, const record &b) {
						 return a.time < b.time;
					 });
			for (auto &record : records)
				dispatch(record, processes);
			pid_t waited = waitpid(child, &status, WNOHANG);
			if (waited == child)
				break;
			if (waited < 0 && errno != EINTR) {
				status = -1;
				break;
			}
			std::vector<pollfd> fds;
			for (auto &clock : clocks)
				fds.push_back({ clock->fd.value, POLLIN, 0 });
			poll(fds.data(), fds.size(), 20);
		}
	} catch (const std::exception &error) {
		fprintf(stderr, "bpftime sample: %s\n", error.what());
	} catch (...) {
		fprintf(stderr, "bpftime sample: sampler unavailable\n");
	}
	attach_context = nullptr;
	active_sample = nullptr;
	if (affinity_saved)
		sched_setaffinity(0, sizeof(original), &original);
	if (admission_fd >= 0)
		close(admission_fd);
	if (status < 0) {
		pid_t result;
		do {
			result = waitpid(child, &status, 0);
		} while (result < 0 && errno == EINTR);
		if (result < 0)
			return -1;
	}
	return status;
}
#else
int wait_with_software_perf_sampling(pid_t child, int admission_fd)
{
	close(admission_fd);
	int status;
	pid_t result;
	do {
		result = waitpid(child, &status, 0);
	} while (result < 0 && errno == EINTR);
	return result < 0 ? -1 : status;
}
#endif
