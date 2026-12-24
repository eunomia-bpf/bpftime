// SPDX-License-Identifier: MIT
#include "rocm_instrumentation.hpp"
#include "rocm_ebpf_compiler.hpp"
#include "rocm_helper_channel.hpp"
#include <luthier/Common/NeverDestroyed.h>
#include <luthier/Common/Singleton.h>
#include <luthier/HSA/AqlPacket.h>
#include <luthier/Tooling/LoadedCodeObjectCache.h>
#include <luthier/Tooling/InstrumentedKernelLoaderAndLauncher.h>
#include <luthier/Tooling/InstrumentationPipelineTrait.h>
#include <luthier/ToolCodeGen/InjectedPayloadAndInstPointAnalysis.h>
#include <llvm/CodeGen/TargetInstrInfo.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DiagnosticInfo.h>
#include <llvm/IR/DiagnosticPrinter.h>
#include <llvm/Support/TargetSelect.h>
#include <spdlog/spdlog.h>
#include <atomic>
#include <cstddef>
#include <mutex>

namespace bpftime::attach
{
namespace
{
using namespace luthier;
using llvm::createStringError;
using Core = rocprofiler::HsaApiTableSnapshot<CoreApiTable>;
using Amd = rocprofiler::HsaApiTableSnapshot<AmdExtTable>;
using LoaderSnapshot =
	rocprofiler::HsaExtensionTableSnapshot<HSA_EXTENSION_AMD_LOADER>;
using Descriptor = llvm::amdhsa::kernel_descriptor_t;

// copyElement clamps the byte count and copies the runtime step ID.
// Zero-extend absent callbacks and reject incomplete pointer slots.
template <class Table> Table rocm_table_snapshot(Table *source)
{
	Table table{};
	auto bytes = source->version.minor_id;
	if (bytes >= sizeof(ApiTableVersion) && bytes % sizeof(void *) == 0) {
		table.version.major_id = hsa::ApiTableInfo<Table>::MajorVer;
		table.version.minor_id = sizeof(Table);
		copyElement(&table.version, &source->version);
	}
	return table;
}

bool success(llvm::Error error)
{
	if (!error)
		return true;
	SPDLOG_WARN("ROCm instrumentation: {}",
		    llvm::toString(std::move(error)));
	return false;
}

void record_error(const llvm::DiagnosticInfo *info, void *data)
{
	if (info->getSeverity() != llvm::DS_Error)
		return;
	llvm::raw_string_ostream out(*static_cast<std::string *>(data));
	llvm::DiagnosticPrinterRawOStream printer(out);
	info->print(printer);
}

// Compose the pipeline from the data/loader components, using bpftime's own
// recoverable API interception rather than Luthier's fatal-error traits.
struct Tool : Singleton<Tool>,
	      LoadedCodeObjectCache,
	      InstrumentedKernelLoaderAndLauncher,
	      InstrumentationPipelineTrait<Tool> {
	Tool(CreationKey, const Core &core, const Amd &amd,
	     const LoaderSnapshot &loader)
		: LoadedCodeObjectCache(core, loader),
		  InstrumentedKernelLoaderAndLauncher(core, amd, loader),
		  InstrumentationPipelineTrait(core, amd, loader)
	{
	}

	// Cache failures too. A failed dispatch must not retry compilation on
	// every launch of this kernel in the same probe generation.
	struct outcome {
		uint64_t executable;
		bool ready;
	};
	std::map<std::pair<uint64_t, uint64_t>, outcome> kernels;
	uint64_t generation = 0;
	rocm_probe_snapshot compiling;
	std::string error;

	// Do not create overlapping SHM registrations for different GPUs.
	// Multiple devices would require a shared registration with an explicit
	// device list. Only probes with retained maps need a channel.
	std::optional<rocm_helper_channel> channel;
	hsa_agent_t owner{}, gpu{};

	llvm::Expected<int> bind_map(const rocm_map_binding &map)
	{
		if (!channel) {
			owner = gpu;
			channel.emplace(getCoreApiTableSnapshot().getTable(),
					getAmdExtTableSnapshot().getTable(),
					gpu, map);
			if (channel->status()) {
				channel.reset();
				return createStringError(
					"ROCm channel setup failed");
			}
		}
		if (gpu.handle != owner.handle)
			return createStringError(
				"ROCm maps support one GPU per process");
		int slot = channel->bind(map);
		if (slot <= 0)
			return createStringError("Cannot bind ROCm map %d",
						 map.fd);
		return slot;
	}

	// The pipeline already built the target machine for this dispatch.
	// Use its CPU and propagate module errors through the parser contract.
	llvm::Expected<std::unique_ptr<llvm::Module>>
	parseModule(const llvm::Triple &, llvm::StringRef cpu,
		    const llvm::SubtargetFeatures &, llvm::LLVMContext &ctx)
	{
		if (cpu != BPFTIME_ROCM_HELPER_ARCH)
			return createStringError(
				"ROCm helper built for %s, dispatch uses %s",
				BPFTIME_ROCM_HELPER_ARCH, cpu.str().c_str());

		std::map<int, uint64_t> slots;
		for (const auto &probe : compiling.probes) {
			for (const auto &map : probe->maps) {
				auto slot = bind_map(map);
				if (!slot)
					return slot.takeError();
				slots[map.fd] = *slot;
			}
		}

		ctx.setDiagnosticHandlerCallBack(record_error, &error);
		return create_rocm_module(
			compiling, ctx, slots.empty() ? 0 : channel->address(),
			slots);
	}

	llvm::PreservedAnalyses run(Prototype &, PrototypeAnalysisManager &);

	llvm::Error compile(const Descriptor *kd, rocm_probe_snapshot snapshot,
			    hsa_agent_t device)
	{
		compiling = std::move(snapshot);
		gpu = device;
		error.clear();
		auto object = runInstrumentationPipelineForDispatch(*kd);
		if (!object)
			return object.takeError();
		if (!error.empty())
			return createStringError(error);
		return loadInstrumented(std::move(*object), kd,
					compiling.generation)
			.takeError();
	}

	void invalidate(hsa_executable_t exec)
	{
		// HSA requires the application to finish using this executable
		// before destroying it. Other executables may still be in
		// flight.
		success(invalidateOriginalExec(exec));
		std::erase_if(kernels, [&](const auto &k) {
			return k.second.executable == exec.handle;
		});
		std::lock_guard lock(CacheMutex);
		LCOCache.clear();
		LoadedBaseToLCOMap.clear();
	}
};

llvm::PreservedAnalyses Tool::run(Prototype &p, PrototypeAnalysisManager &am)
{
	if (!error.empty())
		return llvm::PreservedAnalyses::all();
	using FunctionProxy = IModuleFunctionAnalysisManagerPrototypeProxy;
	auto &fam = am.getResult<FunctionProxy>(p).getManager();
	auto &module = p.getInstrumentationModule();
	auto *null = llvm::ConstantPointerNull::get(
		llvm::PointerType::getUnqual(module.getContext()));
	bool matched = false;
	p.forEachTargetMF(am, [&](llvm::MachineFunction &mf) {
		if (mf.empty() || mf.front().empty())
			return;
		auto *isa = mf.getSubtarget().getInstrInfo();
		llvm::SmallVector<llvm::MachineInstr *> entry, exits;
		entry.push_back(&mf.front().front());
		for (auto &block : mf)
			for (auto &mi : block)
				if (isa->getName(mi.getOpcode()) == "S_ENDPGM")
					exits.push_back(&mi);

		for (const auto &probe : compiling.probes) {
			if (mf.getName() != probe->kernel)
				continue;
			matched = true;
			auto &sites = probe->at_return ? exits : entry;
			if (sites.empty())
				error = "Kernel has no supported return site";
			auto *hook = module.getFunction(probe->entry);
			for (auto *site : sites) {
				auto payload = p.createInjectedPayload(
					*hook, *site, fam, { null },
					PayloadLaneMode::SingleLane);
				if (!payload)
					error += llvm::toString(
						payload.takeError());
			}
		}
	});
	if (!matched && error.empty())
		error = "No matching kernel instrumentation sites";

	auto pa = llvm::PreservedAnalyses::none();
	pa.preserve<TargetModuleAnalysisManagerPrototypeProxy>();
	pa.preserve<TargetFunctionAnalysisManagerPrototypeProxy>();
	pa.preserve<TargetMachineFunctionAnalysisManagerPrototypeProxy>();
	pa.preserve<IModuleAnalysisManagerPrototypeProxy>();
	pa.preserve<FunctionProxy>();
	pa.preserve<IModuleMachineFunctionAnalysisManagerPrototypeProxy>();
	pa.abandon<InjectedPayloadAndInstPointAnalysis>();
	pa.abandon<PrototypeCallGraphAnalysis>();
	return pa;
}

// The SDK and pre-interception tables live across HSA reinitialization.
// Only the extension table and the instrumented code belong to an HSA session.
std::recursive_mutex mutex;
const Core *core_snapshot;
const Amd *amd_snapshot;
const DynamicLibrary *sdk;
Tool *current;
std::atomic<unsigned> pending;
bool disabled;

bool initialize()
{
	if (disabled || !sdk)
		return false;
	if (current)
		return true;
	using Extension = hsa::ExtensionApiTableInfo<HSA_EXTENSION_AMD_LOADER>;
	Extension::TableType table{};
	auto get = core_snapshot->getTable()
			   .getFunction<hsa_system_get_major_extension_table>();
	if (get(HSA_EXTENSION_AMD_LOADER, Extension::MajorVer, sizeof(table),
		&table) != HSA_STATUS_SUCCESS ||
	    !table.hsa_ven_amd_loader_query_executable)
		return false;
	static NeverDestroyed<std::optional<LoaderSnapshot>> loader;
	LLVMInitializeAMDGPUTargetInfo();
	LLVMInitializeAMDGPUTarget();
	LLVMInitializeAMDGPUTargetMC();
	LLVMInitializeAMDGPUAsmPrinter();
	LLVMInitializeAMDGPUAsmParser();
	LLVMInitializeAMDGPUDisassembler();
	LLVMInitializeAMDGPUTargetMCA();
	Tool::createInstance(*core_snapshot, *amd_snapshot,
			     loader->emplace(table, *sdk));
	return Tool::withInstance([](Tool &instance) { current = &instance; });
}

void suspend(bool permanent)
{
	std::lock_guard lock(mutex);
	disabled |= permanent;
	// HSA owns the listener's signal. Stop and destroy the tool
	// before the runtime tears down its signals. A later HSA init
	// can rebuild it. Outstanding dispatches retain their code,
	// hostcall service and args.
	if (current && !pending.load()) {
		Tool::destroyInstance();
		current = nullptr;
	}
}

struct dispatch_lifetime {
	ExtendedKernargBuffer arguments;
	hsa_signal_t proxy, original;
};

bool complete(hsa_signal_value_t, void *data) noexcept
{
	auto *life = static_cast<dispatch_lifetime *>(data);
	const auto core = core_snapshot->getTable();
	const auto original = life->original;
	// Free resources before signaling application completion. No compiler
	// locks are acquired here. The printf hostcall listener stays
	// independent. The argument buffer releases itself on destruction. Keep
	// the sole session pinned until that destructor has finished.
	core.callFunction<hsa_signal_destroy>(life->proxy);
	delete life;
	--pending;
	if (original.handle)
		core.callFunction<hsa_signal_subtract_screlease>(original, 1);
	return false;
}

bool prepare(const hsa_queue_t &queue, hsa_kernel_dispatch_packet_t &packet)
{
	std::lock_guard lock(mutex);
	auto snapshot = snapshot_rocm_probes();
	if (snapshot.probes.empty() || !initialize())
		return false;
	auto &tool = *current;
	auto core = core_snapshot->getTable();
	auto amd = amd_snapshot->getTable();
	auto *kd = reinterpret_cast<Descriptor *>(packet.kernel_object);
	hsa_executable_t exec{};
	hsa_amd_pointer_info_t info{};
	info.size = sizeof(info);
	const auto &loader = tool.getLoaderTableSnapshot().getTable();
	if (loader.hsa_ven_amd_loader_query_executable(kd, &exec) !=
		    HSA_STATUS_SUCCESS ||
	    amd.callFunction<hsa_amd_pointer_info>(
		    kd, &info, nullptr, nullptr, nullptr) != HSA_STATUS_SUCCESS)
		return false;

	auto matches = [&](const std::string &name) {
		hsa_executable_symbol_t symbol{};
		uint64_t object = 0;
		return core.callFunction<hsa_executable_get_symbol_by_name>(
			       exec, name.c_str(), &info.agentOwner, &symbol) ==
			       HSA_STATUS_SUCCESS &&
		       core.callFunction<hsa_executable_symbol_get_info>(
			       symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
			       &object) == HSA_STATUS_SUCCESS &&
		       object == packet.kernel_object;
	};
	std::erase_if(snapshot.probes, [&](const auto &probe) {
		return !matches(probe->kernel + ".kd") &&
		       !matches(probe->kernel);
	});
	if (snapshot.probes.empty())
		return false;

	// Reclaim superseded generations only between dispatches. A live
	// dispatch owns its extended arguments and still references the old
	// code.
	const auto generation = snapshot.generation;
	if (tool.generation != generation && !pending.load()) {
		success(tool.unloadAll());
		tool.kernels.clear();
		tool.compiling = {};
		tool.channel.reset();
		tool.generation = generation;
	}
	if (tool.channel && tool.owner.handle == info.agentOwner.handle &&
	    !tool.channel->active())
		return false;

	const std::pair key{ packet.kernel_object, generation };
	auto [it, fresh] = tool.kernels.try_emplace(key, exec.handle, false);
	if (fresh) {
		it->second.ready = success(
			tool.compile(kd, std::move(snapshot), info.agentOwner));
		SPDLOG_DEBUG("ROCm kernel {:#x}, generation={}, ready={}",
			     key.first, generation, it->second.ready);
	}
	if (!it->second.ready)
		return false;

	auto life = std::make_unique<dispatch_lifetime>();
	if (!success(tool.overrideWithInstrumented(packet, queue, generation)
			     .moveInto(life->arguments)))
		return false;
	life->original = packet.completion_signal;
	if (amd.callFunction<hsa_amd_signal_create>(
		    1, 0, nullptr, 0, &life->proxy) != HSA_STATUS_SUCCESS)
		return false;
	if (amd.callFunction<hsa_amd_signal_async_handler>(
		    life->proxy, HSA_SIGNAL_CONDITION_EQ, 0, complete,
		    life.get()) != HSA_STATUS_SUCCESS) {
		core.callFunction<hsa_signal_destroy>(life->proxy);
		return false;
	}
	// The proxy starts at one and cannot complete until the writer
	// publishes this packet. Count only successfully registered handlers.
	++pending;
	packet.completion_signal = life.release()->proxy;
	return true;
}
} // namespace

void capture_rocm_tables(const HsaApiTable &root,
			 const luthier::DynamicLibrary &library) noexcept
{
	std::lock_guard lock(mutex);
	// Callers may supply a shorter runtime table than the build SDK.
	if (sdk || root.version.major_id != HSA_API_TABLE_MAJOR_VERSION ||
	    root.version.minor_id <
		    offsetof(HsaApiTable, amd_ext_) + sizeof(root.amd_ext_) ||
	    !root.core_ || !root.amd_ext_)
		return;

	// Queue monitoring remains available without instrumentation.
	auto core = rocm_table_snapshot(root.core_);
	auto amd = rocm_table_snapshot(root.amd_ext_);
	if (!core.hsa_system_get_major_extension_table_fn ||
	    !core.hsa_executable_get_symbol_by_name_fn ||
	    !core.hsa_executable_symbol_get_info_fn ||
	    !core.hsa_signal_destroy_fn ||
	    !core.hsa_signal_subtract_screlease_fn ||
	    !amd.hsa_amd_signal_async_handler_fn ||
	    !amd.hsa_amd_signal_create_fn || !amd.hsa_amd_pointer_info_fn)
		return;
	static NeverDestroyed<Core> original_core(core, library);
	static NeverDestroyed<Amd> original_amd(amd, library);
	core_snapshot = &*original_core;
	amd_snapshot = &*original_amd;
	sdk = &library;
}

void instrument_rocm_packets(
	const hsa_queue_t &queue, const void *packets, uint64_t count,
	hsa_amd_queue_intercept_packet_writer writer) noexcept
{
	using Packet = luthier::hsa::AqlPacket;
	for (auto &original :
	     llvm::ArrayRef(static_cast<const Packet *>(packets), count)) {
		auto packet = original;
		auto *dispatch = packet.asKernelDispatch();
		const bool ready = dispatch && prepare(queue, *dispatch);
		writer(ready ? &packet : &original, 1);
	}
}

void invalidate_rocm_executable(hsa_executable_t exec) noexcept
{
	std::lock_guard lock(mutex);
	if (current)
		current->invalidate(exec);
}

void shutdown_rocm_instrumentation() noexcept
{
	suspend(true);
}

void suspend_rocm_instrumentation() noexcept
{
	suspend(false);
}
} // namespace bpftime::attach
