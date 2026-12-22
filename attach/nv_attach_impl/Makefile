root := $(abspath ../..)
out := $(abspath $(or $(CARGO_TARGET_DIR),$(root)/target))/release
obj := $(out)/cuda
BPFTIME_CUDA_ROOT ?= /usr/local/cuda
LLVM_CONFIG ?= llvm-config
llvm := $(shell $(LLVM_CONFIG) --ldflags --libs --system-libs)
cuda := $(addprefix -L$(BPFTIME_CUDA_ROOT)/,lib64 lib lib64/stubs lib/stubs)
passes := kprobe_entry kretprobe kprobe_memcapture
plugins := $(passes:%=$(out)/libptxpass_%.so)
compiler := $(out)/libnv_attach_impl_ptx_compiler.so
core := $(obj)/ptxpass.o $(obj)/compiler.o
defaults := NV_PASSES=$(word 1,$(plugins)):$(word 2,$(plugins)):$(word 3,$(plugins)) NV_COMPILER=$(compiler) NV_GDRCOPY=$(BPFTIME_ENABLE_GDRCOPY)
cargo := cargo build --locked --offline --release
CXXFLAGS += -O2 -std=c++20 -fPIC

.PHONY: all plugins test
all: plugins $(compiler) $(obj)/libfrida-gum.a
plugins: $(plugins)
$(obj):
	mkdir -p $@
$(obj)/libfrida-gum.a: $(wildcard $(root)/third_party/frida/frida-gum-devkit-*-linux-$(shell uname -m | sed s/aarch64/arm64/).tar.xz) | $(obj)
	tar xmf $< -C $(obj)

$(obj)/compiler.o: pass/compiler.cpp | $(obj)
	$(CXX) $(CXXFLAGS) -I$(shell $(LLVM_CONFIG) --includedir) -c $< -o $@
$(obj)/ptxpass.o: $(wildcard pass/src/*.rs) pass/Cargo.toml pass/Cargo.lock $(root)/tools/bpftimetool/src/json.rs $(shell find $(root)/vm/llvm-jit/compiler -name '*.rs' -o -name Cargo.toml) | $(obj)
	+$(cargo) --manifest-path pass/Cargo.toml --target-dir $(obj)
	$(LD) -r -u ptx_process -u ptx_config -u ptx_request -u ptx_response -u ptx_parse -u ptx_matches -u ptx_drop -u ptx_filter -u ptx_compiled -u ptx_compile -u ptx_free -o $@ $(obj)/release/libptxpass.a
	objcopy -R .llvmbc -R .llvmcmd --wildcard --keep-global-symbol='ptx_*' --keep-global-symbol=DW.ref.rust_eh_personality $@
$(word 1,$(plugins)): id := 0
$(word 2,$(plugins)): id := 1
$(word 3,$(plugins)): id := 2
$(plugins): pass/compiler.cpp $(core)
	$(CXX) $(CXXFLAGS) -DPASS_ID=$(id) -shared $^ $(llvm) -Wl,-z,defs -o $@

# Only expose the host ABI. The descriptor table belongs to the final library.
$(obj)/nv.o: $(wildcard src/*.rs) Cargo.toml trampoline_ptx.h ../common/tls.rs | $(obj)
	+$(defaults) $(cargo) -p bpftime-nv-attach-impl
	$(LD) -r -u bpftime_cuda_factory -o $@ $(out)/libbpftime_nv_attach_impl.a
	objcopy -R .llvmbc -R .llvmcmd --wildcard --keep-global-symbol='DW.ref.*' --keep-global-symbol='bpftime_gpu_*' --keep-global-symbol='bpftime_cuda_*' --keep-global-symbol='nv_attach_impl_*' $@
$(compiler): $(obj)/nv.o
	echo '{ global: nv_attach_impl_*; local: *; };' > $(obj)/compiler.map
	$(CXX) -shared $< -Wl,--gc-sections,--version-script=$(obj)/compiler.map,-z,defs $(cuda) -lnvptxcompiler_static -lpthread -ldl -o $@

test: all
	+PTXPASS_DIR=$(out) cargo test --locked --offline --manifest-path pass/Cargo.toml
	+cargo test --locked --offline -p bpftime-nv-attach-impl

.PHONY: native-test native-build
native-test: native-build
	LD_LIBRARY_PATH=$(BPFTIME_CUDA_ROOT)/lib64:$(BPFTIME_CUDA_ROOT)/lib:$$LD_LIBRARY_PATH $(obj)/nv_tests
native-build: all
	+$(cargo) -p bpftime_runtime -p bpftime_kernel_user_map --features std
	+$(defaults) cargo rustc --locked --offline -p bpftime-nv-attach-impl --profile test --lib -- \
		--cfg native --emit=link=$(obj)/nv_tests -Lnative=$(out) -lstatic=bpftime_runtime \
		$(foreach file,$(core) $(obj)/libfrida-gum.a $(out)/libbpftime_kernel_user_map.a,-C link-arg=$(file)) \
		$(foreach flag,$(llvm) $(cuda) -lcuda -lcudart -lnvptxcompiler_static -lstdc++ -lelf -lz,-C link-arg=$(flag))
