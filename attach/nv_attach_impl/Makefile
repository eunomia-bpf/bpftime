root := $(abspath ../..)
out := $(abspath $(or $(CARGO_TARGET_DIR),$(root)/target))/release
obj := $(out)/cuda
BPFTIME_CUDA_ROOT ?= /usr/local/cuda
LLVM_CONFIG ?= llvm-config
llvm := $(shell $(LLVM_CONFIG) --ldflags --libs --system-libs)
cuda := $(addprefix -L$(BPFTIME_CUDA_ROOT)/,lib64 lib lib64/stubs lib/stubs)
core := $(obj)/ptxpass.o $(obj)/compiler.o
cargo := cargo build --locked --offline --release
CXXFLAGS += -O2 -std=c++20 -fPIC

.PHONY: all test
all: $(core)
$(obj):
	mkdir -p $@

$(obj)/compiler.o: pass/compiler.cpp | $(obj)
	$(CXX) $(CXXFLAGS) -I$(shell $(LLVM_CONFIG) --includedir) -c $< -o $@
$(obj)/ptxpass.o: $(wildcard pass/src/*.rs) pass/Cargo.toml pass/Cargo.lock $(shell find $(root)/vm/llvm-jit/compiler -name '*.rs' -o -name Cargo.toml) | $(obj)
	+$(cargo) --manifest-path pass/Cargo.toml --target-dir $(obj)
	$(LD) -r -u ptx_pass -u ptx_compile -o $@ $(obj)/release/libptxpass.a
	objcopy -R .llvmbc -R .llvmcmd --wildcard --keep-global-symbol='ptx_*' --keep-global-symbol=DW.ref.rust_eh_personality $@

.PHONY: host
host: all
ifdef HOST_CLI_FLAGS
	+cd $(root) && NV_GDRCOPY=$(BPFTIME_ENABLE_GDRCOPY) CARGO_PROFILE_RELEASE_LTO=thin RUSTFLAGS="-C linker-features=-lld" cargo build $(HOST_FLAGS) \
		-p bpftime_runtime -p bpftime_agent -p bpftime_syscall_server_rs \
		-p bpftime_text_segment_transformer -p bpftime_trap
	+cd $(root) && NV_GDRCOPY=$(BPFTIME_ENABLE_GDRCOPY) CARGO_PROFILE_RELEASE_LTO=thin RUSTFLAGS="-C linker-features=-lld" cargo build $(HOST_CLI_FLAGS) -p bpftime
else
	+cd $(root) && NV_GDRCOPY=$(BPFTIME_ENABLE_GDRCOPY) CARGO_PROFILE_RELEASE_LTO=thin RUSTFLAGS="-C linker-features=-lld" cargo build $(HOST_FLAGS)
endif

.PHONY: test-pass
test-pass: $(obj)/compiler.o
	+RUSTFLAGS="$(foreach flag,$(obj)/compiler.o $(llvm) -lstdc++,-C link-arg=$(flag))" cargo test --locked --offline --manifest-path pass/Cargo.toml

test: all test-pass
	+cargo test --locked --offline -p bpftime-nv-attach-impl

.PHONY: native-test native-build
native-test: native-build
	LD_LIBRARY_PATH=$(BPFTIME_CUDA_ROOT)/lib64:$(BPFTIME_CUDA_ROOT)/lib:$$LD_LIBRARY_PATH $(obj)/nv_tests
native-build: all
	+$(cargo) -p bpftime_kernel_user_map
	# CUDA 12.1's static PTX compiler crashes when linked with the bundled LLD.
	+NV_GDRCOPY=$(BPFTIME_ENABLE_GDRCOPY) cargo rustc --locked --offline -p bpftime-nv-attach-impl --profile test --lib -- \
		--cfg native --emit=link=$(obj)/nv_tests -C linker-features=-lld \
		$(foreach file,$(core) $(out)/libbpftime_kernel_user_map.a,-C link-arg=$(file)) \
		$(foreach flag,$(llvm) $(cuda) -l:libnvptxcompiler_static.a -lcuda -lcudart -lstdc++ -lelf -lz -lm -lrt -lgcc_s -lgcc -lc,-C link-arg=$(flag))
