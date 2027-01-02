PREFIX ?= $(HOME)/.bpftime
OUT := $(abspath $(or $(CARGO_TARGET_DIR),target))
TARGET := $(OUT)/release
FLAGS := --locked --offline $(if $(FEATURES),--features $(FEATURES))
PROGRAMS := bpftime libbpftime-agent.so libbpftime-syscall-server.so libbpftime-agent-transformer.so
comma := ,
empty :=
space := $(empty) $(empty)
features := $(subst $(comma), ,$(FEATURES))
cli_features := $(filter cuda rocm verifier,$(features))
CLI_FLAGS := --locked --offline $(if $(cli_features),--features $(subst $(space),$(comma),$(cli_features)))
backends := $(filter llvm-aot,$(features))
frida := $(or $(FRIDA),$(filter bpftime_frida,$(features)),$(filter Darwin,$(shell uname -s)))
ifneq ($(backends),)
PROGRAMS += libbpftime-syscall-backends.so
endif

.PHONY: build release test install clean deps
release: mode := --release
build release: $(if $(frida),deps)
ifneq ($(filter cuda,$(features)),)
	+$(MAKE) -C attach/nv_attach_impl CARGO_TARGET_DIR=$(OUT) host HOST_FLAGS="$(mode) $(FLAGS)" HOST_CLI_FLAGS="$(mode) $(CLI_FLAGS)"
else
	# Keep Cargo feature unification away from the CLI's std-enabled runtime.
	+cargo build $(mode) $(FLAGS) \
		-p bpftime_runtime -p bpftime_agent -p bpftime_syscall_server_rs \
		-p bpftime_text_segment_transformer -p bpftime_trap
	+cargo build $(mode) $(CLI_FLAGS) -p bpftime
endif
	ln -sf bpftime $(OUT)/$(if $(mode),release,debug)/bpftimetool
ifneq ($(backends),)
	+cargo build $(mode) --manifest-path syscall-server/aot/Cargo.toml --target-dir $(OUT) --locked --offline --features "$(backends)"
endif
test: $(if $(frida),deps)
	+cargo test --workspace $(if $(frida),,--exclude bpftime_frida) $(FLAGS)
install: release
	install -d $(DESTDIR)$(PREFIX)
	install -m755 $(addprefix $(TARGET)/,$(PROGRAMS)) $(DESTDIR)$(PREFIX)/
	ln -sf bpftime $(DESTDIR)$(PREFIX)/bpftimetool
clean:
	cargo clean
deps:
	@sh tools/build/frida.sh

.PHONY: cuda cuda-libs benchmark inline-hook verify-runtime
cuda:
	$(MAKE) release FEATURES=cuda,llvm-aot
cuda-libs:
	$(MAKE) -C attach/nv_attach_impl CARGO_TARGET_DIR=$(OUT)

benchmark:
	$(MAKE) -C benchmark check

PROFILE ?= debug
inline-hook: profile_dir = $(addsuffix /,$(CARGO_BUILD_TARGET))$(PROFILE)
inline-hook: transformer = $(if $(filter Linux,$(shell uname -s)),-p bpftime_text_segment_transformer)
inline-hook:
	+cargo build $(if $(filter release,$(PROFILE)),--release) --locked --offline \
		-p bpftime_agent $(transformer)
	mkdir -p $(OUT)/inline-hook/$(profile_dir)
	ln -sf $(OUT)/$(profile_dir)/libbpftime-agent* $(OUT)/inline-hook/$(profile_dir)/

verify-runtime:
	./tools/verification/extract.sh
	cd tools/verification && lake build
