PREFIX ?= $(HOME)/.bpftime
OUT := $(abspath $(or $(CARGO_TARGET_DIR),target))
TARGET := $(OUT)/release
FLAGS := --locked --offline $(if $(FEATURES),--features $(FEATURES))
PROGRAMS := bpftime libbpftime-agent.so libbpftime-syscall-server.so libbpftime-agent-transformer.so
comma := ,
features := $(subst $(comma), ,$(FEATURES))
backends := $(filter verifier llvm-aot,$(features))
ifneq ($(backends),)
PROGRAMS += libbpftime-syscall-backends.so
endif

.PHONY: build release test install clean deps
release: mode := --release
build release: deps
ifneq ($(filter cuda,$(features)),)
	+$(MAKE) -C attach/nv_attach_impl CARGO_TARGET_DIR=$(OUT) host HOST_FLAGS="$(mode) $(FLAGS)"
else
	+cargo build $(mode) $(FLAGS)
endif
	ln -sf bpftime $(OUT)/$(if $(mode),release,debug)/bpftimetool
ifneq ($(backends),)
	+cargo build $(mode) --manifest-path syscall-server/aot/Cargo.toml --target-dir $(OUT) --locked --offline --features "$(backends)"
endif
test: deps
	+cargo test --workspace $(FLAGS)
install: release
	install -d $(DESTDIR)$(PREFIX)
	install -m755 $(addprefix $(TARGET)/,$(PROGRAMS)) $(DESTDIR)$(PREFIX)/
	ln -sf bpftime $(DESTDIR)$(PREFIX)/bpftimetool
clean:
	cargo clean
deps:
	@sh tools/build/frida.sh

.PHONY: cuda cuda-libs benchmark inline-hook
cuda:
	$(MAKE) release FEATURES=cuda,llvm-aot
cuda-libs: deps
	$(MAKE) -C attach/nv_attach_impl CARGO_TARGET_DIR=$(OUT)

benchmark:
	$(MAKE) -C benchmark check

PROFILE ?= debug
inline-hook: target = $(or $(CARGO_BUILD_TARGET),$(shell rustc --print host-tuple))
inline-hook: profile_dir = $(OUT)/inline-hook/$(addsuffix /,$(CARGO_BUILD_TARGET))$(PROFILE)
inline-hook: unwind = $(if $(findstring -linux-gnu,$(target)),\
	-l static:-bundle$(comma)+whole-archive=gcc_eh -l static:-bundle=gcc \
	$(if $(filter aarch64-%,$(target)),-C link-arg=-Wl$(comma)--undefined=__clear_cache))
inline-hook:
ifeq ($(shell uname -s),Linux)
	+cargo build $(if $(filter release,$(PROFILE)),--release) --locked --offline \
		-p bpftime_text_segment_transformer --target-dir $(OUT)/inline-hook
endif
	+cargo rustc $(if $(filter release,$(PROFILE)),--release) --locked --offline \
		--manifest-path attach/inline_hook_attach_impl/Cargo.toml --target-dir $(OUT)/inline-hook \
		--example bpftime_agent --features bpftime_inline_hook -- $(unwind) -C link-arg=-Wl,--as-needed,-Bsymbolic,-z,defs
	test -f $(profile_dir)/examples/libbpftime_agent.so
	ln -sf examples/libbpftime_agent.so $(profile_dir)/libbpftime-agent.so
