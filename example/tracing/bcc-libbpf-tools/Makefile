# Fetch and build unmodified upstream bcc libbpf-tools from a pinned official
# release tarball instead of maintaining forked copies in this repository.
# v0.33.0 is pinned because it includes bashreadline, gethostlatency, memleak,
# opensnoop, and sigsnoop with complete submodules and without later kernel-only
# bpf_getcwd/bpf_task_from_pid dependencies added in v0.34.0.
BCC_VERSION := 0.33.0
BCC_TARBALL := bcc-src-with-submodule.tar.gz
BCC_URL := https://github.com/iovisor/bcc/releases/download/v$(BCC_VERSION)/$(BCC_TARBALL)
BCC_SHA256 := 7d190ba34a715f3909470bb2a4d5c43d9f07f67ea0928393259d932990b21f6c
OUTPUT := .output
SRC_DIR := $(OUTPUT)/bcc/libbpf-tools
TOOLS ?= bashreadline gethostlatency memleak opensnoop sigsnoop
USE_BLAZESYM ?= 0
LLVM_STRIP ?= $(shell command -v llvm-strip || ls /usr/bin/llvm-strip-* /usr/lib/llvm-*/bin/llvm-strip 2>/dev/null | sort -V | tail -n 1)

unexport C_INCLUDE_PATH CPLUS_INCLUDE_PATH

.PHONY: all clean

all: $(SRC_DIR)/Makefile
	$(MAKE) -C $(SRC_DIR) LLVM_STRIP="$(LLVM_STRIP)" USE_BLAZESYM="$(USE_BLAZESYM)" $(TOOLS)
	@for t in $(TOOLS); do cp -f "$(SRC_DIR)/$$t" "$$t"; done

$(OUTPUT)/$(BCC_TARBALL):
	@mkdir -p $(OUTPUT)
	@if command -v curl >/dev/null 2>&1; then curl -fsSL "$(BCC_URL)" -o $@.tmp; else wget -qO $@.tmp "$(BCC_URL)"; fi
	echo "$(BCC_SHA256)  $@.tmp" | sha256sum -c -
	mv $@.tmp $@

$(SRC_DIR)/Makefile: $(OUTPUT)/$(BCC_TARBALL)
	tar -xzf $< -C $(OUTPUT)
	@touch $@

clean:
	rm -rf $(OUTPUT) $(TOOLS)
