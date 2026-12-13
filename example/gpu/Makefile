# Find direct subdirectories with Makefiles
SUBDIRS := $(shell find . -maxdepth 2 -name "Makefile" -not -path "./Makefile" -exec dirname {} \; | sed 's|^\./||' | sort)

.PHONY: all clean $(SUBDIRS)

all: $(SUBDIRS)

$(SUBDIRS):
	@$(MAKE) -C $@

clean:
	@for dir in $(SUBDIRS); do \
		$(MAKE) -C $$dir clean; \
	done

# Build the ROCm suite without requiring a CUDA installation.
ROCM_EXAMPLES := rocm-counter rocm-kernelretsnoop rocm-host-map rocm-hash-map rocm-atomic
.PHONY: rocm
rocm: $(ROCM_EXAMPLES)
