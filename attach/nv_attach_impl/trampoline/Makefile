CLANG ?= clang++-17
CUDA_LIBS ?= -L/usr/local/cuda/lib64/ -lcudart -lcuda
PTX_TARGET_ARCH ?= sm_61
CLANG_FLAGS ?= -U__FLOAT128__ -U__SIZEOF_FLOAT128__

.PHONY: all clean

all: ../trampoline_ptx.h test

../trampoline_ptx.h: default_trampoline-cuda-nvptx64-nvidia-cuda-$(PTX_TARGET_ARCH).s
	@echo "Generating trampoline_ptx.h..."
	@echo 'static const char TRAMPOLINE_PTX[] = R"(' > $@
	@sed 's/[[:blank:]]*$$//' $< >> $@
	@echo ')";' >> $@
	@echo "Generated $@"

default_trampoline-cuda-nvptx64-nvidia-cuda-$(PTX_TARGET_ARCH).s: default_trampoline.cu
	$(CLANG) --cuda-device-only -S $< -Wall --cuda-gpu-arch=$(PTX_TARGET_ARCH) -Oz $(CLANG_FLAGS)

# compile it to exec for test
test: default_trampoline.cu ../trampoline_ptx.h
	$(CLANG) -o test --cuda-gpu-arch=$(PTX_TARGET_ARCH) default_trampoline.cu $(CLANG_FLAGS) $(CUDA_LIBS)

clean:
	rm -f default_trampoline-cuda-nvptx64-nvidia-cuda-$(PTX_TARGET_ARCH).s
	rm -f ../trampoline_ptx.h 
