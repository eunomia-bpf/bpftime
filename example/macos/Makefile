ROOT := ../..
OUT ?= $(ROOT)/target/release
CPPFLAGS += -I$(ROOT)/runtime/include -I$(OUT)/include \
            -I$(ROOT)/vm/vm-core/include -I$(ROOT)/attach/common/include \
            -I$(ROOT)/attach/frida_uprobe_attach_impl/include
CXXFLAGS += -std=c++20
LDLIBS += -ldl -lpthread -lm
TARGET := libbpftime_macos_demo_target.so
SHARED := -shared -fPIC
RUN := python3 -c 'import subprocess, sys; subprocess.run(sys.argv[1:], check=True, timeout=60)'

.PHONY: test clean macos_uprobe_demo_interpreter macos_uprobe_demo_jit
test: macos_uprobe_demo_interpreter macos_uprobe_demo_jit

ifeq ($(shell uname),Darwin)
CPPFLAGS += -I$(ROOT)/runtime/compat/darwin/include
GC_LDFLAGS := -Wl,-dead_strip
TARGET := libbpftime_macos_demo_target.dylib
SHARED := -dynamiclib -install_name @loader_path/$(TARGET)
macos_uprobe_demo: LDLIBS += -framework Foundation -framework CoreFoundation -lbsm -lresolv

.PHONY: macos_preload_constructor
test: macos_preload_constructor
macos_preload_constructor: macos_preload_driver macos_preload_victim $(OUT)/libbpftime-agent.dylib
	$(RUN) ./macos_preload_driver $(abspath $(OUT)/libbpftime-agent.dylib) $(CURDIR)/macos_preload_victim
macos_preload_driver: preload_driver.cpp $(TARGET) $(OUT)/libbpftime_runtime.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(GC_LDFLAGS) $^ $(LDLIBS) -o $@
macos_preload_victim: preload_victim.cpp $(TARGET)
	$(CXX) $(CXXFLAGS) $^ -o $@
else
GC_LDFLAGS := -Wl,--gc-sections
macos_uprobe_demo: LDLIBS += -Wl,-rpath,'$$ORIGIN'
endif

$(TARGET): target.cpp
	$(CXX) $(CXXFLAGS) $(SHARED) $< -o $@
macos_uprobe_demo: main.cpp $(TARGET) $(OUT)/libbpftime_frida.a $(OUT)/libbpftime_runtime.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(GC_LDFLAGS) $^ $(LDLIBS) -o $@
macos_uprobe_demo_interpreter macos_uprobe_demo_jit: macos_uprobe_demo
	$(RUN) ./macos_uprobe_demo $(@:macos_uprobe_demo_%=%)
clean:
	rm -f $(TARGET) macos_uprobe_demo macos_preload_driver macos_preload_victim
