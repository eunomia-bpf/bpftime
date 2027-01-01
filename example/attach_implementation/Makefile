root := ../..
out := $(abspath $(root)/target/release)
dir := $(root)/build/example/attach_implementation
controller := $(dir)/controller/attach_impl_example_controller
adaptor := $(abspath $(dir))/libattach_impl_example_nginx_plugin_adaptor.so
CPPFLAGS += -I$(root)/runtime/include -I$(out)/include \
 -I$(root)/vm/vm-core/include -I$(root)/third_party/spdlog/include \
 -I../minimal/.output
CXXFLAGS += -std=c++20 -fPIC
LDFLAGS += -Wl,--gc-sections
LDLIBS += -ldl -lpthread -lm

.PHONY: nginx
nginx: $(controller) $(adaptor)
	curl -fsSL https://nginx.org/download/nginx-1.22.1.tar.gz | tar xz -C $(dir)
	cd $(dir)/nginx-1.22.1 && LINK_LIB=$(adaptor) ./configure --with-compat \
	  --add-dynamic-module=$(CURDIR)/nginx_plugin --with-ld-opt=-Wl,-rpath=$(dir $(adaptor))
	$(MAKE) -C $(dir)/nginx-1.22.1
	mkdir -p nginx_plugin_output
	cp $(dir)/nginx-1.22.1/objs/*.so $(dir)/nginx-1.22.1/objs/nginx nginx_plugin_output/

$(controller): controller/controller.cpp controller/request_filter.bpf.c
	mkdir -p $(@D)
	$(MAKE) -C ../minimal $(abspath ../minimal/.output/libbpf.a)
	+cd $(root) && cargo build -p bpftime_standalone --locked --offline --release
	clang -g -O2 -target bpf -I../minimal/.output -I$(root)/third_party/vmlinux/x86 -c controller/request_filter.bpf.c -o $@.bpf.o
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) -DEBPF_PROGRAM_PATH='"$(abspath $@).bpf.o"' $< \
	  $(out)/libbpftime_standalone.a ../minimal/.output/libbpf.a -lelf -lz $(LDLIBS) -o $@

$(adaptor): nginx_plugin_adaptor/nginx_plugin_adaptor.cpp controller/request_filter.h
	mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) -shared -Wl,--exclude-libs,ALL -Wl,-z,defs $< $(out)/libbpftime_runtime.a $(LDLIBS) -o $@
