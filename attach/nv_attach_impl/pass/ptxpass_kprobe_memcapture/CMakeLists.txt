add_library(ptxpass_kprobe_memcapture SHARED main.cpp)
target_include_directories(ptxpass_kprobe_memcapture PRIVATE ${CMAKE_SOURCE_DIR}/third_party ${CMAKE_CURRENT_SOURCE_DIR}/../ptxpass_core/include)
target_link_libraries(ptxpass_kprobe_memcapture PRIVATE ptxpass_core)
set_property(TARGET ptxpass_kprobe_memcapture PROPERTY CXX_STANDARD 20)
