add_library(ptxpass_kretprobe SHARED main.cpp)
target_include_directories(ptxpass_kretprobe PRIVATE ${CMAKE_SOURCE_DIR}/third_party ${CMAKE_CURRENT_SOURCE_DIR}/../ptxpass_core/include)
target_link_libraries(ptxpass_kretprobe PRIVATE ptxpass_core)
set_property(TARGET ptxpass_kretprobe PROPERTY CXX_STANDARD 20)
