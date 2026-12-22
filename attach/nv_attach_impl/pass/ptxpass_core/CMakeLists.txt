add_library(ptxpass_core STATIC src/core.cpp src/nv_attach_impl_register_guard_patcher.cpp)
target_include_directories(ptxpass_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/third_party ${SPDLOG_INCLUDE})
set_property(TARGET ptxpass_core PROPERTY CXX_STANDARD 20)
find_package(LLVM REQUIRED CONFIG)
target_include_directories(ptxpass_core SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
target_link_libraries(ptxpass_core PUBLIC spdlog::spdlog PRIVATE
    llvmbpf_compiler LLVMAsmParser LLVMNVPTXCodeGen LLVMPasses)
