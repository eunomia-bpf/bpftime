# A fake SDK lets the agent's real exported entry point be exercised without
# a GPU, including runtime/queue failures that are unsafe to induce on hardware.
add_executable(bpftime_rocm_ebpf_tests ebpf_test.cpp)
target_compile_features(bpftime_rocm_ebpf_tests PRIVATE cxx_std_23)
target_link_libraries(bpftime_rocm_ebpf_tests PRIVATE bpftime_rocm_attach_impl)
target_include_directories(bpftime_rocm_ebpf_tests SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
if(NOT LLVM_ENABLE_RTTI)
    target_compile_options(bpftime_rocm_ebpf_tests PRIVATE -fno-rtti)
endif()
add_test(NAME rocm_ebpf_compiler COMMAND bpftime_rocm_ebpf_tests)
set_tests_properties(rocm_ebpf_compiler PROPERTIES LABELS unit)

# Explicit/manual target: the normal CTest suite does not require a GPU.
set(channel_test "${CMAKE_CURRENT_BINARY_DIR}/rocm_channel_tests")
add_custom_command(OUTPUT "${channel_test}"
    COMMAND "${BPFTIME_ROCM_ROOT}/lib/llvm/bin/clang++" -x hip -std=c++17 -O2
      "--offload-arch=${BPFTIME_LUTHIER_ARCH}"
      "--rocm-path=${BPFTIME_ROCM_ROOT}" "--hip-path=${BPFTIME_ROCM_ROOT}"
      "${CMAKE_CURRENT_SOURCE_DIR}/channel_test.hip"
      "-L${BPFTIME_ROCM_ROOT}/lib" "-Wl,-rpath,${BPFTIME_ROCM_ROOT}/lib"
      -lamdhip64 -o "${channel_test}"
    DEPENDS channel_test.hip ../device_helpers.hip ../rocm_channel_abi.hpp
    VERBATIM)
add_custom_target(bpftime_rocm_channel_tests DEPENDS "${channel_test}")

add_library(bpftime_rocm_test_sdk SHARED mock_sdk.cpp)
set_target_properties(bpftime_rocm_test_sdk PROPERTIES OUTPUT_NAME rocprofiler-sdk
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mock-sdk")
target_include_directories(bpftime_rocm_test_sdk PRIVATE "${BPFTIME_ROCM_ROOT}/include")

add_executable(bpftime_rocm_profiler_tests profiler_test.cpp)
target_compile_features(bpftime_rocm_profiler_tests PRIVATE cxx_std_20)
target_compile_definitions(bpftime_rocm_profiler_tests PRIVATE AMD_INTERNAL_BUILD)
target_include_directories(bpftime_rocm_profiler_tests PRIVATE "${BPFTIME_ROCM_ROOT}/include")
target_link_libraries(bpftime_rocm_profiler_tests PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(bpftime_rocm_profiler_tests bpftime-agent bpftime_rocm_test_sdk)
add_test(NAME rocm_profiler_lifecycle
    COMMAND ${CMAKE_COMMAND}
      "-DTEST=$<TARGET_FILE:bpftime_rocm_profiler_tests>"
      "-DAGENT=$<TARGET_FILE:bpftime-agent>"
      "-DMOCK_DIR=$<TARGET_FILE_DIR:bpftime_rocm_test_sdk>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check_profiler.cmake")
set_tests_properties(rocm_profiler_lifecycle PROPERTIES TIMEOUT 30 LABELS unit)

if(BPFTIME_ENABLE_FRIDA)
    add_test(NAME rocm_cli_launch
        COMMAND ${CMAKE_COMMAND} "-DCLI=$<TARGET_FILE:bpftime-cli-cpp>"
          "-DAGENT=$<TARGET_FILE:bpftime-agent>"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/check_cli.cmake")
    set_tests_properties(rocm_cli_launch PROPERTIES TIMEOUT 30 LABELS unit)
endif()
