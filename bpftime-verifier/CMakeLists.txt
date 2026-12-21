add_library(bpftime-verifier STATIC src/bpftime-verifier.cpp src/platform-impl.cpp)
add_subdirectory(ebpf-verifier)

if(BUILD_SHARED_LIBS)
  set_target_properties(ebpfverifier bpf_conformance PROPERTIES CXX_VISIBILITY_PRESET default)
  # The conformance tests use the filesystem API directly. A shared
  # bpf_conformance no longer propagates its private link dependencies.
  find_package(Boost REQUIRED COMPONENTS filesystem)
  target_link_libraries(tests PRIVATE Boost::filesystem)
endif()

set_property(TARGET bpftime-verifier PROPERTY CXX_STANDARD 20)

target_include_directories(bpftime-verifier
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ebpf-verifier/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LIBBPF_INCLUDE_DIRS}
)

target_link_libraries(bpftime-verifier PUBLIC ebpfverifier ${LIBBPF_LIBRARIES} z elf)

add_dependencies(bpftime-verifier ebpfverifier libbpf)

set(BPFTIME_VERIFIER_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include)

set(TEST_SOURCES
    test/simple.cpp
    test/map.cpp
    test/non_kernel_helper.cpp
)

option(TEST_LCOV "option for lcov" OFF)
add_executable(bpftime_verifier_tests ${TEST_SOURCES})

if (${TEST_LCOV}) 
    target_compile_options(bpftime_verifier_tests PRIVATE -fprofile-arcs -ftest-coverage -fprofile-update=atomic)
endif()

add_dependencies(bpftime_verifier_tests bpftime-verifier)

if (${TEST_LCOV}) 
    target_link_options(bpftime_verifier_tests PRIVATE -lgcov)
    target_link_libraries(bpftime_verifier_tests PRIVATE bpftime-verifier Catch2::Catch2WithMain gcov)
else ()
    target_link_libraries(bpftime_verifier_tests PRIVATE bpftime-verifier Catch2::Catch2WithMain)
endif()
target_include_directories(bpftime_verifier_tests PRIVATE ${BPFTIME_VERIFIER_INCLUDE})
add_test(NAME bpftime_verifier_tests COMMAND bpftime_verifier_tests)

# Ordinary userspace-array JSON transactions. GNU ld wrapping delegates to
# the real verifier registry; no descriptor stub or production fault-injection
# hook is used. The Itanium/libstdc++ symbols require the supported toolchain.
if(BPFTIME_ENABLE_UNIT_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND NOT BUILD_SHARED_LIBS AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles("
        #include <map>
        #ifndef __GLIBCXX__
        #error This test requires libstdc++
        #endif
        int main() { return 0; }
    " BPFTIME_JSON_VERIFIER_TEST_LIBSTDCXX)
    if(BPFTIME_JSON_VERIFIER_TEST_LIBSTDCXX)
        add_executable(bpftime_json_verifier_tests
            test/test_bpftime_json_verifier.cpp
            ${CMAKE_SOURCE_DIR}/tools/bpftimetool/bpftime_shm_json.cpp)
        target_include_directories(bpftime_json_verifier_tests PRIVATE
            "${CMAKE_SOURCE_DIR}/tools/bpftimetool")
        target_compile_definitions(bpftime_json_verifier_tests PRIVATE
            ENABLE_BPFTIME_VERIFIER)
        target_link_libraries(bpftime_json_verifier_tests PRIVATE
            runtime bpftime-verifier Catch2::Catch2WithMain)
        # Keep --wrap calls visible to the linker, including coverage builds.
        set_property(SOURCE test/test_bpftime_json_verifier.cpp
            ${CMAKE_SOURCE_DIR}/tools/bpftimetool/bpftime_shm_json.cpp
            APPEND PROPERTY COMPILE_OPTIONS -fno-lto)
        target_link_options(bpftime_json_verifier_tests PRIVATE
            "-Wl,--wrap=_ZN7bpftime8verifier19get_map_descriptorsEv"
            "-Wl,--wrap=_ZN7bpftime8verifier19set_map_descriptorsERKSt3mapIiNS0_20BpftimeMapDescriptorESt4lessIiESaISt4pairIKiS2_EEE")
        add_test(NAME bpftime_json_verifier_tests COMMAND bpftime_json_verifier_tests)
        set_tests_properties(bpftime_json_verifier_tests PROPERTIES TIMEOUT 60)
    endif()
endif()
