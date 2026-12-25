cmake_minimum_required(VERSION 3.24)
get_filename_component(repo "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(bpftime_rocm LANGUAGES C CXX)
    set(standalone ON)
    option(BPFTIME_ENABLE_UNIT_TESTING "Build backend tests" OFF)
    include(options.cmake)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    if(BPFTIME_ENABLE_UNIT_TESTING)
        enable_testing()
    endif()
endif()

include(luthier.cmake)
if(BPFTIME_BUILD_LUTHIER_EXAMPLES)
    add_subdirectory(fixtures luthier-examples)
endif()
if(NOT BPFTIME_ENABLE_ROCM_ATTACH)
    return()
endif()

if(standalone)
    set(SPDLOG_NO_EXCEPTIONS ON)
    set(SPDLOG_NO_THREAD_ID ON)
    set(SPDLOG_INCLUDE "${repo}/third_party/spdlog/include")
    add_subdirectory("${repo}/third_party/spdlog" spdlog EXCLUDE_FROM_ALL)
else()
    list(APPEND attach_register bpftime_rocm_register)
    set(attach_register ${attach_register} PARENT_SCOPE)
    set(attach_exports ${attach_exports} rocprofiler_configure PARENT_SCOPE)
    set(attach_backends bpftime_rocm_attach_impl ${attach_backends} PARENT_SCOPE)
    set(attach_feature rocm PARENT_SCOPE)
    set(attach_callback profiler PARENT_SCOPE)
endif()

set(llvmbpf_dir ${repo}/vm/llvm-jit)
file(GLOB_RECURSE llvmbpf_sources CONFIGURE_DEPENDS
  ${llvmbpf_dir}/compiler/*.rs ${llvmbpf_dir}/compiler/*.toml)

find_program(CARGO_EXECUTABLE cargo REQUIRED)
set(dir ${CMAKE_CURRENT_BINARY_DIR}/compiler)
set(obj ${dir}/compiler.o)
# Keep the compiler's standard library private when a consumer also links Rust.
add_custom_command(OUTPUT ${obj}
  COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS ${CARGO_EXECUTABLE} rustc --manifest-path ${llvmbpf_dir}/compiler/Cargo.toml
    --locked --offline --release --crate-type staticlib --target-dir ${dir}
  COMMAND ${CMAKE_C_COMPILER} -r -nostdlib -Wl,--gc-sections
    -Wl,-u,llvmbpf_emit_with_options,-u,llvmbpf_compiler_free -o ${obj}
    ${dir}/release/libllvmbpf_compiler.a
  # A partial link concatenates embedded bitcode into an invalid module.
  COMMAND ${CMAKE_OBJCOPY} --remove-section=.llvmbc --remove-section=.llvmcmd
    --keep-global-symbol=llvmbpf_emit_with_options
    --keep-global-symbol=llvmbpf_compiler_free ${obj}
  DEPENDS ${llvmbpf_sources} ${llvmbpf_dir}/Cargo.toml ${llvmbpf_dir}/Cargo.lock
  VERBATIM)
add_library(llvmbpf_compiler STATIC ${obj})
set_target_properties(llvmbpf_compiler PROPERTIES LINKER_LANGUAGE C)
target_include_directories(llvmbpf_compiler INTERFACE ${llvmbpf_dir}/include)

# Luthier is built by ExternalProject because its compiler plugins and HIP
# sources require ROCm's compiler. Its LLVM libraries are the same imported
# targets used to parse and link device IR in the attach backend.
# Keep this interface aligned with the pinned LuthierTooling target.
find_package(Threads REQUIRED)
find_package(hsa-runtime64 REQUIRED CONFIG
    PATHS "${BPFTIME_ROCM_ROOT}/lib/cmake/hsa-runtime64" NO_DEFAULT_PATH)
add_library(bpftime_luthier_tooling STATIC IMPORTED GLOBAL)
set_target_properties(bpftime_luthier_tooling PROPERTIES
    IMPORTED_LOCATION "${BPFTIME_LUTHIER_BUILD_DIR}/lib/libLuthierTooling.a")
add_dependencies(bpftime_luthier_tooling bpftime_luthier_backend)
target_link_libraries(bpftime_luthier_tooling INTERFACE
    ${CMAKE_DL_LIBS} Threads::Threads hsa-runtime64::hsa-runtime64
    LLVMAMDGPUAsmParser LLVMAMDGPUDesc LLVMAMDGPUDisassembler LLVMAMDGPUInfo
    LLVMAMDGPUTargetMCA LLVMAMDGPUUtils LLVMAMDGPUCodeGen
    LLVMSymbolize LLVMDebugInfoDWARF LLVMCodeGenTypes LLVMMC LLVMMCA
    LLVMMCDisassembler LLVMObject LLVMSupport LLVMTarget LLVMTargetParser
    LLVMTransformUtils LLVMBitReader LLVMAnalysis LLVMAsmPrinter LLVMCore
    LLVMPasses LLVMCodeGen LLVMLinker LLVMIRReader)

add_library(
    bpftime_rocm_attach_impl STATIC
    rocm_attach_impl.cpp
    rocm_register.cpp
    rocm_profiler.cpp
    rocm_instrumentation.cpp
    rocm_ebpf_compiler.cpp
    rocm_helper_channel.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/rocm_device_helpers.inc"
)

add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/rocm_device_helpers.bc"
    COMMAND "${BPFTIME_ROCM_ROOT}/lib/llvm/bin/clang++" -x hip
      --cuda-device-only "--offload-arch=${BPFTIME_LUTHIER_ARCH}"
      "--rocm-path=${BPFTIME_ROCM_ROOT}" "--hip-path=${BPFTIME_ROCM_ROOT}"
      -O2 -emit-llvm -c "${CMAKE_CURRENT_SOURCE_DIR}/device_helpers.hip"
      -o "${CMAKE_CURRENT_BINARY_DIR}/rocm_device_helpers.bc"
    DEPENDS device_helpers.hip rocm_channel_abi.hpp VERBATIM)
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/rocm_device_helpers.inc"
    COMMAND "${CMAKE_COMMAND}"
      "-DINPUT=${CMAKE_CURRENT_BINARY_DIR}/rocm_device_helpers.bc"
      "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/rocm_device_helpers.inc"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_bitcode.cmake"
    DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/rocm_device_helpers.bc" embed_bitcode.cmake
    VERBATIM)
target_compile_definitions(bpftime_rocm_attach_impl PRIVATE
    BPFTIME_ROCM_HELPER_ARCH="${BPFTIME_LUTHIER_ARCH}")

target_include_directories(bpftime_rocm_attach_impl
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${repo}/vm/vm-core/include"
    PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${repo}/runtime/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/luthier/include" "${BPFTIME_LUTHIER_BUILD_DIR}/include")
target_include_directories(bpftime_rocm_attach_impl SYSTEM PRIVATE
    "${BPFTIME_ROCM_ROOT}/include" "${BPFTIME_ROCM_ROOT}/lib/llvm/include")
target_link_directories(bpftime_rocm_attach_impl PUBLIC "${BPFTIME_ROCM_ROOT}/lib")
target_link_libraries(bpftime_rocm_attach_impl
    PUBLIC spdlog::spdlog
    PRIVATE llvmbpf_compiler LLVMAsmParser rocm-core amdhip64 "$<LINK_LIBRARY:WHOLE_ARCHIVE,bpftime_luthier_tooling>")
target_compile_definitions(bpftime_rocm_attach_impl PRIVATE AMD_INTERNAL_BUILD __HIP_PLATFORM_AMD__=1)
target_compile_features(bpftime_rocm_attach_impl PRIVATE cxx_std_23)
target_compile_options(bpftime_rocm_attach_impl PRIVATE -fno-exceptions)
if(NOT LLVM_ENABLE_RTTI)
    target_compile_options(bpftime_rocm_attach_impl PRIVATE -fno-rtti)
endif()

# Keep the static LLVM instance separate from COMGR's shared one.
target_link_options(bpftime_rocm_attach_impl INTERFACE -Wl,--exclude-libs,ALL
    -Wl,-z,defs -Wl,-z,start-stop-visibility=hidden)

if(BPFTIME_ENABLE_UNIT_TESTING)
    add_subdirectory(test)
endif()
