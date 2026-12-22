cmake_minimum_required(VERSION 3.16)
project(prevail LANGUAGES CXX)

# Build only the engine. Its top-level project fetches a test framework.
set(engine ${CMAKE_CURRENT_SOURCE_DIR}/../ebpf-verifier)
set(src ${engine}/src)
set(ext ${engine}/external)
file(GLOB sources CONFIGURE_DEPENDS ${src}/*.cpp ${src}/crab/*.cpp
     ${src}/crab_utils/*.cpp ${src}/linux/gpl/*.cpp ${ext}/libbtf/libbtf/*.cpp)
list(REMOVE_ITEM sources ${src}/ebpf_yaml.cpp)
add_library(prevail STATIC bridge.cpp ${sources} ${src}/linux/linux_platform.cpp)
target_compile_features(prevail PRIVATE cxx_std_20)
target_compile_definitions(prevail PRIVATE SIZEOF_VOID_P=8 SIZEOF_LONG=8)
target_include_directories(prevail PRIVATE ${src} ${ext} ${ext}/ELFIO ${ext}/libbtf ${ext}/libbtf/libbtf)
set_target_properties(prevail PROPERTIES POSITION_INDEPENDENT_CODE ON)
