cmake_minimum_required(VERSION 3.26)
project(vokie LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Vulkan REQUIRED)

set(VKSLANG_BUILD_DEMOS OFF CACHE BOOL "" FORCE)
set(VKSLANG_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/vkslang)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vkslang/cmake")
include(build_slots)
include(slang)

add_slang_library(vokie_shaders ROOT "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
add_kernel(vokie_shaders gemv_f32)

add_executable(gemv_test src/gemv_test.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(gemv_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
target_link_libraries(gemv_test PRIVATE vkslang::vkrt vokie_shaders)