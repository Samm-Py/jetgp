# The compiled part of jetgp.core. Built by `python -m jetgp.core.build`, which picks the compiler and the output folder.
cmake_minimum_required(VERSION 3.24)
project(jetgp_core LANGUAGES CXX)
include(FetchContent)

option(JETGP_NATIVE "Compile for this machine's processor (turn off for a build that must run elsewhere)" ON)
set(JETGP_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "Where the module goes")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)   # Kokkos goes inside a Python module

# Pinned versions. To use a local copy: -DFETCHCONTENT_SOURCE_DIR_KOKKOS=<folder> (or _SPARROW, _PYBIND11).
FetchContent_Declare(kokkos EXCLUDE_FROM_ALL
  URL https://github.com/kokkos/kokkos/archive/refs/tags/5.3.1.tar.gz
  URL_HASH SHA256=65eee92984a3ea04358a5f3ee8d6c9bde2218319573ce162fc4cf34164d97374)
FetchContent_Declare(sparrow SOURCE_SUBDIR none    # headers only: its own CMake project is not needed
  URL https://github.com/ORNL-MDF/Sparrow/archive/9a3c8f7609e8d59d2a1662ea8805c33401a6b3d6.tar.gz
  URL_HASH SHA256=c1ada191e348edfd3e27f74d018af5b9979ec1a611c51471dc2577e2b4c554e2)
FetchContent_Declare(pybind11 GIT_REPOSITORY https://github.com/pybind/pybind11 GIT_TAG v3.0.4 GIT_SHALLOW ON FIND_PACKAGE_ARGS)

set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "")
set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "")
set(Kokkos_ARCH_NATIVE ${JETGP_NATIVE} CACHE BOOL "" FORCE)
set(PYBIND11_FINDPYTHON ON)
FetchContent_MakeAvailable(kokkos sparrow pybind11)

pybind11_add_module(_core module.cpp)
target_include_directories(_core PRIVATE "${sparrow_SOURCE_DIR}/include")
target_compile_definitions(_core PRIVATE OTI_ENABLE_KOKKOS)
target_compile_options(_core PRIVATE $<$<CXX_COMPILER_ID:GNU>:-Wno-psabi>)
target_link_libraries(_core PRIVATE Kokkos::kokkos)
if(Kokkos_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(_core PRIVATE CUDA::cusolver CUDA::cublas)
endif()
set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${JETGP_OUTPUT_DIR}")
