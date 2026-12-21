cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(ann-ip)
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
message(STATUS "CMAKE_MODULE_PATH: ${CMAKE_MODULE_PATH}")

find_package(GUROBI REQUIRED)
find_package(Threads REQUIRED)

file(TO_CMAKE_PATH "${PROJECT_BINARY_DIR}/CMakeLists.txt" LOC_PATH)
if(EXISTS "${LOC_PATH}")
    message(FATAL_ERROR "You cannot build this in a source directory (or any directory with a CMakeLists.txt file). "
                        "Please make a build subdirectory. Feel free to remove CMakeCache.txt and CMakeFiles.")
endif()

# Define o tipo de build como Release por padrão
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# Define o caminho para o LibTorch
set(HOME_DIR $ENV{HOME})
set(CMAKE_PREFIX_PATH "${HOME_DIR}/libtorch")

# Configuração do Torch
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS_RELEASE "-O3") # Garantia de -O3 em modo Release

file(GLOB SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
# Define o executável
add_executable(ann-ip ${SOURCES})
target_link_libraries(ann-ip optimized "${TORCH_LIBRARIES}" "${GUROBI_LIBRARIES}" Threads::Threads)
set_property(TARGET ann-ip PROPERTY CXX_STANDARD 17)
