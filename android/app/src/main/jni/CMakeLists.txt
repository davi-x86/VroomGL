cmake_minimum_required(VERSION 3.22.1)
project(vroomgl_android LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(RL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../..")
if(DEFINED ENV{SDL2_DIR} AND NOT "$ENV{SDL2_DIR}" STREQUAL "")
    set(SDL2_SRC "$ENV{SDL2_DIR}")
else()
    set(SDL2_SRC "$ENV{HOME}/.local/opt/android-tools/SDL2-2.30.11")
endif()

# Build SDL2 shared library for Android
set(SDL_SHARED ON CACHE BOOL "" FORCE)
set(SDL_STATIC OFF CACHE BOOL "" FORCE)
set(SDL_TEST OFF CACHE BOOL "" FORCE)
add_subdirectory("${SDL2_SRC}" "${CMAKE_CURRENT_BINARY_DIR}/SDL2")

# Collect vroomGL sources from existing modules
include("${RL_ROOT}/src/math/sources.cmake")
include("${RL_ROOT}/src/physics/sources.cmake")
include("${RL_ROOT}/src/ai/sources.cmake")
include("${RL_ROOT}/src/game/sources.cmake")
include("${RL_ROOT}/src/app/sources.cmake")

set(VROOM_SOURCES "")
foreach(rel
    ${RL_MATH_SOURCES}
    ${RL_PHYSICS_SOURCES}
    ${RL_AI_SOURCES}
    ${RL_GAME_SOURCES}
    ${RL_PLATFORM_SOURCES}
    src/bridge/rl_nn_policy.cpp
)
    list(APPEND VROOM_SOURCES "${RL_ROOT}/${rel}")
endforeach()

add_library(main SHARED ${VROOM_SOURCES})

target_include_directories(main PRIVATE
    "${RL_ROOT}/src"
    "${RL_ROOT}/third_party"
    "${SDL2_SRC}/include"
)

target_compile_definitions(main PRIVATE
    RL_HAS_LIBPNG=0
)

target_compile_options(main PRIVATE
    -O3
    -Wall
    -Wextra
)

target_link_libraries(main PRIVATE
    SDL2
    GLESv3
    EGL
    android
    log
    dl
    m
)
