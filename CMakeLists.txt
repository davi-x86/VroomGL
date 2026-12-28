cmake_minimum_required(VERSION 3.22)

project(rocketleague_clone LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(RL_ENABLE_NATIVE_OPT "Enable -march=native in Release builds" ON)
option(RL_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(RL_HEADLESS_ONLY "Build only headless rl_physics, rl_physics_c, and rl_bridge_tests without SDL2/OpenGL" OFF)
set(RL_SDL2_ROOT "" CACHE PATH "Optional explicit SDL2 prefix (e.g. MinGW x86_64 SDK)")
set(RL_KHRONOS_INCLUDE "" CACHE PATH "Optional Khronos GL/glcorearb.h include root")

if(NOT RL_HEADLESS_ONLY)
    if(WIN32 AND RL_SDL2_ROOT)
        add_library(SDL2::SDL2 SHARED IMPORTED)
        set_target_properties(SDL2::SDL2 PROPERTIES
            IMPORTED_IMPLIB "${RL_SDL2_ROOT}/lib/libSDL2.dll.a"
            INTERFACE_INCLUDE_DIRECTORIES "${RL_SDL2_ROOT}/include"
            INTERFACE_COMPILE_DEFINITIONS "SDL_MAIN_HANDLED"
        )
        set(SDL2_INCLUDE_DIRS "${RL_SDL2_ROOT}/include")
        add_library(OpenGL::GL INTERFACE IMPORTED)
        set_target_properties(OpenGL::GL PROPERTIES INTERFACE_LINK_LIBRARIES "opengl32")
        set(PNG_FOUND FALSE)
    else()
        find_package(SDL2 REQUIRED)
        find_package(OpenGL REQUIRED)
        find_package(PNG QUIET)
    endif()
endif()

add_library(rl_build_options INTERFACE)
target_compile_features(rl_build_options INTERFACE cxx_std_20)
target_compile_options(rl_build_options INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    $<$<CONFIG:Release>:-O3>
)

if(RL_ENABLE_NATIVE_OPT)
    target_compile_options(rl_build_options INTERFACE
        $<$<CONFIG:Release>:-march=native>
    )
endif()

if(RL_ENABLE_SANITIZERS)
    target_compile_options(rl_build_options INTERFACE
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
        -g
    )
    target_link_options(rl_build_options INTERFACE
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
        -g
    )
endif()

add_library(rl_core INTERFACE)
target_include_directories(rl_core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(rl_core INTERFACE rl_build_options)

set(RL_MATH_SOURCES "")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/math/sources.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/src/math/sources.cmake")
endif()

set(RL_PHYSICS_SOURCES "")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/physics/sources.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/src/physics/sources.cmake")
endif()

set(RL_AI_SOURCES "")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/ai/sources.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/src/ai/sources.cmake")
endif()

set(RL_GAME_SOURCES "")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/game/sources.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/src/game/sources.cmake")
endif()

set(RL_PLATFORM_SOURCES "")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/app/sources.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/src/app/sources.cmake")
endif()

set(RL_BRIDGE_SOURCES "")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bridge/sources.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/src/bridge/sources.cmake")
endif()

if(RL_MATH_SOURCES OR RL_PHYSICS_SOURCES)
    add_library(rl_physics STATIC ${RL_MATH_SOURCES} ${RL_PHYSICS_SOURCES})
    set_target_properties(rl_physics PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(rl_physics PUBLIC rl_core)
else()
    add_library(rl_physics INTERFACE)
    target_link_libraries(rl_physics INTERFACE rl_core)
endif()

if(RL_BRIDGE_SOURCES)
    add_library(rl_physics_c SHARED ${RL_BRIDGE_SOURCES} ${RL_AI_SOURCES} src/game/kickoffs.cpp)
    target_compile_definitions(rl_physics_c PRIVATE RL_PHYSICS_C_EXPORTS)
    target_link_libraries(rl_physics_c PRIVATE rl_physics rl_core)
endif()

if(RL_AI_SOURCES)
    set(RL_AI_ALL_SOURCES ${RL_AI_SOURCES})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bridge/rl_nn_policy.cpp")
        list(APPEND RL_AI_ALL_SOURCES src/bridge/rl_nn_policy.cpp)
    endif()
    add_library(rl_ai STATIC ${RL_AI_ALL_SOURCES})
    target_link_libraries(rl_ai PUBLIC rl_physics rl_core)
else()
    add_library(rl_ai INTERFACE)
    target_link_libraries(rl_ai INTERFACE rl_physics rl_core)
endif()

if(RL_GAME_SOURCES)
    add_library(rl_game STATIC ${RL_GAME_SOURCES})
    target_link_libraries(rl_game PUBLIC rl_ai rl_physics rl_core)
else()
    add_library(rl_game INTERFACE)
    target_link_libraries(rl_game INTERFACE rl_ai rl_physics rl_core)
endif()

if(NOT RL_HEADLESS_ONLY)
    set(RL_PLATFORM_LIB_SOURCES ${RL_PLATFORM_SOURCES})
    list(FILTER RL_PLATFORM_LIB_SOURCES EXCLUDE REGEX "(^|/)src/app/main\\.cpp$")

    if(RL_PLATFORM_LIB_SOURCES)
        add_library(rl_platform STATIC ${RL_PLATFORM_LIB_SOURCES})
        target_include_directories(rl_platform PUBLIC ${SDL2_INCLUDE_DIRS})
        if(RL_KHRONOS_INCLUDE)
            target_include_directories(rl_platform PUBLIC "${RL_KHRONOS_INCLUDE}")
        endif()
        target_link_libraries(rl_platform PUBLIC
            rl_game
            rl_ai
            rl_physics
            rl_core
            SDL2::SDL2
            OpenGL::GL
            ${CMAKE_DL_LIBS}
        )
        if(PNG_FOUND)
            target_link_libraries(rl_platform PUBLIC PNG::PNG)
            target_compile_definitions(rl_platform PUBLIC RL_HAS_LIBPNG=1)
        else()
            target_compile_definitions(rl_platform PUBLIC RL_HAS_LIBPNG=0)
        endif()
    else()
        add_library(rl_platform INTERFACE)
        target_include_directories(rl_platform INTERFACE ${SDL2_INCLUDE_DIRS})
        target_link_libraries(rl_platform INTERFACE
            rl_game
            rl_ai
            rl_physics
            rl_core
            SDL2::SDL2
            OpenGL::GL
            ${CMAKE_DL_LIBS}
        )
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/app/main.cpp")
        add_executable(rocketleague_clone src/app/main.cpp)
        target_link_libraries(rocketleague_clone PRIVATE rl_platform)
        if(MINGW)
            target_link_options(rocketleague_clone PRIVATE
                -mwindows
                -static-libgcc
                -static-libstdc++
                -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
            )
            target_link_libraries(rl_platform PUBLIC ws2_32)
        elseif(WIN32)
            target_link_libraries(rl_platform PUBLIC ws2_32)
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/takumi_preview.cpp")
        add_executable(rl_takumi_preview tools/takumi_preview.cpp)
        target_link_libraries(rl_takumi_preview PRIVATE rl_platform)
    endif()

    add_executable(rl_tests tests/test_main.cpp)
    foreach(RL_TEST_SRC
        tests/alloc_counter.cpp
        tests/test_physics.cpp
        tests/test_ai.cpp
        tests/test_game.cpp
        tests/test_platform.cpp
    )
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${RL_TEST_SRC}")
            target_sources(rl_tests PRIVATE "${RL_TEST_SRC}")
        endif()
    endforeach()
    target_link_libraries(rl_tests PRIVATE rl_platform)
endif()

if(TARGET rl_physics_c AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_bridge.cpp")
    add_executable(rl_bridge_tests
        tests/test_main.cpp
        tests/alloc_counter.cpp
        tests/test_bridge.cpp
    )
    target_link_libraries(rl_bridge_tests PRIVATE rl_physics_c rl_physics rl_core)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_physics.cpp")
    add_executable(rl_bench tests/bench_physics.cpp)
    target_link_libraries(rl_bench PRIVATE rl_game rl_ai rl_physics rl_core)
endif()
