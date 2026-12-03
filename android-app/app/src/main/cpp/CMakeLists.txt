cmake_minimum_required(VERSION 3.22)
project(shadowbar_android LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../.." ABSOLUTE)
set(THIRD_PARTY_DIR "${REPO_ROOT}/android-app/third_party" CACHE PATH "Staged third-party dependencies")

find_package(Threads REQUIRED)

# 1. nlohmann_json (staged by scripts/prepare_third_party.sh or system package)
if(EXISTS "${THIRD_PARTY_DIR}/nlohmann_json/CMakeLists.txt")
    set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
    add_subdirectory("${THIRD_PARTY_DIR}/nlohmann_json" nlohmann_json_build EXCLUDE_FROM_ALL)
else()
    find_package(nlohmann_json REQUIRED)
endif()

# 2. ShadowBar core (local-only mode without libcurl)
set(SHADOWBAR_CORE_LOCAL_ONLY ON CACHE BOOL "" FORCE)
add_subdirectory("${REPO_ROOT}/core" core_build EXCLUDE_FROM_ALL)

# 3. ShadowBar dedicated ARM64/x86 CPU specialized engine (`shadowbar_op_core`)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory("${REPO_ROOT}/dedicated-engine" dedicated_engine_build EXCLUDE_FROM_ALL)

# 4. Patched llama.cpp (PR #22836 Q2_0C + general GGUF + GGML_VULKAN)
set(LLAMA_CPP_DIR "${THIRD_PARTY_DIR}/llama.cpp" CACHE PATH "Path to sjl623/llama.cpp checkout")
option(SHADOWBAR_ANDROID_VULKAN "Enable GGML_VULKAN in llama.cpp" ON)

if(EXISTS "${THIRD_PARTY_DIR}/vk-prefix/include/vulkan/vulkan.hpp")
    set(Vulkan_INCLUDE_DIR "${THIRD_PARTY_DIR}/vk-prefix/include" CACHE PATH "" FORCE)
endif()
if(EXISTS "${THIRD_PARTY_DIR}/vk-prefix/share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake")
    set(SPIRV-Headers_DIR "${THIRD_PARTY_DIR}/vk-prefix/share/cmake/SPIRV-Headers" CACHE PATH "" FORCE)
    list(APPEND CMAKE_PREFIX_PATH "${THIRD_PARTY_DIR}/vk-prefix")
endif()
if(ANDROID)
    # Allow host glslc + staged vk-prefix headers/SPIRV-Headers to be discovered during NDK cross-build
    find_program(HOST_GLSLC_EXECUTABLE glslc NO_CMAKE_FIND_ROOT_PATH)
    if(HOST_GLSLC_EXECUTABLE)
        set(Vulkan_GLSLC_EXECUTABLE "${HOST_GLSLC_EXECUTABLE}" CACHE FILEPATH "" FORCE)
    endif()
    set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)
endif()

set(SHADOWBAR_EXTRA_LIBS "")
set(SHADOWBAR_LLAMA_DEFS "")

if(EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(GGML_VULKAN ${SHADOWBAR_ANDROID_VULKAN} CACHE BOOL "" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
    add_subdirectory("${LLAMA_CPP_DIR}" llama_build EXCLUDE_FROM_ALL)
    list(APPEND SHADOWBAR_EXTRA_LIBS llama)
    list(APPEND SHADOWBAR_LLAMA_DEFS SHADOWBAR_HAS_LLAMA_VULKAN=1)
else()
    message(WARNING "llama.cpp not found at ${LLAMA_CPP_DIR}; building CPU-only JNI stub for Vulkan backend. Run android-app/scripts/prepare_third_party.sh first.")
endif()

add_library(shadowbar_android SHARED
    shadowbar_jni.cpp
    llama_vk_engine.cpp
    wake_gateway.cpp
)

target_compile_definitions(shadowbar_android PRIVATE ${SHADOWBAR_LLAMA_DEFS})
target_include_directories(shadowbar_android PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(shadowbar_android PRIVATE
    shadowbar_op_core
    shadowbar_core
    ${SHADOWBAR_EXTRA_LIBS}
)

if(ANDROID)
    find_library(ANDROID_LOG_LIB log)
    find_library(ANDROID_LIB android)
    find_library(ANDROID_VULKAN_LIB vulkan)
    target_link_libraries(shadowbar_android PRIVATE
        ${ANDROID_LOG_LIB}
        ${ANDROID_LIB}
    )
    if(ANDROID_VULKAN_LIB)
        target_link_libraries(shadowbar_android PRIVATE ${ANDROID_VULKAN_LIB})
    endif()
else()
    find_package(JNI REQUIRED)
    find_package(Vulkan QUIET)
    target_include_directories(shadowbar_android PRIVATE ${JNI_INCLUDE_DIRS})
    if(Vulkan_FOUND)
        target_link_libraries(shadowbar_android PRIVATE Vulkan::Vulkan)
    endif()
endif()
