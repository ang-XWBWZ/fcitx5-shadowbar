cmake_minimum_required(VERSION 3.20)

add_library(shadowbar_op_core STATIC
    src/bpe_tokenizer.cpp
    src/config.cpp
    src/translation_cache.cpp
    src/cpu_caps.cpp
    src/pal.cpp
    src/q2_0c.cpp
    src/q6_k.cpp
    src/gguf_loader.cpp
    src/hunyuan_dense.cpp
    src/http_server.cpp
    src/npu_q2_gemm.cpp
    src/thread_pool.cpp
    src/xdna_device.cpp
)
target_include_directories(shadowbar_op_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_features(shadowbar_op_core PUBLIC cxx_std_20)
if(NOT MSVC)
    target_compile_options(shadowbar_op_core PRIVATE -Wall -Wextra -Wpedantic)
endif()
set_target_properties(shadowbar_op_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(shadowbar_op_core PUBLIC
    Threads::Threads
    nlohmann_json::nlohmann_json
)
if(WIN32)
    target_link_libraries(shadowbar_op_core PUBLIC ws2_32 psapi)
endif()

add_executable(shadowbar-hy-engine
    src/main.cpp
)
target_link_libraries(shadowbar-hy-engine PRIVATE shadowbar_op_core)
target_compile_options(shadowbar-hy-engine PRIVATE -Wall -Wextra -Wpedantic)

include(GNUInstallDirs)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/npu/prebuilt")
    add_custom_command(TARGET shadowbar-hy-engine POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/npu/prebuilt"
            "$<TARGET_FILE_DIR:shadowbar-hy-engine>/npu"
        COMMENT "Staging prebuilt XDNA2 NPU firmware artifacts alongside shadowbar-hy-engine"
    )
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/npu/prebuilt/"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/shadowbar/npu"
    )
endif()

install(TARGETS shadowbar-hy-engine
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

if(BUILD_TESTS)
    add_executable(test_dedicated_ops
        tests/test_dedicated_ops.cpp
    )
    target_link_libraries(test_dedicated_ops PRIVATE shadowbar_op_core)
    target_compile_options(test_dedicated_ops PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME shadowbar_dedicated_ops COMMAND test_dedicated_ops)
endif()
