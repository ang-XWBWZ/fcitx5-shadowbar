cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED SHADOWBAR_SQLITE3_TARGET)
    find_package(SQLite3 QUIET)
    if(TARGET SQLite3::SQLite3)
        set(SHADOWBAR_SQLITE3_TARGET SQLite3::SQLite3)
    elseif(TARGET SQLite::SQLite3)
        set(SHADOWBAR_SQLITE3_TARGET SQLite::SQLite3)
    else()
        set(SHADOWBAR_SQLITE3_TARGET "")
    endif()
endif()
if(NOT TARGET ZLIB::ZLIB)
    find_package(ZLIB QUIET)
endif()

add_library(shadowbar_core STATIC
    src/utf8_util.cpp
    src/config.cpp
    src/offline_dict_data.cpp
    src/cache.cpp
    src/sentence_splitter.cpp
    src/translator.cpp
    src/session.cpp
    src/c_api.cpp
)

option(SHADOWBAR_CORE_LOCAL_ONLY "Build shadowbar_core without libcurl dependency" OFF)

target_include_directories(shadowbar_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(shadowbar_core
    PUBLIC
        nlohmann_json::nlohmann_json
        Threads::Threads
)

if(SHADOWBAR_CORE_LOCAL_ONLY)
    target_compile_definitions(shadowbar_core PUBLIC SHADOWBAR_CORE_LOCAL_ONLY=1)
else()
    target_link_libraries(shadowbar_core PUBLIC CURL::libcurl)
endif()

if(SHADOWBAR_SQLITE3_TARGET)
    target_link_libraries(shadowbar_core PRIVATE ${SHADOWBAR_SQLITE3_TARGET})
    target_compile_definitions(shadowbar_core PRIVATE SHADOWBAR_HAS_SQLITE3=1)
endif()

if(TARGET ZLIB::ZLIB)
    target_link_libraries(shadowbar_core PRIVATE ZLIB::ZLIB)
    target_compile_definitions(shadowbar_core PRIVATE SHADOWBAR_HAS_ZLIB=1)
endif()

target_compile_options(shadowbar_core PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(shadowbar_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
