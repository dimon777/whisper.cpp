cmake_minimum_required(VERSION 3.14)

set(TARGET stream-websocket)

include(FetchContent)

# ---------------------------------------------------------------------------
# Asio  (standalone, header-only — required by Crow)
# ---------------------------------------------------------------------------
FetchContent_Declare(
    asio
    GIT_REPOSITORY https://github.com/chriskohlhoff/asio.git
    GIT_TAG        asio-1-30-2
)
FetchContent_MakeAvailable(asio)

# Expose the include path so Crow's FindAsio.cmake can find it
set(ASIO_INCLUDE_DIR ${asio_SOURCE_DIR}/asio/include CACHE PATH "ASIO include dir" FORCE)

# ---------------------------------------------------------------------------
# Crow  (C++ micro web-framework with WebSocket support)
# ---------------------------------------------------------------------------
set(CROW_DEPS_FETCH ON CACHE BOOL "Fetch Crow dependencies")

FetchContent_Declare(
    Crow
    GIT_REPOSITORY https://github.com/CrowCpp/Crow.git
    GIT_TAG        v1.2.0
)
FetchContent_MakeAvailable(Crow)

# ---------------------------------------------------------------------------
# Build the stream-websocket executable
# ---------------------------------------------------------------------------
add_executable(${TARGET} stream_websocket.cpp)

target_include_directories(${TARGET} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASIO_INCLUDE_DIR}
)

target_link_libraries(${TARGET} PRIVATE
    common
    whisper
    Threads::Threads
    Crow::Crow
)

if (MSVC)
    target_compile_options(${TARGET} PRIVATE /utf-8)
endif()
