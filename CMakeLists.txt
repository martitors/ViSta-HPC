cmake_minimum_required(VERSION 3.18)
project(ms_ops LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# -----------------------------------------------------------------------
# pybind11
# -----------------------------------------------------------------------
find_package(pybind11 QUIET)
if (NOT pybind11_FOUND)
    execute_process(
        COMMAND python3 -c "import pybind11; print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
    find_package(pybind11 REQUIRED)
endif()

# -----------------------------------------------------------------------
# OpenMP (required)
# -----------------------------------------------------------------------
find_package(OpenMP REQUIRED)

pybind11_add_module(ms_ops src/ms_ops.cpp)
target_compile_options(ms_ops PRIVATE -O3)
target_link_libraries(ms_ops PRIVATE OpenMP::OpenMP_CXX)
target_include_directories(ms_ops PRIVATE ${CMAKE_SOURCE_DIR}/src)

# -----------------------------------------------------------------------
# Install the compiled module
# -----------------------------------------------------------------------
# pip install . (scikit-build-core): into the wheel; cmake --install: into
# vista/ of this checkout
if(SKBUILD)
    install(TARGETS ms_ops LIBRARY DESTINATION vista)
else()
    install(TARGETS ms_ops LIBRARY DESTINATION ${CMAKE_SOURCE_DIR}/vista)
endif()
