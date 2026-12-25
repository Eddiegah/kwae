cmake_minimum_required(VERSION 3.20)
project(kwae LANGUAGES CXX)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module OPTIONAL_COMPONENTS Development.SABIModule)
execute_process(COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir OUTPUT_STRIP_TRAILING_WHITESPACE
                OUTPUT_VARIABLE nanobind_ROOT COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)
find_package(Threads REQUIRED)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

nanobind_add_module(_engine STABLE_ABI NB_STATIC src/cpp/engine.cpp src/cpp/module.cpp)
target_compile_features(_engine PRIVATE cxx_std_20)
target_link_libraries(_engine PRIVATE Threads::Threads)
if(MSVC)
  target_compile_options(_engine PRIVATE /W4 /permissive- /fp:precise)
  set_source_files_properties(src/cpp/engine.cpp PROPERTIES COMPILE_OPTIONS "/O2")
else()
  # No a * b + c in one rounding: every step must round as in Python.
  target_compile_options(_engine PRIVATE -Wall -Wextra -ffp-contract=off)
  set_source_files_properties(src/cpp/engine.cpp PROPERTIES COMPILE_OPTIONS "-O3")
endif()

install(TARGETS _engine LIBRARY DESTINATION kwae)
