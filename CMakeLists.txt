# CMakeLists.txt -- PETER GOWRI
cmake_minimum_required(VERSION 3.10)
project(group17_gnb CXX)

# C++17 unless you choose another one:  cmake .. -DCMAKE_CXX_STANDARD=14
if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT MSVC)
  add_compile_options(-Wall -Wextra)
endif()

include_directories(${CMAKE_SOURCE_DIR}/include)

# Every .cpp in src/ becomes part of the library, so new files are picked up automatically
# (re-run cmake after adding a file).
file(GLOB LIB_SOURCES ${CMAKE_SOURCE_DIR}/src/*.cpp)
add_library(gnb ${LIB_SOURCES})

add_executable(gnb_main examples/main.cpp)
target_link_libraries(gnb_main gnb)

# Tests: every tests/test_*.cpp becomes its own test program
enable_testing()
file(GLOB TEST_SOURCES ${CMAKE_SOURCE_DIR}/tests/test_*.cpp)
foreach(test_src ${TEST_SOURCES})
  get_filename_component(test_name ${test_src} NAME_WE)
  add_executable(${test_name} ${test_src})
  target_link_libraries(${test_name} gnb)
  target_compile_definitions(${test_name} PRIVATE DATA_DIR="${CMAKE_SOURCE_DIR}/examples/data")
  add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()
