cmake_minimum_required(VERSION 3.16)
project(inspection_window LANGUAGES CXX)

find_package(PkgConfig REQUIRED)
pkg_check_modules(WEBKIT REQUIRED IMPORTED_TARGET webkit2gtk-4.1)
add_executable(inspection_window window.cpp)
target_compile_features(inspection_window PRIVATE cxx_std_17)
target_compile_options(inspection_window PRIVATE -Wall -Wextra)
target_link_libraries(inspection_window PRIVATE PkgConfig::WEBKIT)
