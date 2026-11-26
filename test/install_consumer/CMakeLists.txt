# Builds against an INSTALLED DirectLUSolvers, the way a user's project does.
# Not part of the main build:
#   cmake --install <dlu build> --prefix <prefix>
#   cmake -S test/install_consumer -B <dir> -DCMAKE_PREFIX_PATH="<prefix>;<eigen prefix>"
#   cmake --build <dir> --config Release
#   ctest --test-dir <dir> -C Release
cmake_minimum_required(VERSION 3.16)
project(dlu_install_consumer LANGUAGES CXX)

find_package(DirectLUSolvers 1.0 CONFIG REQUIRED)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE DirectLUSolvers::DirectLUSolvers)

enable_testing()
add_test(NAME consumer COMMAND consumer)
