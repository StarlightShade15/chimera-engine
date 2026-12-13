# Cross-compile Chimera for x86-64 Linux using Zig's bundled musl toolchain.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

find_program(ZIG_EXECUTABLE NAMES zig REQUIRED)
set(CMAKE_CXX_COMPILER "${ZIG_EXECUTABLE}" CACHE FILEPATH "Zig C++ compiler")
set(CMAKE_CXX_COMPILER_ARG1 "c++ -target x86_64-linux-musl" CACHE STRING "Zig compiler driver and target")
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(CMAKE_EXE_LINKER_FLAGS_INIT "-static")

# Host tools (such as cmake and zig) must be found on the build machine;
# headers and libraries are supplied by Zig for the Linux target.
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
