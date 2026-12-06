cmake_minimum_required(VERSION 3.22)
project(yolo26n_realsense LANGUAGES CXX)

option(REALSENSE_COMPILE_ONLY "Build ARM64 objects without linking a recorder" OFF)
set(jetson_lib "${CMAKE_SYSROOT}/usr/lib/aarch64-linux-gnu")
set(jetson_cuda "${CMAKE_SYSROOT}/usr/local/cuda-12.6/targets/aarch64-linux")
find_path(realsense_include NAMES librealsense2/rs.hpp
    PATHS "${CMAKE_SYSROOT}/usr/include" "${CMAKE_SYSROOT}/usr/local/include"
    NO_DEFAULT_PATH REQUIRED)

add_library(realsense_recorder_objects OBJECT recorder.cpp detector.cpp)
target_compile_features(realsense_recorder_objects PRIVATE cxx_std_17)
target_compile_options(realsense_recorder_objects PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(realsense_recorder_objects SYSTEM PRIVATE
    "${CMAKE_SYSROOT}/usr/include/aarch64-linux-gnu"
    "${jetson_cuda}/include" "${realsense_include}")

if(NOT REALSENSE_COMPILE_ONLY)
    find_library(realsense_lib NAMES realsense2
        PATHS "${jetson_lib}" "${CMAKE_SYSROOT}/usr/local/lib"
        "${CMAKE_SYSROOT}/usr/local/lib/aarch64-linux-gnu"
        NO_DEFAULT_PATH REQUIRED)
    find_library(tensorrt_lib NAMES nvinfer PATHS "${jetson_lib}" NO_DEFAULT_PATH REQUIRED)
    find_library(cuda_runtime NAMES cudart PATHS "${jetson_cuda}/lib" NO_DEFAULT_PATH REQUIRED)
    add_executable(yolo26n_realsense)
    target_link_libraries(yolo26n_realsense PRIVATE
        realsense_recorder_objects "${realsense_lib}" "${tensorrt_lib}" "${cuda_runtime}")
    target_link_options(yolo26n_realsense PRIVATE
        "LINKER:-rpath-link,${jetson_lib}/nvidia"
        "LINKER:-rpath-link,${jetson_cuda}/lib"
        "LINKER:-rpath-link,${CMAKE_SYSROOT}/usr/local/lib"
        "LINKER:-rpath-link,${CMAKE_SYSROOT}/lib/aarch64-linux-gnu")
    set_target_properties(yolo26n_realsense PROPERTIES SKIP_BUILD_RPATH TRUE)
endif()
