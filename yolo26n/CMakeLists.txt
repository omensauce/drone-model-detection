cmake_minimum_required(VERSION 3.22)
project(yolo26n_build_engine LANGUAGES CXX)

set(jetson_lib "${CMAKE_SYSROOT}/usr/lib/aarch64-linux-gnu")
set(jetson_cuda "${CMAKE_SYSROOT}/usr/local/cuda-12.6/targets/aarch64-linux")
find_library(tensorrt_lib NAMES nvinfer PATHS "${jetson_lib}" NO_DEFAULT_PATH REQUIRED)
find_library(onnx_parser_lib NAMES nvonnxparser PATHS "${jetson_lib}" NO_DEFAULT_PATH REQUIRED)

add_executable(yolo26n_build_engine build_engine.cpp)
target_compile_features(yolo26n_build_engine PRIVATE cxx_std_17)
target_include_directories(yolo26n_build_engine SYSTEM PRIVATE
    "${CMAKE_SYSROOT}/usr/include/aarch64-linux-gnu"
    "${jetson_cuda}/include")
target_link_libraries(yolo26n_build_engine PRIVATE "${onnx_parser_lib}" "${tensorrt_lib}")
target_link_options(yolo26n_build_engine PRIVATE
    "LINKER:-rpath-link,${jetson_lib}/nvidia"
    "LINKER:-rpath-link,${jetson_cuda}/lib")
set_target_properties(yolo26n_build_engine PROPERTIES SKIP_BUILD_RPATH TRUE)
