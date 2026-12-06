# YOLO26n camera inference demo

This repository demonstrates COCO person detection with the same YOLO26n model on two camera setups. The Tello collector runs on a PC and reads the ground station’s JPEG feed. The Jetson Orin NX recorder uses TensorRT and captures RGB and depth from two USB RealSense cameras selected by serial number.

| Directory | Contents |
| --- | --- |
| [`yolo26n/`](yolo26n/) | CPU inference smoke test, ONNX export, and TensorRT engine builder |
| [`tello/`](tello/) | Tello station, supervised hover test, JPEG inference collector, and historical test metadata |
| [`jetson/`](jetson/) | C++ RealSense recorder, TensorRT inference, and ARM64 CMake toolchain file |
| [`realsense/examples/`](realsense/examples/) | Earlier single-camera Python depth and ArUco examples |

## Validate and export YOLO26n

Follow the [YOLO26n setup](yolo26n/README.md) to install the model dependencies, run the six-image smoke test, and export the ONNX graph. The host script writes the checkpoint, ONNX model, and annotated sample results to `downloads/yolo26n/`.

Both collectors use 640 × 640 letterboxed input, class ID 0, and a default confidence threshold of 0.25. The logged `xyxy` boxes use pixel coordinates in the original RGB image. The Jetson engine consumes FP32 RGB NCHW input normalized to [0, 1] and returns FP32 rows in `output0` with shape `[1, 300, 6]`. The engine builder enables FP16 kernels on the Orin GPU.

## Tello collection and test records

Install the model dependencies first, then install `djitellopy==2.5.0` into the same environment. The optional keyboard controller also needs `pygame`. Connect the host to the drone’s Wi-Fi and start the station from the repository root.

```bash
uv pip install --python .venv/bin/python 'djitellopy==2.5.0'
.venv/bin/python tello/autonomous_control.py serve --frame-hz 2
```

Start the detector in another terminal. It reads the latest JPEG, skips repeated and stale frames, saves the original JPEG, and appends a JSONL row with detections and camera timestamps. `--hz` sets the maximum sampling rate and the station’s `--frame-hz` controls its upstream image rate. The station records telemetry separately. `station_monotonic_ns` in a detection row matches `monotonic_ns` in the station’s frame index.

```bash
.venv/bin/python tello/detect.py downloads/yolo26n/yolo26n.onnx \
  --hz 2 --output runs/tello-detector --limit 20
```

The [Tello station and hover test guide](tello/AUTONOMOUS.md) covers the supervised test and station options. [The archived test records](tello/fixtures/) contain two December 5, 2026 hover runs with summaries, commands, telemetry, and frame indexes. Both runs recorded about 15 seconds of hover. The Tello did not acknowledge the landing command in either run. The indexes reference JPEGs from the original recordings. The repository contains metadata only for those runs.

## Jetson cross-compilation

The workspace target is Jetson Orin NX on L4T R36.4.7, with CUDA 12.6 and TensorRT 10.3. On the x86-64 build host, use CMake, Ninja, the Bootlin AArch64 GCC 11.3 toolchain, and a sysroot from the matching Jetson image. The local workspace already has these under the sibling `compiling_exporting_stuff/jetson-sdk/` directory. From elsewhere, point the same variables at your toolchain and sysroot.

```bash
source ../compiling_exporting_stuff/jetson-sdk/env.sh

cmake -S yolo26n -B build/exporter -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/jetson/cmake/jetson-orin.cmake" -DCMAKE_BUILD_TYPE=Release
cmake --build build/exporter

cmake -S jetson -B build/jetson-objects -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/jetson/cmake/jetson-orin.cmake" -DCMAKE_BUILD_TYPE=Release \
  -DREALSENSE_COMPILE_ONLY=ON
cmake --build build/jetson-objects
file build/exporter/yolo26n_build_engine \
  build/jetson-objects/CMakeFiles/realsense_recorder_objects.dir/*.o
```

To link the recorder, include the matching ARM64 `librealsense2.so`, its symlinks, and its library dependencies in the sysroot. CMake searches the ARM64 system library directory and `/usr/local/lib` under the sysroot. For another location, pass the path with `-Drealsense_lib=/absolute/path/to/librealsense2.so`.

```bash
cmake -S jetson -B build/jetson -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/jetson/cmake/jetson-orin.cmake" -DCMAKE_BUILD_TYPE=Release
cmake --build build/jetson
```

The engine builder linked as an AArch64 executable, and the recorder’s two C++ files compiled as AArch64 objects. The available sysroot contains RealSense headers and lacks the ARM64 library, so the recorder executable could not be linked. The Jetson hardware and the two-camera runtime were outside this compile-only check.

## Run on the Jetson after linking

Copy the engine builder, the ONNX export, and the linked recorder to the Jetson. Build the TensorRT plan on that Jetson so TensorRT can select tactics for its installed GPU and runtime. Use the serials from `rs-enumerate-devices`.

```bash
./yolo26n_build_engine yolo26n.onnx yolo26n-fp16.engine
./yolo26n_realsense yolo26n-fp16.engine SERIAL_A SERIAL_B \
  --hz 2 --conf 0.25 --output runs/realsense-test
```

Each camera streams 640 × 480 RGB8 and Z16 depth at 30 frames per second. `--hz` specifies the requested maximum capture and inference rate per camera from 0.01 to 30 Hz. Inference and disk throughput can reduce the actual rate. Each sampling round acquires a frameset from each camera and runs their RGB images through the same engine in sequence. The cameras run independently and the depth images retain their native alignment.

The recorder saves RGB as PPM and depth as 16-bit PGM alongside `detections.jsonl`. Each row includes the camera serial, sequence, frame numbers, host receipt time in Unix nanoseconds, device timestamps and clock domains, and the depth scale in metres per unit. Multiply a raw depth value by `depth_m_per_unit` to convert it to metres. The output directory must be new. Stop with Ctrl+C.

Generated captures, model files, virtual environments, SDKs, and build outputs are Git-ignored.
