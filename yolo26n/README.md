# YOLO26n validation and Jetson export

Run these commands from the workspace root on the x86-64 host. The script checks that the [official Ultralytics checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) stores FP16 weights. The expected-positive images are the Ultralytics bus and Zidane samples and the scikit-image astronaut. The expected-negative images are the scikit-image cat, coffee and motorcycle samples.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cpu \
  'torch==2.9.1' 'torchvision==0.24.1'
uv pip install --python .venv/bin/python 'ultralytics==8.4.0' 'onnx>=1.15,<2' 'onnxruntime>=1.20,<2'
.venv/bin/python yolo26n/prepare.py
```

If Python's certificate store fails to verify the sample downloads on this host, run the script with `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` to use the system bundle.

The script prints per-image person counts at confidence 0.25 and saves annotated images under `downloads/yolo26n/results/`. It verifies expected presence or absence and compares CPU results from FP32 PyTorch, native FP16 PyTorch, and FP32 ONNX Runtime. It exports ONNX opset 17 with batch 1 and a fixed 640 × 640 input. The FP32 graph lets TensorRT select FP16 kernels while retaining FP32 inputs and outputs. Its input is `images`, an RGB tensor in NCHW layout normalized to [0, 1] after letterboxing. The end-to-end `output0` contains rows of `[x1, y1, x2, y2, score, class]` in model-input coordinates. Filter by score and class ID 0 for person detections.

Set up the [ARM64 toolchain and Orin NX sysroot](../README.md#jetson-cross-compilation) before building the converter. Run it on the board, where TensorRT can select tactics using the target GPU. The converter writes a raw TensorRT plan that `trtexec` can load.

```bash
cmake -S yolo26n -B build/exporter -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/jetson/cmake/jetson-orin.cmake" -DCMAKE_BUILD_TYPE=Release
cmake --build build/exporter
```

Copy `build/exporter/yolo26n_build_engine` and `downloads/yolo26n/yolo26n.onnx` to the same directory on the Jetson. From that directory, run the converter and check that TensorRT can load and execute the engine.

```bash
./yolo26n_build_engine yolo26n.onnx yolo26n-fp16.engine
/usr/src/tensorrt/bin/trtexec --loadEngine=yolo26n-fp16.engine
```

The `trtexec` command checks engine loading and execution with generated inputs. The host script performs the person-detection smoke test on real images.
