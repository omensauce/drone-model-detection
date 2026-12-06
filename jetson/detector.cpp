#include "detector.hpp"

#include "../yolo26n/tensorrt.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>

namespace {

constexpr int input_size = 640;
constexpr int plane_size = input_size * input_size;
constexpr int max_detections = 300;
constexpr int row_size = 6;

void cuda_check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

struct FreeGpu {
    void operator()(void* pointer) const { cudaFree(pointer); }
};

std::unique_ptr<void, FreeGpu> gpu_buffer(std::size_t bytes) {
    void* pointer = nullptr;
    cuda_check(cudaMalloc(&pointer, bytes), "cudaMalloc");
    return std::unique_ptr<void, FreeGpu>(pointer);
}

class Stream {
public:
    Stream() { cuda_check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), "cudaStreamCreate"); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    cudaStream_t handle{};
};

bool matches(const nvinfer1::ICudaEngine& engine, const char* tensor,
             nvinfer1::TensorIOMode mode, std::initializer_list<int> shape) {
    const auto dimensions = engine.getTensorShape(tensor);
    return engine.getTensorIOMode(tensor) == mode
        && engine.getTensorDataType(tensor) == nvinfer1::DataType::kFLOAT
        && engine.getTensorFormat(tensor) == nvinfer1::TensorFormat::kLINEAR
        && dimensions.nbDims == static_cast<int>(shape.size())
        && std::equal(shape.begin(), shape.end(), dimensions.d);
}

struct Letterbox {
    float scale;
    int left;
    int top;
};

Letterbox preprocess(const RgbImage& image, std::vector<float>& input) {
    const float scale = std::min(float(input_size) / image.width, float(input_size) / image.height);
    const int width = std::max(1, static_cast<int>(std::nearbyint(image.width * scale)));
    const int height = std::max(1, static_cast<int>(std::nearbyint(image.height * scale)));
    const int left = (input_size - width) / 2;
    const int top = (input_size - height) / 2;

    std::fill(input.begin(), input.end(), 114.f / 255.f);
    for (int y = 0; y < height; ++y) {
        const float sy = std::clamp((y + 0.5f) * image.height / height - 0.5f, 0.f, float(image.height - 1));
        const int y0 = static_cast<int>(sy);
        const int y1 = std::min(y0 + 1, image.height - 1);
        const float dy = sy - y0;
        const auto* row0 = image.pixels + y0 * image.stride;
        const auto* row1 = image.pixels + y1 * image.stride;
        for (int x = 0; x < width; ++x) {
            const float sx = std::clamp((x + 0.5f) * image.width / width - 0.5f, 0.f, float(image.width - 1));
            const int x0 = static_cast<int>(sx);
            const int x1 = std::min(x0 + 1, image.width - 1);
            const float dx = sx - x0;
            const int destination = (y + top) * input_size + x + left;
            for (int channel = 0; channel < 3; ++channel) {
                const float upper = row0[3 * x0 + channel] * (1 - dx) + row0[3 * x1 + channel] * dx;
                const float lower = row1[3 * x0 + channel] * (1 - dx) + row1[3 * x1 + channel] * dx;
                input[channel * plane_size + destination] = std::round(upper * (1 - dy) + lower * dy) / 255.f;
            }
        }
    }
    return {scale, left, top};
}

}  // namespace

struct Detector::Engine {
    explicit Engine(const std::filesystem::path& engine_path) {
        std::ifstream plan(engine_path, std::ios::binary);
        const std::vector<char> bytes((std::istreambuf_iterator<char>(plan)), {});
        if (!plan || bytes.empty()) {
            throw std::runtime_error("Could not read TensorRT engine " + engine_path.string());
        }
        runtime = checked(nvinfer1::createInferRuntime(logger), "createInferRuntime failed");
        engine = checked(runtime->deserializeCudaEngine(bytes.data(), bytes.size()), "deserializeCudaEngine failed");
        if (engine->getNbIOTensors() != 2
            || !matches(*engine, "images", nvinfer1::TensorIOMode::kINPUT, {1, 3, 640, 640})
            || !matches(*engine, "output0", nvinfer1::TensorIOMode::kOUTPUT, {1, 300, 6})) {
            throw std::runtime_error("Expected the fixed-size YOLO26n end-to-end engine from yolo26n/prepare.py");
        }
        context = checked(engine->createExecutionContext(), "createExecutionContext failed");
        if (!context->setTensorAddress("images", gpu_input.get())
            || !context->setTensorAddress("output0", gpu_output.get())) {
            throw std::runtime_error("Could not bind TensorRT tensors");
        }
    }

    TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    std::vector<float> input = std::vector<float>(3 * plane_size);
    std::array<float, max_detections * row_size> output{};
    std::unique_ptr<void, FreeGpu> gpu_input = gpu_buffer(input.size() * sizeof(float));
    std::unique_ptr<void, FreeGpu> gpu_output = gpu_buffer(sizeof(output));
    Stream stream;
};

Detector::Detector(const std::filesystem::path& engine_path)
    : engine_(std::make_unique<Engine>(engine_path)) {}

Detector::~Detector() = default;

std::vector<Person> Detector::detect(const RgbImage& image, float confidence) {
    auto& engine = *engine_;
    const auto letterbox = preprocess(image, engine.input);
    const auto stream = engine.stream.handle;
    cuda_check(cudaMemcpyAsync(engine.gpu_input.get(), engine.input.data(),
                              engine.input.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
               "Copy input to GPU");
    if (!engine.context->enqueueV3(stream)) {
        throw std::runtime_error("TensorRT enqueueV3 failed");
    }
    cuda_check(cudaMemcpyAsync(engine.output.data(), engine.gpu_output.get(), sizeof(engine.output),
                              cudaMemcpyDeviceToHost, stream), "Copy predictions to host");
    cuda_check(cudaStreamSynchronize(stream), "Wait for TensorRT inference");

    const auto x = [&](float value) {
        return std::clamp((value - letterbox.left) / letterbox.scale, 0.f, float(image.width));
    };
    const auto y = [&](float value) {
        return std::clamp((value - letterbox.top) / letterbox.scale, 0.f, float(image.height));
    };

    std::vector<Person> people;
    for (int row = 0; row < max_detections; ++row) {
        const auto* result = engine.output.data() + row * row_size;
        if (!std::all_of(result, result + row_size, [](float value) { return std::isfinite(value); })
            || result[4] <= confidence || result[5] != 0.f) {
            continue;
        }
        const Person person{x(result[0]), y(result[1]), x(result[2]), y(result[3]), result[4]};
        if (person.x2 > person.x1 && person.y2 > person.y1) {
            people.push_back(person);
        }
    }
    return people;
}
