#include "tensorrt.hpp"

#include <NvOnnxParser.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>

int main(int argc, char** argv) try {
    if (argc != 3) {
        std::cerr << "Usage: yolo26n_build_engine MODEL.onnx OUTPUT.engine\n";
        return 2;
    }

    TensorRtLogger logger;
    auto builder = checked(nvinfer1::createInferBuilder(logger), "createInferBuilder failed");
    if (!builder->platformHasFastFp16()) {
        throw std::runtime_error("This GPU does not report fast FP16 support");
    }
    auto network = checked(builder->createNetworkV2(0), "createNetworkV2 failed");
    auto parser = checked(nvonnxparser::createParser(*network, logger), "createParser failed");
    if (!parser->parseFromFile(argv[1], static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        throw std::runtime_error("TensorRT could not parse the ONNX graph");
    }
    auto config = checked(builder->createBuilderConfig(), "createBuilderConfig failed");
    config->setFlag(nvinfer1::BuilderFlag::kFP16);
    auto plan = checked(builder->buildSerializedNetwork(*network, *config), "buildSerializedNetwork failed");

    const std::filesystem::path output(argv[2]);
    const std::filesystem::path partial = output.string() + ".partial-" + std::to_string(getpid());
    std::ofstream file(partial, std::ios::binary | std::ios::trunc);
    file.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    file.close();
    if (!file) {
        throw std::runtime_error("Could not write serialized engine to " + partial.string());
    }
    std::filesystem::rename(partial, output);
    std::cout << "Wrote " << output << " (" << plan->size() << " bytes)\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
