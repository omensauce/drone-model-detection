#pragma once

#include <NvInfer.h>

#include <iostream>
#include <memory>
#include <stdexcept>

class TensorRtLogger final : public nvinfer1::ILogger {
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << message << '\n';
        }
    }
};

template <typename T>
std::unique_ptr<T> checked(T* value, const char* operation) {
    if (value == nullptr) {
        throw std::runtime_error(operation);
    }
    return std::unique_ptr<T>(value);
}
