#pragma once

#include <filesystem>
#include <memory>
#include <vector>

struct RgbImage {
    const unsigned char* pixels;
    int width;
    int height;
    int stride;
};

struct Person {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
};

class Detector {
public:
    explicit Detector(const std::filesystem::path& engine_path);
    ~Detector();

    std::vector<Person> detect(const RgbImage& image, float confidence);

private:
    struct Engine;
    std::unique_ptr<Engine> engine_;
};
