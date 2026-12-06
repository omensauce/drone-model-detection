#include "detector.hpp"

#include <librealsense2/rs.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr int width = 640;
constexpr int height = 480;
constexpr int camera_fps = 30;
constexpr char usage[] =
    "Usage: yolo26n_realsense ENGINE SERIAL_A SERIAL_B [--hz RATE] [--conf SCORE] [--output DIR]\n"
    "Defaults: --hz 1 --conf 0.25 --output runs/realsense (must be a new directory)";

volatile std::sig_atomic_t stopping = 0;

void stop(int) {
    stopping = 1;
}

struct Options {
    fs::path engine;
    std::array<std::string, 2> serials;
    fs::path output = "runs/realsense";
    double hz = 1;
    float confidence = 0.25f;
};

double number(const std::string& value, const char* option, double minimum, double maximum) {
    std::size_t end = 0;
    const double parsed = std::stod(value, &end);
    if (end != value.size() || !std::isfinite(parsed) || parsed < minimum || parsed > maximum) {
        throw std::runtime_error(std::string(option) + " value out of range: " + value);
    }
    return parsed;
}

Options parse(int argc, char** argv) {
    if (argc < 4 || (argc - 4) % 2 != 0) {
        throw std::runtime_error(usage);
    }
    Options options{argv[1], {argv[2], argv[3]}};
    if (options.serials[0] == options.serials[1]) {
        throw std::runtime_error("Provide two distinct camera serial numbers");
    }
    for (const auto& serial : options.serials) {
        if (serial.empty() || serial.find_first_not_of(
                "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_") != std::string::npos) {
            throw std::runtime_error("Invalid camera serial number");
        }
    }
    for (int i = 4; i < argc; i += 2) {
        const std::string flag = argv[i];
        const std::string value = argv[i + 1];
        if (flag == "--hz") {
            options.hz = number(value, "--hz", 0.01, camera_fps);
        } else if (flag == "--conf") {
            options.confidence = static_cast<float>(number(value, "--conf", 0, 1));
        } else if (flag == "--output") {
            options.output = value;
        } else {
            throw std::runtime_error("Invalid option: " + flag);
        }
    }
    return options;
}

class Camera {
public:
    Camera(rs2::context& context, const std::string& serial) : pipeline_(context) {
        rs2::config config;
        config.enable_device(serial);
        config.enable_stream(RS2_STREAM_COLOR, width, height, RS2_FORMAT_RGB8, camera_fps);
        config.enable_stream(RS2_STREAM_DEPTH, width, height, RS2_FORMAT_Z16, camera_fps);
        pipeline_.start(config);
    }

    rs2::frameset capture() {
        return pipeline_.wait_for_frames(2000);
    }

private:
    rs2::pipeline pipeline_;
};

void save_rgb(const fs::path& path, const RgbImage& image) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << "P6\n" << image.width << ' ' << image.height << "\n255\n";
    for (int y = 0; y < image.height; ++y) {
        file.write(reinterpret_cast<const char*>(image.pixels + y * image.stride), 3 * image.width);
    }
    file.close();
}

void save_depth(const fs::path& path, const rs2::depth_frame& depth) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << "P5\n" << depth.get_width() << ' ' << depth.get_height() << "\n65535\n";
    const auto* data = static_cast<const char*>(depth.get_data());
    const auto stride = depth.get_stride_in_bytes();
    std::vector<char> row(2 * depth.get_width());
    for (int y = 0; y < depth.get_height(); ++y) {
        const auto* pixels = data + y * stride;
        for (std::size_t x = 0; x < row.size(); x += 2) {
            // RealSense Z16 is little-endian. 16-bit PGM stores the high byte first.
            row[x] = pixels[x + 1];
            row[x + 1] = pixels[x];
        }
        file.write(row.data(), row.size());
    }
    file.close();
}

struct Capture {
    rs2::frameset frames;
    std::chrono::system_clock::time_point host_time = std::chrono::system_clock::now();
};

void write_sample(std::ostream& manifest, const Options& options, Detector& detector,
                  const Capture& capture, unsigned camera, std::uint64_t sequence) {
    const auto color = capture.frames.get_color_frame();
    const auto depth = capture.frames.get_depth_frame();
    if (!color || !depth) {
        throw std::runtime_error("Incomplete frameset from camera " + options.serials[camera]);
    }
    const RgbImage image{static_cast<const unsigned char*>(color.get_data()),
                         color.get_width(), color.get_height(), color.get_stride_in_bytes()};
    const auto people = detector.detect(image, options.confidence);
    const auto prefix = "camera" + std::to_string(camera + 1) + "-" + std::to_string(sequence);
    const auto rgb_path = prefix + ".ppm";
    const auto depth_path = prefix + ".pgm";
    save_rgb(options.output / rgb_path, image);
    save_depth(options.output / depth_path, depth);

    const auto host_unix_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(capture.host_time.time_since_epoch()).count();
    manifest << "{\"sequence\":" << sequence
             << ",\"camera_serial\":" << std::quoted(options.serials[camera])
             << ",\"host_unix_ns\":" << host_unix_ns
             << ",\"rgb_device_ms\":" << color.get_timestamp()
             << ",\"rgb_timestamp_domain\":" << std::quoted(rs2_timestamp_domain_to_string(color.get_frame_timestamp_domain()))
             << ",\"rgb_frame_number\":" << color.get_frame_number()
             << ",\"depth_device_ms\":" << depth.get_timestamp()
             << ",\"depth_timestamp_domain\":" << std::quoted(rs2_timestamp_domain_to_string(depth.get_frame_timestamp_domain()))
             << ",\"depth_frame_number\":" << depth.get_frame_number()
             << ",\"depth_m_per_unit\":" << depth.get_units()
             << ",\"rgb_path\":" << std::quoted(rgb_path)
             << ",\"depth_path\":" << std::quoted(depth_path)
             << ",\"detections\":[";
    const char* separator = "";
    for (const auto& person : people) {
        manifest << separator << "{\"class_id\":0,\"score\":" << person.score << ",\"xyxy\":["
                 << person.x1 << ',' << person.y1 << ',' << person.x2 << ',' << person.y2 << "]}";
        separator = ",";
    }
    manifest << "]}\n" << std::flush;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << usage << '\n';
        return 0;
    }
    const auto options = parse(argc, argv);
    if (options.output.empty() || fs::exists(options.output)) {
        throw std::runtime_error("Choose a new output directory: " + options.output.string());
    }
    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);

    Detector detector(options.engine);
    rs2::context context;
    Camera first(context, options.serials[0]);
    Camera second(context, options.serials[1]);
    if (!fs::create_directories(options.output)) {
        throw std::runtime_error("Could not create a new output directory");
    }
    std::ofstream manifest(options.output / "detections.jsonl");
    manifest.exceptions(std::ios::failbit | std::ios::badbit);
    manifest.imbue(std::locale::classic());
    manifest << std::setprecision(17);

    const auto period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1 / options.hz));
    for (std::uint64_t sequence = 1; !stopping; ++sequence) {
        const auto deadline = Clock::now() + period;
        const std::array<Capture, 2> captures{Capture{first.capture()}, Capture{second.capture()}};
        for (unsigned camera = 0; camera < captures.size(); ++camera) {
            write_sample(manifest, options, detector, captures[camera], camera, sequence);
        }
        while (!stopping && Clock::now() < deadline) {
            std::this_thread::sleep_until(std::min(deadline, Clock::now() + 100ms));
        }
    }
    manifest.close();
    return 0;
} catch (const std::exception& error) {
    std::cerr << "RealSense recorder: " << error.what() << '\n';
    return 1;
}
