#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>

// Reserve a private sibling directory atomically, even across processes.
// Rename the completed file on the same filesystem to publish it.
class PendingSave {
public:
    PendingSave(const std::filesystem::path& target, const char* filename)
    {
        static std::atomic<uint64_t> serial{0};
        do {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            directory = target.parent_path() / (".acr-save-" + std::to_string(stamp) + "-" +
                                                 std::to_string(serial.fetch_add(1)));
        } while (!std::filesystem::create_directory(directory));
        file = directory / filename;
    }
    ~PendingSave()
    {
        std::error_code ignored;
        std::filesystem::remove(file, ignored);
        std::filesystem::remove(directory, ignored);
    }
    PendingSave(const PendingSave&) = delete;
    PendingSave& operator=(const PendingSave&) = delete;
    std::filesystem::path file;

private:
    std::filesystem::path directory;
};
