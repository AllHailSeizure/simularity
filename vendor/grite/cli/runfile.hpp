#pragma once
#include <filesystem>
#include <istream>
#include <fstream>
#include <map>
#include <memory>
#include <ostream>
#include <string>

namespace grite_run {
struct Asset {
    std::string path;
    std::string sha256;
    std::filesystem::path resolved;
};
struct RunFile {
    std::string command;
    std::map<std::string, std::string> arguments;
    std::map<std::string, Asset> assets;
    std::string sha256;
};
RunFile load(const std::filesystem::path& path);
void write_provenance(std::ostream& out, const RunFile& run);

// Hash the exact bytes consumed by the native text reader, not a separate
// earlier open of the file. Validate before invoking any physics solver.
class VerifiedAsset {
public:
    explicit VerifiedAsset(const Asset& asset);
    ~VerifiedAsset();
    VerifiedAsset(const VerifiedAsset&) = delete;
    VerifiedAsset& operator=(const VerifiedAsset&) = delete;
    std::istream& stream();
    void verify();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace grite_run

