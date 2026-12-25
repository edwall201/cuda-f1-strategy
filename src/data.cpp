#include "f1/data.h"

#include <system_error>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace f1 {
namespace {

// Empty where it is not known, as on macOS.
std::filesystem::path program_dir() {
#ifdef _WIN32
    std::wstring path(32768, L'\0');  // no path is longer
    path.resize(GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size())));
    return std::filesystem::path(path).parent_path();
#else
    std::error_code unknown;
    return std::filesystem::read_symlink("/proc/self/exe", unknown).parent_path();
#endif
}

}  // namespace

std::filesystem::path data_dir(const std::string& name) {
    static const std::filesystem::path beside = program_dir();
    std::error_code none;
    if (!beside.empty() && std::filesystem::is_directory(beside / name, none)) {
        return beside / name;
    }
    return std::filesystem::u8path(F1_SOURCE_DIR) / name;
}

}  // namespace f1
