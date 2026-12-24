// Where the races and the page are.
#pragma once

#include <filesystem>
#include <string>

namespace f1 {

// The folder "races" or "web": next to the program, if it was packed with them (scripts/package.ps1), and otherwise in
// the source tree that it was built from.
std::filesystem::path data_dir(const std::string& name);

}  // namespace f1
