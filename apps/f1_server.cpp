// The live page: move the stop, the lap or the tyre wear, and see the odds change at once.
//
//   f1_server [--port 8017] [--open]      and open the address that it prints; --open does that, too

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "cli.h"
#include "f1/data.h"
#include "f1/engine.h"
#include "f1/live_page.h"

namespace {

void open_browser(const std::string& address) {
#if defined(_WIN32)
    const std::string command = "start " + address;
#elif defined(__APPLE__)
    const std::string command = "open " + address;
#else
    const std::string command = "xdg-open " + address + " >/dev/null 2>&1 &";
#endif
    if (std::system(command.c_str()) != 0) {
        std::fprintf(stderr, "No browser has opened.\n");
    }
}

}  // namespace

int main(int argc, char** argv) {
    using namespace f1::cli;
    int port = 8017;
    bool open = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--port" && i + 1 < argc) {
            const long long n = parse_count(argv[++i]);
            if (n > 65535) {
                fail("no port " + std::string(argv[i]));
            }
            port = static_cast<int>(n);
        } else if (arg == "--open") {
            open = true;
        } else {
            std::printf("Usage: %s [--port N] [--open]\n\n"
                        "Serves a page on this computer that runs the engines (default port 8017).\n"
                        "  --open   opens it in the browser, too\n",
                        argv[0]);
            return arg == "-h" || arg == "--help" ? EXIT_SUCCESS : EXIT_FAILURE;
        }
    }
    try {
        f1::LivePage page(f1::data_dir("web") / "index.html");
        port = page.bind(port);
        std::printf("Engines:");
        for (const f1::Engine& e : f1::engines()) {
            std::printf(" %s", e.name.c_str());
        }
        const std::string address = "http://127.0.0.1:" + std::to_string(port);
        std::printf("\nOpen %s  (Ctrl+C stops the server)\n", address.c_str());
        std::fflush(stdout);
        if (open) {
            open_browser(address);
        }
        page.serve();
    } catch (const std::exception& e) {
        fail(e.what());
    }
    return EXIT_SUCCESS;
}
