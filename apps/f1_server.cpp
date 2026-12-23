// The live page: move the stop, the lap or the tyre wear, and see the odds change at once.
//
//   f1_server [--port 8017]      and open the address that it prints

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "cli.h"
#include "f1/engine.h"
#include "f1/live_page.h"

int main(int argc, char** argv) {
    using namespace f1::cli;
    int port = 8017;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--port" && i + 1 < argc) {
            const long long n = parse_count(argv[++i]);
            if (n > 65535) {
                fail("no port " + std::string(argv[i]));
            }
            port = static_cast<int>(n);
        } else {
            std::printf("Usage: %s [--port N]     a page on this computer that runs the engines (default port 8017)\n", argv[0]);
            return arg == "-h" || arg == "--help" ? EXIT_SUCCESS : EXIT_FAILURE;
        }
    }
    try {
        f1::LivePage page(F1_WEB_DIR "/index.html");
        port = page.bind(port);
        std::printf("Engines:");
        for (const f1::Engine& e : f1::engines()) {
            std::printf(" %s", e.name.c_str());
        }
        std::printf("\nOpen http://127.0.0.1:%d  (Ctrl+C stops the server)\n", port);
        std::fflush(stdout);
        page.serve();
    } catch (const std::exception& e) {
        fail(e.what());
    }
    return EXIT_SUCCESS;
}
