#include "f1/live_page.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "f1/answers.h"
#include "httplib.h"

namespace f1 {

struct LivePage::Impl {
    httplib::Server server;
    std::filesystem::path page;
    int port = 0;
    Answers answers;

    explicit Impl(const std::filesystem::path& races) : answers(races) {}

    // Other sites that are open in the browser must not reach the engines: neither by a name that they point to this
    // computer, which shows in Host, nor by a request to it from their pages.
    bool is_own_request(const httplib::Request& request) const {
        std::string host = request.get_header_value("Host");
        const std::string site = request.get_header_value("Sec-Fetch-Site");
        const std::string at = ":" + std::to_string(port);
        if (port == 80 && host.find(':') == std::string::npos) {
            host += at;  // which browsers leave out
        }
        return (host == "127.0.0.1" + at || host == "localhost" + at) &&
               (site.empty() || site == "same-origin" || site == "none");
    }
};

LivePage::LivePage(const std::filesystem::path& page, const std::filesystem::path& races)
    : impl_(std::make_unique<Impl>(races)) {
    Impl& i = *impl_;
    i.page = page;
    i.server.set_tcp_nodelay(true);
    // The defaults of the library let two servers open the same port, and nobody knows which of them answers.
    i.server.set_socket_options([](socket_t socket) {
#if defined(_WIN32)
        httplib::set_socket_opt(socket, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
        httplib::set_socket_opt(socket, SOL_SOCKET, SO_REUSEADDR, 1);  // only: right after another one has closed it
#endif
    });
    i.server.set_pre_routing_handler([&i](const httplib::Request& request, httplib::Response& response) {
        if (i.is_own_request(request)) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        response.status = 403;
        response.set_content("Open this page at http://127.0.0.1:" + std::to_string(i.port) + "\n", "text/plain");
        return httplib::Server::HandlerResponse::Handled;
    });
    i.server.set_default_headers({{"Cache-Control", "no-store"},
                                  {"X-Content-Type-Options", "nosniff"},
                                  {"Referrer-Policy", "no-referrer"},
                                  {"Content-Security-Policy",
                                   "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
                                   "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"}});
    i.server.Get("/", [&i](const httplib::Request&, httplib::Response& response) {
        std::ifstream in(i.page, std::ios::binary);
        std::ostringstream text;
        text << in.rdbuf();
        if (!in) {
            response.status = 500;
            response.set_content("cannot read " + i.page.u8string() + "\n", "text/plain");
            return;
        }
        response.set_content(text.str(), "text/html; charset=utf-8");
    });
    i.server.Get("/api/.*", [&i](const httplib::Request& request, httplib::Response& response) {
        const Question question = {request.path, {request.params.begin(), request.params.end()},
                                   [&request] { return request.is_connection_closed(); }};
        const Answer answer = i.answers.to(question);
        response.status = answer.status;
        response.set_content(answer.json, "application/json");
    });
}

LivePage::~LivePage() = default;

int LivePage::bind(int port) {
    impl_->port = port;
    if (port == 0) {
        impl_->port = impl_->server.bind_to_any_port("127.0.0.1");
    }
    if (impl_->port <= 0 || (port != 0 && !impl_->server.bind_to_port("127.0.0.1", port))) {
        throw std::runtime_error("cannot open port " + std::to_string(port) + " on this computer: is it in use?");
    }
    return impl_->port;
}

void LivePage::serve() {
    impl_->server.listen_after_bind();
}

void LivePage::stop() {
    impl_->server.wait_until_ready();  // before that it would not hear it
    impl_->server.stop();
}

}  // namespace f1
