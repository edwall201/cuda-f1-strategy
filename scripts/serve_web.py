"""A web server on this computer for the page without a server, which scripts/build_web.ps1 builds.

    python scripts/serve_web.py [port]

`python -m http.server` would do, too. But on some Windows computers it says that scripts are plain text, and browsers do not
run them then.
"""

import functools
import http.server
import pathlib
import sys

SITE = pathlib.Path(__file__).parent.parent / "build-web" / "site"


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")  # or the browser might mix files of two builds
        super().end_headers()


def main():
    if not (SITE / "index.html").exists():
        sys.exit(f"There is nothing in {SITE}: build the page first, with scripts/build_web.ps1")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8018
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=SITE)) as server:
        print(f"Open http://127.0.0.1:{port} in a browser. Ctrl+C stops the server.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
