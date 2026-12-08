"""Serves the files in this folder on http://127.0.0.1:8901 (this computer only) so a browser tab on the AIMB
workstation can fetch a deploy script. Adds the CORS and private-network headers Chrome needs for that.
PUT /inbox/<name> saves the request body to inbox/<name> (a plain file name only), so that tab can also send a
file back to this computer (for example a dataset to test with)."""
import http.server
import os
import re

os.chdir(os.path.dirname(os.path.abspath(__file__)))


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, PUT, OPTIONS")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_PUT(self):
        m = re.fullmatch(r"/inbox/([\w.-]{1,120})", self.path)
        if not m or m.group(1).startswith("."):
            self.send_response(400)
            self.end_headers()
            return
        os.makedirs("inbox", exist_ok=True)
        n = int(self.headers.get("Content-Length", 0))
        with open(os.path.join("inbox", m.group(1)), "wb") as f:
            f.write(self.rfile.read(n))
        self.send_response(201)
        self.end_headers()
        self.wfile.write(f"saved inbox/{m.group(1)} ({n} bytes)".encode())


http.server.ThreadingHTTPServer(("127.0.0.1", 8901), Handler).serve_forever()
