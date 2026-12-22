"""Serve one immutable VitePress release from CML loopback (Python 3.10+)."""
import gzip
import hashlib
import json
import signal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path.cwd()  # launch in the directory containing current and releases/
PORT = 8794
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}

def load_site(folder=ROOT / "current"):
    release = folder.resolve(strict=True)
    files = json.loads((release / "manifest.json").read_text())
    site = {}
    for name, digest in files.items():
        path = release / "public" / name
        if not path.resolve().is_relative_to(release / "public") or path.is_symlink():
            raise ValueError("Unexpected path in manifest")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Checksum mismatch for " + name)
        packed = gzip.compress(data, compresslevel=5, mtime=0) if path.suffix not in (".woff2", ".ico") and len(data)>1024 else None
        site["/"+name] = TYPES[path.suffix], data, packed, 'W/"'+digest+'"'
    for page in ("/index.html", "/404.html", "/lab.html", "/guide.html"):
        if page not in site:
            raise ValueError("Missing " + page)
    print("Loaded", release.name, len(site), "files", flush=True)
    return release.name, site

class StaticHandler(BaseHTTPRequestHandler):
    server_version = "TrainingDynamics"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 20

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.respond(False)

    def do_GET(self):
        self.respond(True)

    def respond(self, send_body):
        if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
            self.send_error(403)
            return
        try:
            path = unquote(urlsplit(self.path).path)
        except ValueError:
            self.send_error(400)
            return
        version, files = self.server.snapshot
        if path == "/":
            path = "/index.html"
        elif path not in files and path+".html" in files:
            path += ".html"
        status = 200 if path in files else 404
        mime, raw, zipped, etag = files.get(path, files["/404.html"])
        accepts = self.headers.get("Accept-Encoding", "").lower().split(",")
        compressed = zipped is not None and "gzip" in [item.strip() for item in accepts]
        data = zipped if compressed else raw
        if status == 200 and self.headers.get("If-None-Match") == etag:
            status = 304
        self.send_response(status)
        self.send_header("X-Site-Release", version)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "private, no-cache")
        self.send_header("ETag", etag)
        self.send_header("Vary", "Accept-Encoding")
        if status != 304:
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            if compressed:
                self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        if send_body and status != 304:
            try:
                self.wfile.write(data)
            except (ConnectionResetError, BrokenPipeError):
                pass

if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", PORT), StaticHandler) as server:
        server.snapshot = load_site()
        def refresh(*_):
            try:
                server.snapshot = load_site()
            except Exception as err:
                print("Keeping previous release:", err, flush=True)
        signal.signal(signal.SIGHUP, refresh)
        server.serve_forever()
