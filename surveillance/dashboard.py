"""Local viewer and evidence library management."""
from hashlib import sha256
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from urllib.parse import quote, urlsplit
import webbrowser

from .live import LiveView
from .paths import ROOT
from .snapshots import CATEGORIES

LIBRARY = CATEGORIES + ("startup",)
ASSETS = ROOT / "surveillance"
FORMAT = "%Y-%m-%d_%H-%M-%S_%f"


def inventory(root):
    rows = []
    for category in LIBRARY:
        folder = root / category
        if not folder.is_dir() or folder.resolve() != root.resolve() / category:
            continue
        for path in folder.iterdir():
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png") or path.is_symlink():
                continue
            try:
                if not path.is_file():
                    continue
                modified = path.stat().st_mtime_ns
            except OSError:
                continue
            try:
                stamp = datetime.strptime(path.name[:26], FORMAT)
                fallback = False
            except ValueError:
                stamp = datetime.fromtimestamp(modified / 1e9)
                fallback = True
            match = re.search(r"_(track-\d+|scene)_([a-f0-9]+)_", path.name)
            rows.append(dict(category=category, name=path.name, stamp=stamp.isoformat(),
                             fallback=fallback, session=match[2] if match else "",
                             subject=match[1].replace("-", " ").capitalize() if match else "",
                             url=f"/photo/{category}/{quote(path.name)}?v={modified}"))
    return sorted(rows, key=lambda row: row["stamp"], reverse=True)


def revision(rows):
    return sha256(json.dumps(sorted(r["url"] for r in rows)).encode()).hexdigest()


class Viewer(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.path != "/delete-all":
            return self.send_error(404)
        if (self.headers.get("Host") != host or self.headers.get("Origin") != "http://" + host
                or self.headers.get("X-Local-Viewer") != "1"):
            return self.send_error(403)
        root = self.server.root
        if root.resolve() != root.absolute():
            return self.send_error(403)
        rows = inventory(root)
        if self.headers.get("X-Revision") != revision(rows):
            return self.send_error(409)
        deleted = 0
        for row in rows:
            path = root / row["category"] / row["name"]
            try:
                if path.resolve() == path and path.stat().st_mtime_ns == int(row["url"].split("?v=")[1]):
                    path.unlink()
                    deleted += 1
            except OSError:
                continue
        self.server.photos = {}
        data = json.dumps(dict(deleted=deleted, skipped=len(rows)-deleted)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self.send_error(403)
        if self.headers.get("Sec-Fetch-Site", "none") not in ("none", "same-origin"):
            return self.send_error(403)
        route = urlsplit(self.path).path
        live_info = None
        if route == "/metrics":
            if self.headers.get("X-Local-Viewer") != "1":
                return self.send_error(403)
            data = json.dumps(self.server.live.metrics if self.server.live else {}).encode()
            mime = "application/json"
        elif route == "/live":
            if self.headers.get("X-Local-Viewer") != "1":
                return self.send_error(403)
            view = self.server.live
            if view is None:
                self.send_response(204)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            serial, (status, alerts, frame) = view.latest(self.headers.get("X-After"))
            live_info = json.dumps(dict(name=view.name, status=status, alerts=alerts))
            data, mime = frame or b"", "image/jpeg"
        elif route == "/inventory":
            rows = inventory(self.server.root)
            self.server.photos = {row["url"]: self.server.root / row["category"] / row["name"]
                                  for row in rows}
            data = json.dumps(dict(categories=LIBRARY, rows=rows, revision=revision(rows))).encode()
            mime = "application/json"
        else:
            if route == "/":
                path, mime = ASSETS / "dashboard.html", "text/html; charset=utf-8"
            elif route == "/Roboto.woff2":
                path, mime = ASSETS / "Roboto.woff2", "font/woff2"
            else:
                path = self.server.photos.get(self.path)
                if not path or path.resolve() != self.server.root.resolve() / path.parent.name / path.name:
                    return self.send_error(404)
                mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            try:
                data = path.read_bytes()
            except OSError:
                return self.send_error(404)
        self.send_response(200)
        if live_info:
            self.send_header("X-Camera", live_info)
            self.send_header("X-Frame", str(serial))
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)


def serve(root, port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), Viewer)
    server.live = None
    server.root = root
    server.photos = {}
    return server


if __name__ == "__main__":
    with serve(ROOT / "avidence") as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print("Dashboard", url, flush=True)
        view = LiveView()
        try:
            if view.start():
                server.live = view
            webbrowser.open(url)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            view.close()
