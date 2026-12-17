"""Local read only viewer for monitor snapshots."""
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from urllib.parse import quote, urlsplit
import webbrowser

from .paths import ROOT
from .snapshots import CATEGORIES

ASSETS = ROOT / "surveillance"
FORMAT = "%Y-%m-%d_%H-%M-%S_%f"


def inventory(root):
    rows = []
    for category in CATEGORIES:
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


class Viewer(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self.send_error(403)
        route = urlsplit(self.path).path
        if route == "/inventory":
            rows = inventory(self.server.root)
            self.server.photos = {row["url"]: self.server.root / row["category"] / row["name"]
                                  for row in rows}
            data = json.dumps(dict(categories=CATEGORIES, rows=rows)).encode()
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
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)


def serve(root, port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), Viewer)
    server.root = root
    server.photos = {}
    return server


if __name__ == "__main__":
    with serve(ROOT / "avidence") as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print("Dashboard", url, flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
