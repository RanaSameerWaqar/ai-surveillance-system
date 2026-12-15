"""Retrieve a balanced subset from Kaggle using ZIP byte ranges."""
import concurrent.futures
import http.client
import threading
from urllib.parse import urlsplit
import struct
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

task = sys.argv[1]
n = int(sys.argv[2])
slug = {"fight": "mohamedmustafa/real-life-violence-situations-dataset",
        "smoking": "vitaminc/cigarette-smoker-detection"}[task]
url = "https://api.kaggle.com/v1/datasets/download/" + slug
folder = Path("data/cache/samples") / task
folder.mkdir(parents=True, exist_ok=True)
local = threading.local()


def request(span):
    return subprocess.check_output(["curl.exe", "-fsSL", "--retry", "2", "--max-time", "100",
                                    "--max-filesize", "3000000", "--range", span, url])


index = Path("data/cache") / (task + ".dir")
if not index.exists() or not zipfile.is_zipfile(index) or (task == "smoking" and index.stat().st_size < 611626):
    index.write_bytes(request("-700000"))
with zipfile.ZipFile(index) as archive:
    entries = archive.infolist()
directory_size, directory_start = struct.unpack_from("<II", index.read_bytes(), -10)
offset = directory_start + directory_size + 22 - index.stat().st_size


def get(entry):
    start = offset + entry.header_offset
    dest = folder / (str(entry.CRC) + Path(entry.filename).suffix)
    if not dest.exists():
        span = f"bytes={start}-{start+entry.compress_size+512}"
        for attempt in range(4):
            try:
                if not getattr(local, "conn", None):
                    local.conn = http.client.HTTPSConnection(target.hostname, timeout=40)
                local.conn.request("GET", target.path + "?" + target.query,
                                   headers={"Range": span})
                response = local.conn.getresponse()
                if response.status != 206:
                    raise OSError(response.status)
                buf = response.read()
                break
            except (OSError, http.client.HTTPException):
                local.conn.close()
                local.conn = None
                if attempt == 3:
                    raise
        assert buf.startswith(b"PK\x03\x04")
        pos = 30 + sum(struct.unpack_from("<HH", buf, 26))
        data = buf[pos:pos+entry.compress_size]
        if entry.compress_type == 8:
            data = zlib.decompress(data, -15)
        if zlib.crc32(data) != entry.CRC:
            raise ValueError("CRC mismatch")
        dest.write_bytes(data)
    return dest


groups = {}
seen = set()
for e in sorted(entries, key=lambda item: item.compress_size):
    if e.CRC in seen or not e.filename.lower().endswith((".mp4", ".jpg", ".jpeg", ".png")):
        continue
    seen.add(e.CRC)
    group = Path(e.filename).parent.name.lower()
    groups.setdefault(group, []).append(e)
print({k: len(v) for k,v in groups.items()}, flush=True)
selected = [e for i in range(n) for group in groups.values() for e in group[i:i+1]]
redirect = subprocess.check_output(["curl.exe", "-fsS", "--retry", "5", "--retry-all-errors",
                                    "-o", "NUL", "-w", "%{redirect_url}", url]).decode()
target = urlsplit(redirect)
if target.scheme != "https" or not target.hostname.endswith(".googleapis.com"):
    raise RuntimeError("Expected a Kaggle storage redirect")
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    pending = {pool.submit(get, e): e for e in selected}
    for i, f in enumerate(concurrent.futures.as_completed(pending)):
        try:
            f.result()
            print(i+1, pending[f].filename, flush=True)
        except Exception as err:
            print("failed", pending[f].filename, type(err).__name__, flush=True)
Path("data/archives").mkdir(exist_ok=True)
with zipfile.ZipFile(Path("data/archives") / (task + "-sample.zip"), "w") as out:
    for f, e in pending.items():
        if not f.exception():
            out.write(f.result(), e.filename)
