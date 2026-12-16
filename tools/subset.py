"""Retrieve a balanced subset from Kaggle using ZIP byte ranges."""
# Run bounded downloads concurrently.
import concurrent.futures
# Reuse HTTPS connections for partial downloads.
import http.client
# Keep connection state local to each worker.
import threading
# Separate network locations from paths and queries.
from urllib.parse import urlsplit
# Interpret little-endian ZIP fields.
import struct
# Run external download or training commands.
import subprocess
# Access command arguments and process settings.
import sys
# Read or write compressed dataset archives.
import zipfile
# Decode ZIP payloads and validate checksums.
import zlib
# Build portable filesystem paths.
from pathlib import Path

# Read the requested dataset alias.
task = sys.argv[1]
# Limit examples per category.
n = int(sys.argv[2])
# Map aliases to Kaggle repositories.
slug = {"fight": "mohamedmustafa/real-life-violence-situations-dataset",
        "phone": "lakshyataragi/mobilephoneusagedatasetiitr",
        "smoking": "vitaminc/cigarette-smoker-detection"}[task]
# Build the public archive endpoint.
url = "https://api.kaggle.com/v1/datasets/download/" + slug
# Separate cached files by dataset.
folder = Path("data/cache/samples") / task
# Create nested cache folders.
folder.mkdir(parents=True, exist_ok=True)
# Keep one reusable connection per worker.
local = threading.local()


# Fetch a range of archive bytes.
def request(span):
    # Limit transfers when a server ignores byte ranges.
    return subprocess.check_output(["curl.exe", "-fsSL", "--retry", "2", "--max-time", "100",
                                    "--max-filesize", "3000000", "--range", span, url])


# Cache the remote ZIP directory separately.
index = Path("data/cache") / (task + ".dir")
# Refresh absent or incomplete directory data.
if not index.exists() or not zipfile.is_zipfile(index) or (task == "smoking" and index.stat().st_size < 611626):
    # Fetch the archive tail containing member metadata.
    index.write_bytes(request("-700000"))
# Read the central directory without full extraction.
with zipfile.ZipFile(index) as archive:
    # Keep sizes and relative offsets for each member.
    entries = archive.infolist()
# Parse central directory length and starting byte.
directory_size, directory_start = struct.unpack_from("<II", index.read_bytes(), -10)
# Translate cached offsets to the remote archive.
offset = directory_start + directory_size + 22 - index.stat().st_size


# Retrieve and verify an individual member.
def get(entry):
    # Compute its absolute header offset.
    start = offset + entry.header_offset
    # Name cached content by checksum and media type.
    dest = folder / (str(entry.CRC) + Path(entry.filename).suffix)
    # Reuse previous successful transfers.
    if not dest.exists():
        # Allow space for the variable-length ZIP header.
        span = f"bytes={start}-{start+entry.compress_size+512}"
        # Bound reconnection attempts.
        for attempt in range(4):
            # Recover from interrupted HTTPS requests.
            try:
                # Initialize each worker lazily.
                if not getattr(local, "conn", None):
                    # Connect directly to the signed storage host.
                    local.conn = http.client.HTTPSConnection(target.hostname, timeout=40)
                # Ask for the bytes containing one file.
                local.conn.request("GET", target.path + "?" + target.query,
                                   headers={"Range": span})
                # Inspect status before accepting the body.
                response = local.conn.getresponse()
                # Require partial content from the server.
                if response.status != 206:
                    # Reject a whole-archive response.
                    raise OSError(response.status)
                # Read the returned range.
                buf = response.read()
                # Finish retrying after a successful read.
                break
            except (OSError, http.client.HTTPException):
                # Discard the broken connection.
                local.conn.close()
                # Force a new connection on retry.
                local.conn = None
                # Stop at the attempt limit.
                if attempt == 3:
                    # Propagate the original network error.
                    raise
        # Check for the local ZIP header signature.
        assert buf.startswith(b"PK\x03\x04")
        # Skip the filename and extra fields.
        pos = 30 + sum(struct.unpack_from("<HH", buf, 26))
        # Slice out only the compressed payload.
        data = buf[pos:pos+entry.compress_size]
        # Handle DEFLATE compression.
        if entry.compress_type == 8:
            # Decode the raw DEFLATE stream.
            data = zlib.decompress(data, -15)
        # Compare the uncompressed content with the ZIP entry.
        if zlib.crc32(data) != entry.CRC:
            # Reject incomplete or corrupted samples.
            raise ValueError("CRC mismatch")
        # Cache only verified bytes.
        dest.write_bytes(data)
    # Return a local path for packaging.
    return dest


# Collect candidates by category.
groups = {}
# Track duplicated content across folders.
seen = set()
# Favor small transfers when building the sample.
for e in sorted(entries, key=lambda item: item.compress_size):
    # Reject duplicate and unsupported members.
    if e.CRC in seen or not e.filename.lower().endswith((".mp4", ".jpg", ".jpeg", ".png")):
        # Skip unwanted archive entries.
        continue
    # Mark the checksum as used.
    seen.add(e.CRC)
    # Use the immediate parent as the class name.
    group = Path(e.filename).parent.name.lower()
    # Preserve ascending size order per class.
    groups.setdefault(group, []).append(e)
# Show the available data distribution.
print({k: len(v) for k,v in groups.items()}, flush=True)
# Interleave category samples to balance downloads.
selected = [e for i in range(n) for group in groups.values() for e in group[i:i+1]]
# Include bounding boxes for the phone task.
if task == "phone":
    # Keep annotations with the media.
    selected.append(next(e for e in entries if e.filename == "labels.csv"))
# Resolve the temporary storage redirect.
redirect = subprocess.check_output(["curl.exe", "-fsS", "--retry", "5", "--retry-all-errors",
                                    "-o", "NUL", "-w", "%{redirect_url}", url]).decode()
# Separate the hostname from the signed query.
target = urlsplit(redirect)
# Require secure Google storage for this downloader.
if target.scheme != "https" or not target.hostname.endswith(".googleapis.com"):
    # Stop on an unexpected destination.
    raise RuntimeError("Expected a Kaggle storage redirect")
# Limit simultaneous storage connections.
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    # Link every transfer to its ZIP metadata.
    pending = {pool.submit(get, e): e for e in selected}
    # Report progress in completion order.
    for i, f in enumerate(concurrent.futures.as_completed(pending)):
        # Keep other downloads running after a failure.
        try:
            # Surface exceptions from the worker.
            f.result()
            # Show the successfully fetched member.
            print(i+1, pending[f].filename, flush=True)
        except Exception as err:
            # Report failures without printing signed URLs.
            print("failed", pending[f].filename, type(err).__name__, flush=True)
# Create the archive destination.
Path("data/archives").mkdir(exist_ok=True)
# Assemble a local training ZIP.
with zipfile.ZipFile(Path("data/archives") / (task + "-sample.zip"), "w") as out:
    # Write in selection order for reproducible splits.
    for f, e in pending.items():
        # Exclude failed transfers.
        if not f.exception():
            # Preserve original member names and class folders.
            out.write(f.result(), e.filename)
