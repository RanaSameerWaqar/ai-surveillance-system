from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from urllib.request import urlopen
from urllib.error import HTTPError
import json
from pathlib import Path
from datetime import datetime
from surveillance.dashboard import serve
from surveillance.snapshots import SnapshotWriter, Event
import numpy as np


class DashboardTest(TestCase):
    def test_library(self):
        with TemporaryDirectory() as folder, serve(Path(folder)) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            def get(path):
                with urlopen(f"http://127.0.0.1:{server.server_port}" + path) as response:
                    return response.read()
            try:
                self.assertEqual(json.loads(get("/inventory"))["rows"], [])
                writer = SnapshotWriter(folder)
                photo, = writer.save(np.zeros((360,640,3), np.uint8),
                    [Event("phone_use", "Phone use", 3)], 1, datetime.now(), "Live")
                row, = json.loads(get("/inventory"))["rows"]
                self.assertEqual(row["subject"], "Track 3")
                self.assertEqual(get(row["url"]), photo.read_bytes())
                self.assertEqual(get("/Roboto.woff2")[:4], b"wOF2")
                with self.assertRaises(HTTPError) as error:
                    get("/photo/../README.md")
                error.exception.close()
            finally:
                server.shutdown()
