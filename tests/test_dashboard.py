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

    def test_confirmed_delete_all(self):
        from urllib.request import Request
        with TemporaryDirectory() as folder, serve(Path(folder)) as server:
            root = Path(folder)
            SnapshotWriter(root)
            for category in ("phone_use","smoking","fighting"):
                (root/category/"photo.jpg").write_bytes(b"test")
            keep = root/"smoking"/"keep.part"
            keep.touch()
            Thread(target=server.serve_forever,daemon=True).start()
            base = f"http://127.0.0.1:{server.server_port}"
            def library():
                with urlopen(base+"/inventory") as response:
                    return json.load(response)
            def delete(version, origin=base):
                request = Request(base+"/delete-all", method="POST", headers={
                    "Origin":origin,"X-Local-Viewer":"1","X-Revision":version})
                with urlopen(request) as response:
                    return json.load(response)
            try:
                version = library()["revision"]
                with self.assertRaises(HTTPError) as err:
                    delete(version,"https://example.org")
                self.assertEqual(err.exception.code,403)
                err.exception.close()
                (root/"phone_use"/"new.png").touch()
                with self.assertRaises(HTTPError) as err:
                    delete(version)
                self.assertEqual(err.exception.code,409)
                err.exception.close()
                self.assertEqual(delete(library()["revision"]),dict(deleted=4,skipped=0))
                self.assertEqual(library()["rows"],[])
                self.assertTrue(keep.exists())
            finally:
                server.shutdown()
