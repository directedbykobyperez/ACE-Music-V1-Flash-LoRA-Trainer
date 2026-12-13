"""CPU-only regression tests using a disposable workspace and synthetic audio."""
import io
import os
import tempfile
import unittest
import wave
from pathlib import Path

sandbox = tempfile.TemporaryDirectory()
os.environ["ACE_HOME"] = sandbox.name
import app


class Local(unittest.TestCase):
    def test_library(self):
        client = app.app.test_client()
        headers = {"X-Studio": "1"}
        with client.get("/") as page:
            self.assertEqual(page.status_code, 200)
        self.assertEqual(client.get("/state", headers={"Host": "invalid.example"}).status_code, 403)
        self.assertEqual(client.post("/action", json={"cmd":"accept"}).status_code, 403)
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes(32000))
        data.seek(0)
        response = client.post("/upload/default", headers=headers, data={"file":(data, "test.wav")})
        self.assertEqual(response.status_code, 200)
        uid, = client.get("/state").json["tracks"]
        path = Path(sandbox.name) / (uid + ".wav")
        with wave.open(str(path)) as wav:
            self.assertEqual(wav.getparams()[:4], (2, 3, 48000, 48000))
        def action(cmd, **kwargs):
            return client.post("/action", headers=headers, json=dict(cmd=cmd,id=uid,**kwargs))
        self.assertEqual(action("edit", lyrics="Test").status_code, 200)
        self.assertEqual(client.get("/state").json["tracks"][uid]["lyrics"], "Test")
        app.db["jobs"]["test"] = dict(status="Stopping", tracks=[uid])
        self.assertEqual(action("delete").status_code, 409)
        del app.db["jobs"]["test"]
        self.assertEqual(action("delete").status_code, 200)
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
