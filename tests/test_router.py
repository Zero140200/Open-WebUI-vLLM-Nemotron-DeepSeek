"""CPU smoke test with fake subprocess workers, no model weights or GPU."""
import json
import os
import socket
import sys
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "worker":
    alias, port = sys.argv[2:4]
    if alias == "fail":
        sys.exit(42)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, content, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            self.reply(json.dumps({"data": [{"id": alias}]}).encode(), "application/json")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["model"] != alias:
                self.send_error(400)
                return
            if body.get("stream"):
                self.reply(f'data: {{"model":"{alias}"}}\n\ndata: [DONE]\n\n'.encode(), "text/event-stream")
            else:
                self.reply(json.dumps({"model": alias, "pid": os.getpid()}).encode(), "application/json")

    HTTPServer(("127.0.0.1", int(port)), Handler).serve_forever()
    sys.exit(0)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["OPENAI_API_KEY"] = "test-only"
os.environ["PRELOAD_MODEL"] = "false"
import model_router as router
from fastapi.testclient import TestClient


class RouterTest(unittest.TestCase):
    def test_discovery_switching_stream_failure_and_retry(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        auth = {"Authorization": "Bearer test-only"}

        def command(alias):
            return [sys.executable, __file__, "worker", alias, str(port)]

        with patch.object(router, "UPSTREAM", f"http://127.0.0.1:{port}"),              patch.object(router, "worker_command", side_effect=command),              patch.object(router, "START_TIMEOUT", 10), TestClient(router.app) as client:
            self.assertEqual(client.get("/v1/models").status_code, 401)
            ids = {r["id"] for r in client.get("/v1/models", headers=auth).json()["data"]}
            self.assertEqual(ids, {"deepseek", "nemotron"})
            self.assertIsNone(client.get("/status", headers=auth).json()["active"])
            url = "/v1/chat/completions"
            self.assertEqual(client.post(url, headers=auth, json={"model": "invalid"}).status_code, 404)
            first = client.post(url, headers=auth, json={"model": "deepseek"}).json()
            self.assertEqual(first["model"], "deepseek")
            again = client.post(url, headers=auth, json={"model": "deepseek"}).json()
            self.assertEqual(first["pid"], again["pid"])
            with client.stream("POST", url, headers=auth, json={"model": "nemotron", "stream": True}) as response:
                self.assertEqual(response.status_code, 200)
                self.assertIn("nemotron", response.read().decode())
                self.assertEqual(client.get("/status", headers=auth).json()["active"], "nemotron")
            with patch.object(router, "worker_command", side_effect=lambda _: command("fail")):
                self.assertEqual(client.post(url, headers=auth, json={"model": "deepseek"}).status_code, 503)
            second = client.post(url, headers=auth, json={"model": "deepseek"}).json()
            self.assertEqual(second["model"], "deepseek")
            self.assertNotEqual(first["pid"], second["pid"])
            self.assertEqual(len(client.get("/v1/models", headers=auth).json()["data"]), 2)
        self.assertIsNone(router.worker.proc)


if __name__ == "__main__":
    unittest.main()
