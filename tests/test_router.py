"""CPU smoke test with fake subprocess workers, no model weights or GPU."""
import json
import os
import socket
import sys
import subprocess
import time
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
            if alias == "langgraph-evidence" and self.path == "/health":
                self.reply(json.dumps({"workflow": alias}).encode(), "application/json")
            else:
                self.reply(json.dumps({"data": [{"id": alias}]}).encode(), "application/json")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if alias == "langgraph-evidence" and self.headers.get("Authorization") != "Bearer test-only":
                self.send_error(401)
                return
            if body["model"] != alias:
                self.send_error(400)
                return
            if body.get("stream"):
                self.reply(f'data: {{"model":"{alias}"}}\n\ndata: [DONE]\n\n'.encode(), "text/event-stream")
            else:
                self.reply(json.dumps({"model": alias, "pid": os.getpid(), "temperature": body.get("temperature")}).encode(), "application/json")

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
            self.assertEqual(ids, {"deepseek", "nemotron", "qwen"})
            self.assertIsNone(client.get("/status", headers=auth).json()["active"])
            url = "/v1/chat/completions"
            self.assertEqual(client.post(url, headers=auth, json={"model": "invalid"}).status_code, 404)
            first = client.post(url, headers=auth, json={"model": "deepseek"}).json()
            self.assertEqual(first["model"], "deepseek")
            again = client.post(url, headers=auth, json={"model": "deepseek"}).json()
            self.assertEqual(first["pid"], again["pid"])
            with patch.dict(os.environ, {"NEMOTRON_DEFAULT_TEMPERATURE": "0.2"}):
                nem = client.post(url, headers=auth, json={"model": "nemotron"}).json()
                self.assertEqual(nem["temperature"], 0.2)
                custom = client.post(url, headers=auth, json={"model": "nemotron", "temperature": 0.7}).json()
                self.assertEqual(custom["temperature"], 0.7)
            with client.stream("POST", url, headers=auth, json={"model": "nemotron", "stream": True}) as response:
                self.assertEqual(response.status_code, 200)
                self.assertIn("nemotron", response.read().decode())
                self.assertEqual(client.get("/status", headers=auth).json()["active"], "nemotron")
            with patch.object(router, "worker_command", side_effect=lambda _: command("fail")):
                self.assertEqual(client.post(url, headers=auth, json={"model": "qwen"}).status_code, 503)
            qwen = client.post(url, headers=auth, json={"model": "qwen"}).json()
            self.assertEqual(qwen["model"], "qwen")
            self.assertNotEqual(nem["pid"], qwen["pid"])
            self.assertEqual(client.get("/status", headers=auth).json()["active"], "qwen")
            self.assertEqual(client.get("/v1/models/qwen", headers=auth).status_code, 200)
            with client.stream("POST", url, headers=auth, json={"model": "qwen", "stream": True}) as response:
                self.assertEqual(response.status_code, 200)
                self.assertIn("qwen", response.read().decode())
            self.assertEqual(client.post(url, headers=auth, json={"model": "qwen"}).json()["pid"], qwen["pid"])
            with patch.object(router, "worker_command", side_effect=lambda _: command("fail")):
                self.assertEqual(client.post(url, headers=auth, json={"model": "deepseek"}).status_code, 503)
            second = client.post(url, headers=auth, json={"model": "deepseek"}).json()
            self.assertEqual(second["model"], "deepseek")
            self.assertNotEqual(first["pid"], second["pid"])
            self.assertEqual(len(client.get("/v1/models", headers=auth).json()["data"]), 3)
        self.assertIsNone(router.worker.proc)

    def test_public_legal_lookup_regressions(self):
        # Reuse the installed image's existing offline CI gate. Separate process
        # keeps lookup test credentials and changed environments out of router tests.
        subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("test_legal_research.py"))],
                       check=True, timeout=30)

    def test_worker_flags(self):
        with patch.dict(os.environ, {"NEMOTRON_KV_CACHE_DTYPE": "bfloat16", "NEMOTRON_MODEL_CONTEXT": "8192"}):
            args = router.worker_command("nemotron")
            self.assertIn("--no-enable-log-requests", args)
            self.assertIn("--disable-uvicorn-access-log", args)
            self.assertEqual(args[args.index("--kv-cache-dtype") + 1], "bfloat16")
            self.assertEqual(args[args.index("--max-model-len") + 1], "8192")

    def test_qwen_profile_and_context(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(router, "CONTEXT", 32768):
            args = router.worker_command("qwen")
            self.assertEqual(args[:3], ["vllm", "serve", "Qwen/Qwen3-32B-AWQ"])
            self.assertEqual(args[args.index("--reasoning-parser") + 1], "qwen3")
            self.assertEqual(args[args.index("--served-model-name") + 1], "qwen")
            self.assertEqual(args[args.index("--max-model-len") + 1], "32768")
            self.assertNotIn("--moe-backend", args)
            self.assertIn("--no-enable-log-requests", args)
            self.assertEqual(router.model_card("qwen")["max_model_len"], 32768)
            with patch.dict(os.environ, {"QWEN_MODEL_CONTEXT": "8192", "QWEN_KV_CACHE_DTYPE": "auto",
                                         "QWEN_MODEL_REVISION": "test-revision", "QWEN_MODEL_ID": "local/qwen"}):
                args = router.worker_command("qwen")
                self.assertEqual(args[2], "local/qwen")
                self.assertEqual(args[args.index("--revision") + 1], "test-revision")
                self.assertEqual(args[args.index("--max-model-len") + 1], "8192")
                self.assertEqual(args[args.index("--kv-cache-dtype") + 1], "auto")
                self.assertEqual(router.model_card("qwen")["max_model_len"], 8192)
                self.assertEqual(router.model_card(router.AGENT_ALIAS)["max_model_len"], 32768)

    def test_agent_discovery_proxy_stream_no_gpu_worker(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        auth = {"Authorization": "Bearer test-only"}
        alias = "langgraph-evidence"
        proc = subprocess.Popen([sys.executable, __file__, "worker", alias, str(port)])
        try:
            for _ in range(100):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                self.fail("mock agent did not start")
            with patch.object(router, "AGENT_UPSTREAM", f"http://127.0.0.1:{port}"), \
                 patch.dict(os.environ, {"ENABLE_LANGGRAPH": "true", "APP_DB": "postgresql"}), \
                 patch.object(router.worker, "ensure", side_effect=AssertionError("Agent proxy must not acquire a worker")), \
                 TestClient(router.app) as client:
                self.assertEqual(client.get("/v1/models").status_code, 401)
                ids = {row["id"] for row in client.get("/v1/models", headers=auth).json()["data"]}
                self.assertEqual(ids, {"deepseek", "nemotron", "qwen", alias})
                self.assertEqual(client.get(f"/v1/models/{alias}", headers=auth).status_code, 200)
                url = "/v1/chat/completions"
                response = client.post(url, headers=auth, json={"model": alias})
                self.assertEqual(response.json()["model"], alias)
                with client.stream("POST", url, headers=auth, json={"model": alias, "stream": True}) as response:
                    self.assertIn("[DONE]", response.read().decode())
                self.assertEqual(client.post("/v1/completions", headers=auth, json={"model": alias}).status_code, 400)
                with patch.dict(os.environ, {"ENABLE_LANGGRAPH": "false"}):
                    self.assertEqual(client.post(url, headers=auth, json={"model": alias}).status_code, 503)
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
