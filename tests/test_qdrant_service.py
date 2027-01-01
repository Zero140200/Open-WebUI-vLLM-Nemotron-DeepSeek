"""Real Qdrant CPU integration: insert, snapshot, remove local data, restore."""
from http.client import BadStatusLine
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
from uuid import uuid4
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

from qdrant_client import QdrantClient, models


class QdrantPersistenceTest(unittest.TestCase):
    def test_snapshot_restore(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            local = root / "local"
            backup = root / "backup"
            ready = root / "ready"
            tls = root / "tls"
            uri = "https://127.0.0.1:6333"
            env = dict(os.environ, QDRANT_LOCAL_ROOT=str(local),
                       QDRANT_BACKUP_DIR=str(backup), QDRANT_READY_FILE=str(ready),
                       QDRANT_API_KEY="test-only-key", QDRANT_START_TIMEOUT="90",
                       QDRANT_TLS_DIR=str(tls))
            # Never inherit a trust bundle from a previous test or service start.
            env.pop("SSL_CERT_FILE", None)
            proc = None
            client = None

            def start():
                nonlocal proc, client
                proc = subprocess.Popen([sys.executable, "/opt/router/qdrant_service.py"], env=env)
                deadline = time.monotonic() + 100
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        self.fail(f"Qdrant supervisor exited: {proc.returncode}")
                    if ready.exists():
                        os.environ["SSL_CERT_FILE"] = str(tls / "webui-ca-bundle.pem")
                        with warnings.catch_warnings():
                            warnings.filterwarnings("error", message="Api key is used with an insecure connection.")
                            client = QdrantClient(url=uri, api_key="test-only-key", timeout=10)
                        # HTTPS must reject unauthenticated access and untrusted certificates.
                        trusted = ssl.create_default_context(cafile=str(tls / "ca.pem"))
                        with self.assertRaises(HTTPError) as denied:
                            urlopen(uri + "/collections", context=trusted, timeout=5)
                        self.assertIn(denied.exception.code, (401, 403))
                        denied.exception.close()
                        with self.assertRaises(URLError) as untrusted:
                            urlopen(uri + "/collections", context=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT), timeout=5)
                        self.assertIsInstance(untrusted.exception.reason, ssl.SSLCertVerificationError)
                        # A TLS alert can be surfaced as BadStatusLine by urllib.
                        # A normal plaintext HTTP error response is not a TLS rejection.
                        with self.assertRaises((OSError, BadStatusLine)) as plaintext:
                            urlopen("http://127.0.0.1:6333/collections", timeout=5)
                        self.assertNotIsInstance(plaintext.exception, HTTPError)
                        with urlopen(uri + "/readyz", context=trusted, timeout=5) as response:
                            self.assertEqual(response.status, 200)
                        return
                    time.sleep(1)
                self.fail("Qdrant readiness timeout")

            def stop():
                nonlocal proc, client
                if client is not None:
                    client.close()
                    client = None
                if proc is not None:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=120)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                            self.fail("Qdrant shutdown timeout")
                    self.assertEqual(proc.returncode, 0)
                    proc = None

            try:
                start()
                client.create_collection("smoke", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE))
                client.upsert("smoke", [models.PointStruct(id=123, vector=[0.1, 0.2, 0.3], payload={"text": "restore-test"})], wait=True)
                self.assertEqual(client.count("smoke", exact=True).count, 1)
                os.environ.update(DATA_DIR=str(root / "webui"), APP_DB="sqlite",
                                  DATABASE_URL=f"sqlite:///{root / 'webui.db'}",
                                  WEBUI_SECRET_KEY="ci-only-test-secret",
                                  QDRANT_URI=uri, QDRANT_PREFER_GRPC="false",
                                  QDRANT_API_KEY="test-only-key", ENABLE_PERSISTENT_CONFIG="false")
                (root / "webui").mkdir()
                from open_webui.config import STATIC_SOURCE_DIR
                from open_webui.env import FRONTEND_BUILD_DIR
                from open_webui.retrieval.vector.dbs.qdrant_multitenancy import QdrantClient as WebUIQdrant
                # The wheel frontend must work even on direct imports (not just CLI serve).
                from importlib.metadata import distribution
                bundled = distribution("open-webui").locate_file("open_webui/frontend").resolve()
                self.assertEqual(FRONTEND_BUILD_DIR.resolve(), bundled)
                self.assertEqual(STATIC_SOURCE_DIR.resolve(), (bundled / "static").resolve())
                self.assertTrue((bundled / "index.html").is_file())
                favicon = (bundled / "static" / "favicon.png").read_bytes()
                self.assertTrue(favicon.startswith(b"\x89PNG\r\n\x1a\n"))
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", message="Api key is used with an insecure connection.")
                    adapter = WebUIQdrant()
                for tenant, label in [("ci-knowledge-a", "alpha"), ("ci-knowledge-b", "beta")]:
                    adapter.insert(tenant, [{"id": str(uuid4()), "text": label, "vector": [0.1, 0.2, 0.3], "metadata": {"source": label}}])
                def verify_adapter():
                    self.assertEqual(adapter.search("ci-knowledge-a", [[0.1, 0.2, 0.3]], filter={"source": "alpha"}).documents, [["alpha"]])
                    self.assertEqual(adapter.get("ci-knowledge-b").documents, [["beta"]])
                    self.assertIn("ci-knowledge-a", adapter.list_collections())
                verify_adapter()
                adapter.client.close()
                stop()
                self.assertTrue((backup / "latest.snapshot").is_file())
                # Simulate migration to a fresh container disk while retaining the backup.
                shutil.rmtree(local)
                start()
                points = client.retrieve("smoke", [123], with_payload=True)
                self.assertEqual(points[0].payload["text"], "restore-test")
                self.assertEqual(client.count("smoke", exact=True).count, 1)
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", message="Api key is used with an insecure connection.")
                    adapter = WebUIQdrant()
                verify_adapter()
                adapter.client.close()
                # Exercise the actual HTTP app lifespan and readiness without
                # fetching model weights or sending data to an external provider.
                smoke_env = dict(os.environ, OFFLINE_MODE="true", HF_HUB_OFFLINE="1",
                                 ENABLE_PLUGINS="false", ENABLE_TOOLS="false",
                                 ENABLE_FUNCTIONS="false", ENABLE_TOOL_SERVERS="false",
                                 ENABLE_WEB_SEARCH="false", ENABLE_AUTOMATIONS="false",
                                 ENABLE_OLLAMA_API="false", ENABLE_OPENAI_API="false",
                                 EMBEDDING_ENGINE="openai", RERANKING_MODEL="",
                                 RAG_RERANKING_MODEL="", ENABLE_HYBRID_SEARCH="false",
                                 CORS_ALLOW_ORIGIN="http://127.0.0.1:8090",
                                 OPENAI_API_BASE_URL="http://127.0.0.1:8000/v1",
                                 OPENAI_API_BASE_URLS="http://127.0.0.1:8000/v1",
                                 WEBUI_AUTH="true", ENABLE_SIGNUP="false")
                app = subprocess.Popen(["/opt/webui/bin/open-webui", "serve", "--host", "127.0.0.1", "--port", "8090"], env=smoke_env)
                try:
                    deadline = time.monotonic() + 180
                    while time.monotonic() < deadline:
                        self.assertIsNone(app.poll(), "WebUI exited before readiness")
                        try:
                            with urlopen("http://127.0.0.1:8090/ready", timeout=2) as response:
                                if response.status == 200:
                                    break
                        except (URLError, TimeoutError):
                            time.sleep(1)
                    else:
                        self.fail("WebUI readiness timeout")
                    # A health response alone would also pass for an API-only app.
                    with urlopen("http://127.0.0.1:8090/", timeout=10) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.headers.get_content_type(), "text/html")
                        self.assertEqual(response.read(), (bundled / "index.html").read_bytes())
                    with urlopen("http://127.0.0.1:8090/static/favicon.png", timeout=10) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.headers.get_content_type(), "image/png")
                        self.assertEqual(response.read(), favicon)
                finally:
                    app.terminate()
                    try:
                        app.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        app.kill()
                        app.wait()
            finally:
                stop()


if __name__ == "__main__":
    unittest.main()
