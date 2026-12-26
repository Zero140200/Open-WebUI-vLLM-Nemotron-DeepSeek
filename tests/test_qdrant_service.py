"""Real Qdrant CPU integration: insert, snapshot, remove local data, restore."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from qdrant_client import QdrantClient, models


class QdrantPersistenceTest(unittest.TestCase):
    def test_snapshot_restore(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            local = root / "local"
            backup = root / "backup"
            ready = root / "ready"
            env = dict(os.environ, QDRANT_LOCAL_ROOT=str(local),
                       QDRANT_BACKUP_DIR=str(backup), QDRANT_READY_FILE=str(ready),
                       QDRANT_API_KEY="test-only-key", QDRANT_START_TIMEOUT="90")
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
                        client = QdrantClient(url="http://127.0.0.1:6333", api_key="test-only-key", timeout=10)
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
                stop()
                self.assertTrue((backup / "latest.snapshot").is_file())
                # Simulate migration to a fresh container disk while retaining the backup.
                shutil.rmtree(local)
                start()
                points = client.retrieve("smoke", [123], with_payload=True)
                self.assertEqual(points[0].payload["text"], "restore-test")
                self.assertEqual(client.count("smoke", exact=True).count, 1)
            finally:
                stop()


if __name__ == "__main__":
    unittest.main()
