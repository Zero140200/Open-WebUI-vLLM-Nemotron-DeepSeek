"""Offline upgrade policy tests using disposable storage; no real data touched."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from upgrade_guard import VERSION, READY, PENDING


class UpgradeGuardTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.env = dict(os.environ)
        for key in ("WEBUI_UPGRADE_BACKUP_CONFIRMED", "WEBUI_UPGRADE_ALLOW_UNBACKED",
                    "APP_DB", "VECTOR_DB"):
            self.env.pop(key, None)
        self.env.update({name: str(root / folder) for name, folder in (
            ("DATA_DIR", "webui"), ("PG_LOCAL_ROOT", "pg"),
            ("PG_BACKUP_DIR", "pg-backups"), ("QDRANT_LOCAL_ROOT", "qdrant"),
            ("QDRANT_BACKUP_DIR", "qdrant-backups"))})
        self.webui = Path(self.env["DATA_DIR"])

    def run_guard(self, action="begin", expected=0):
        result = subprocess.run([sys.executable, str(ROOT / "upgrade_guard.py"), action],
                                env=self.env, text=True, capture_output=True)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def write(self, env_key, name, data="test"):
        p = Path(self.env[env_key]) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data)
        return p

    def test_empty_and_secret_only_bootstrap(self):
        secret = self.write("DATA_DIR", ".secrets/WEBUI_SECRET_KEY")
        (Path(self.env["PG_LOCAL_ROOT"]) / "data").mkdir(parents=True)
        (Path(self.env["QDRANT_LOCAL_ROOT"]) / "storage").mkdir(parents=True)
        Path(self.env["PG_BACKUP_DIR"]).mkdir()
        self.assertIn("fresh", self.run_guard())
        self.assertEqual(secret.read_text(), "test")
        self.assertTrue((self.webui / PENDING).is_file())
        self.assertFalse((self.webui / READY).exists())

    def test_interrupted_fresh_start_then_ready_then_restart(self):
        self.run_guard()
        self.write("PG_LOCAL_ROOT", "data/PG_VERSION", "16")
        self.write("PG_BACKUP_DIR", "latest.dump")
        self.write("QDRANT_BACKUP_DIR", "latest.snapshot")
        self.write("DATA_DIR", "uploads/file")
        self.assertIn("Resuming", self.run_guard())
        self.assertFalse((self.webui / READY).exists())
        self.run_guard("ready")
        self.assertEqual((self.webui / READY).read_text().strip(), VERSION)
        self.assertFalse((self.webui / PENDING).exists())
        self.run_guard()
        self.run_guard("ready")

    def test_existing_data_is_not_silently_migrated(self):
        for key, name in (
            ("DATA_DIR", "webui.db"),
            ("DATA_DIR", "uploads/original.pdf"),
            ("DATA_DIR", READY),
            ("PG_LOCAL_ROOT", "data/PG_VERSION"),
            ("PG_LOCAL_ROOT", ".initializing"),
            ("PG_BACKUP_DIR", "latest.dump"),
            ("PG_BACKUP_DIR", "previous.dump"),
            ("QDRANT_LOCAL_ROOT", "storage/collection"),
            ("QDRANT_LOCAL_ROOT", ".restore-pending"),
            ("QDRANT_BACKUP_DIR", "latest.snapshot"),
        ):
            with self.subTest(key=key, name=name):
                p = self.write(key, name)
                self.assertIn("existing data", self.run_guard(expected=2))
                self.assertFalse((self.webui / PENDING).exists())
                self.assertEqual(p.read_text(), "test")
                p.unlink()
                root = Path(self.env[key])
                for parent in p.parents:
                    if parent == root:
                        break
                    parent.rmdir()

    def test_confirmed_backup_can_resume(self):
        self.write("DATA_DIR", "webui.db")
        self.env["WEBUI_UPGRADE_BACKUP_CONFIRMED"] = "true"
        self.assertIn("backup-confirmed", self.run_guard())
        self.env.pop("WEBUI_UPGRADE_BACKUP_CONFIRMED")
        self.assertIn("Resuming", self.run_guard())
        self.run_guard("ready")

    def test_explicit_risk_acceptance_never_claims_backup(self):
        p = self.write("PG_BACKUP_DIR", "latest.dump")
        self.env["WEBUI_UPGRADE_ALLOW_UNBACKED"] = "false"
        self.run_guard(expected=2)
        self.env["WEBUI_UPGRADE_ALLOW_UNBACKED"] = "true"
        message = self.run_guard()
        self.assertIn("risk-accepted", message)
        self.assertIn("without a verified independent backup", message)
        self.assertNotIn("backup-confirmed", message)
        self.assertEqual(p.read_text(), "test")

    def test_pending_approval_not_reused_for_changed_storage(self):
        self.run_guard()
        self.env["PG_BACKUP_DIR"] += "-different"
        self.write("PG_BACKUP_DIR", "latest.dump")
        self.run_guard(expected=2)
        self.run_guard("ready", expected=2)
        self.assertFalse((self.webui / READY).exists())

    def test_invalid_pending_and_unapproved_ready_fail_closed(self):
        self.run_guard("ready", expected=2)
        self.write("DATA_DIR", PENDING, "corrupt")
        self.run_guard(expected=2)
        self.run_guard("ready", expected=2)
        self.assertFalse((self.webui / READY).exists())

    def test_launcher_and_image_wiring(self):
        start = (ROOT / "start.sh").read_text()
        self.assertLess(start.index("upgrade_guard.py begin"), start.index("load_secret WEBUI_SECRET_KEY"))
        self.assertLess(start.index("http://127.0.0.1:8080/ready"), start.index("upgrade_guard.py ready"))
        self.assertIn("COPY upgrade_guard.py /opt/router/upgrade_guard.py", (ROOT / "Dockerfile").read_text())
        self.assertIn("!upgrade_guard.py", (ROOT / ".dockerignore").read_text().splitlines())


if __name__ == "__main__":
    unittest.main()
