"""Real PostgreSQL CPU smoke test: migrate via Open WebUI, write, backup, restore."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.parse import quote
from psycopg2.extras import Json

import psycopg2


class PostgresPersistenceTest(unittest.TestCase):
    def test_postgres_restore(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # PostgreSQL runs under its non-root OS account and must traverse parent.
            root.chmod(0o755)
            local, backup, ready = root / "local", root / "backup", root / "ready"
            secret = "test-only-private-password"
            app_url = f"postgresql://openwebui:{quote(secret, safe='')}@127.0.0.1:5432/openwebui"
            env = dict(os.environ, PG_LOCAL_ROOT=str(local),
                       PG_BACKUP_DIR=str(backup), PG_READY_FILE=str(ready),
                       PG_START_TIMEOUT="90", POSTGRES_PASSWORD=secret)
            proc = None

            def start():
                nonlocal proc
                proc = subprocess.Popen([sys.executable, "/opt/router/postgres_service.py"], env=env)
                deadline = time.monotonic() + 100
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        self.fail(f"PostgreSQL supervisor exited: {proc.returncode}")
                    if ready.exists():
                        return
                    time.sleep(1)
                self.fail("PostgreSQL readiness timeout")

            def stop():
                nonlocal proc
                if proc is not None:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=120)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                            self.fail("PostgreSQL shutdown timeout")
                    self.assertEqual(proc.returncode, 0)
                    proc = None

            try:
                start()
                # Verify the exact bundled Open WebUI connector and initial migrations.
                migration_env = dict(os.environ, DATABASE_URL=app_url,
                                     DATA_DIR=str(root / "webui"), WEBUI_SECRET_KEY="ci-only-test-secret",
                                     VECTOR_DB="qdrant", OFFLINE_MODE="true", ENABLE_PERSISTENT_CONFIG="false")
                for key in ("DATABASE_TYPE", "DATABASE_USER", "DATABASE_PASSWORD",
                            "DATABASE_HOST", "DATABASE_PORT", "DATABASE_NAME"):
                    migration_env.pop(key, None)
                (root / "webui").mkdir()
                # Reproduce the real old schema using the exact prior WebUI wheel.
                # The optional path is supplied by CI, not included in the final image.
                legacy_python = os.environ.get("LEGACY_WEBUI_PYTHON")
                if legacy_python:
                    # Use the original wheel assets during the old-schema setup,
                    # not the new image-wide FRONTEND_BUILD_DIR.
                    legacy_frontend = subprocess.check_output(
                        [legacy_python, "-c", "from importlib.metadata import distribution; "
                         "print(distribution('open-webui').locate_file('open_webui/frontend').resolve())"],
                        text=True, timeout=30).strip()
                    legacy_env = dict(migration_env, FRONTEND_BUILD_DIR=legacy_frontend)
                    subprocess.run([legacy_python, "-c",
                                    "import open_webui.config; "
                                    "from open_webui.internal.db import engine; "
                                    "from sqlalchemy import text; "
                                    "from alembic.script import ScriptDirectory; "
                                    "from open_webui.env import OPEN_WEBUI_DIR; "
                                    "head=ScriptDirectory(str(OPEN_WEBUI_DIR / 'migrations')).get_current_head(); "
                                    "c=engine.connect(); assert c.execute(text('SELECT version_num FROM alembic_version')).scalar() == head; c.close()"],
                                   env=legacy_env, check=True, timeout=180)
                    with psycopg2.connect(app_url) as conn, conn.cursor() as cur:
                        cur.execute("""INSERT INTO "user" (id, name, email, role, profile_image_url, created_at, updated_at, last_active_at)
                                    VALUES ('ci-user', 'Synthetic User', 'synthetic@example.invalid', 'admin', '', 1700000000, 1700000000, 1700000000)""")
                        # The legacy ORM supplies client-side boolean defaults; direct SQL must supply them explicitly.
                        cur.execute("INSERT INTO folder (id, user_id, name, is_expanded, created_at, updated_at) VALUES ('ci-folder', 'ci-user', 'Synthetic Folder', TRUE, 1700000000, 1700000000)")
                        cur.execute("INSERT INTO chat (id, user_id, title, chat, folder_id, archived, pinned, meta, created_at, updated_at) VALUES ('ci-chat', 'ci-user', 'Synthetic Chat', %s, 'ci-folder', FALSE, TRUE, %s, 1700000000, 1700000000)",
                                    (Json({"title": "Synthetic Chat", "history": {"messages": {}, "currentId": None}, "messages": []}), Json({})))
                subprocess.run([sys.executable, "-c",
                                "import open_webui.config; "
                                "from open_webui.internal.db import engine; "
                                "from alembic.script import ScriptDirectory; "
                                "from open_webui.env import OPEN_WEBUI_DIR; "
                                "head=ScriptDirectory(str(OPEN_WEBUI_DIR / 'migrations')).get_current_head(); "
                                "from sqlalchemy import text; "
                                "c=engine.connect(); assert c.execute(text('SELECT version_num FROM alembic_version')).scalar() == head; c.close()"],
                               env=migration_env, check=True, timeout=120)
                with psycopg2.connect(app_url) as conn, conn.cursor() as cur:
                    if legacy_python:
                        cur.execute("SELECT title, folder_id, archived, pinned FROM chat WHERE id='ci-chat'")
                        self.assertEqual(cur.fetchone(), ("Synthetic Chat", "ci-folder", False, True))
                        cur.execute("SELECT name, is_expanded FROM folder WHERE id='ci-folder'")
                        self.assertEqual(cur.fetchone(), ("Synthetic Folder", True))
                        cur.execute('SELECT email, role FROM "user" WHERE id=\'ci-user\'')
                        self.assertEqual(cur.fetchone(), ("synthetic@example.invalid", "admin"))
                    cur.execute("SELECT rolsuper FROM pg_roles WHERE rolname=current_user")
                    self.assertFalse(cur.fetchone()[0])
                    cur.execute("CREATE TABLE persistence_smoke (id integer PRIMARY KEY, value text)")
                    cur.execute("INSERT INTO persistence_smoke VALUES (1, 'preserve this')")
                # Exercise the isolated LangGraph environment using the real app database.
                agent_env = dict(os.environ, DATABASE_URL=app_url,
                                 OPENAI_API_KEY="agent-test-only",
                                 LANGGRAPH_CHECKPOINT_KEY="ci-only-agent-checkpoint-secret",
                                 LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
                agent_test = str(Path(__file__).with_name("test_agent.py"))
                checkpoint_id = str(root / "agent-thread")
                subprocess.run(["/opt/agent/bin/python", agent_test, "write", checkpoint_id],
                               env=agent_env, check=True, timeout=120)
                stop()
                self.assertTrue((backup / "latest.dump").is_file())
                shutil.rmtree(local)
                start()
                with psycopg2.connect(app_url) as conn, conn.cursor() as cur:
                    if legacy_python:
                        cur.execute("SELECT title, folder_id, archived, pinned FROM chat WHERE id='ci-chat'")
                        self.assertEqual(cur.fetchone(), ("Synthetic Chat", "ci-folder", False, True))
                        cur.execute("SELECT name, is_expanded FROM folder WHERE id='ci-folder'")
                        self.assertEqual(cur.fetchone(), ("Synthetic Folder", True))
                        cur.execute('SELECT email, role FROM "user" WHERE id=\'ci-user\'')
                        self.assertEqual(cur.fetchone(), ("synthetic@example.invalid", "admin"))
                    cur.execute("SELECT value FROM persistence_smoke WHERE id=1")
                    self.assertEqual(cur.fetchone()[0], "preserve this")
                subprocess.run(["/opt/agent/bin/python", agent_test, "restore", checkpoint_id],
                               env=agent_env, check=True, timeout=120)
            finally:
                stop()


if __name__ == "__main__":
    unittest.main()
