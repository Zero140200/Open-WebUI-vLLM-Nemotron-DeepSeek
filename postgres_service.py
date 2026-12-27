"""Manage the private Open WebUI PostgreSQL server with portable logical backups."""
import contextlib
import logging
import os
from pathlib import Path
import pwd
import shutil
import signal
import subprocess
import threading
import time

logging.basicConfig(level=logging.INFO, format="%(levelname)s [postgres-supervisor] %(message)s")
log = logging.getLogger("postgres-supervisor")
STOP = threading.Event()
DB = "openwebui"


def on_signal(_signum, _frame):
    STOP.set()


def atomic_copy(source, dest):
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        with source.open("rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def local_storage(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    fs = subprocess.check_output(["stat", "-f", "-c", "%T", str(path)], text=True).strip()
    if fs.startswith(("nfs", "fuse", "cifs", "smb", "9p", "ceph")):
        raise RuntimeError(f"PostgreSQL live storage must use local block storage; found {fs}")
    return fs


class Service:
    def __init__(self):
        candidates = list(Path("/usr/lib/postgresql").glob("*/bin/postgres"))
        if not candidates:
            raise RuntimeError("PostgreSQL server binary not installed")
        self.bin = max(candidates, key=lambda p: int(p.parent.parent.name)).parent
        self.root = Path(os.getenv("PG_LOCAL_ROOT", "/var/lib/pg-stack")).resolve()
        self.data = self.root / "data"
        self.socket_dir = self.root / "socket"
        self.pending = self.root / ".initializing"
        self.backup_dir = Path(os.getenv("PG_BACKUP_DIR", "/workspace/postgres-backups")).resolve()
        self.latest = self.backup_dir / "latest.dump"
        self.previous = self.backup_dir / "previous.dump"
        self.ready_file = Path(os.getenv("PG_READY_FILE", "/run/postgres-stack.ready"))
        self.interval = max(60, int(os.getenv("PG_BACKUP_INTERVAL", "60")))
        self.start_timeout = int(os.getenv("PG_START_TIMEOUT", "300"))
        self.secret = os.environ["POSTGRES_PASSWORD"]
        if not self.secret or any(ord(c) < 32 for c in self.secret):
            raise ValueError("POSTGRES_PASSWORD must be nonempty without control characters")
        self.proc = None
        self.ready = False
        self.user = pwd.getpwnam("postgres")
        # Do not pass unrelated API keys or caller PG* variables to the server.
        self.clean_env = {k: v for k, v in os.environ.items() if not k.startswith("PG")
                          and k not in {"DATABASE_URL", "POSTGRES_PASSWORD", "OPENAI_API_KEY",
                                        "OPENAI_API_KEYS", "WEBUI_SECRET_KEY", "QDRANT_API_KEY",
                                        "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "LANGGRAPH_CHECKPOINT_KEY"}}
        self.clean_env["LC_ALL"] = "C.UTF-8"
        self.app_env = dict(self.clean_env, PGPASSWORD=self.secret,
                            PGHOST="127.0.0.1", PGPORT="5432", PGUSER=DB, PGDATABASE=DB,
                            PGCONNECT_TIMEOUT="5")

    def as_postgres(self, tool, *args, **kwargs):
        return subprocess.run(["runuser", "-u", "postgres", "--", str(self.bin / tool), *args],
                              env=self.clean_env, check=True, **kwargs)

    def admin(self, sql):
        result = self.as_postgres("psql", "-X", "-qAt", "-v", "ON_ERROR_STOP=1",
                                  "-h", str(self.socket_dir), "-p", "5432", "-d", "postgres",
                                  input=sql, text=True, capture_output=True)
        return result.stdout.strip()

    def client(self, tool, *args, **kwargs):
        return subprocess.run([str(self.bin / tool), *args], env=self.app_env,
                              check=True, **kwargs)

    def launch(self):
        self.ready_file.unlink(missing_ok=True)
        log.info("PostgreSQL live storage filesystem: %s", local_storage(self.root))
        local_storage(self.data)
        local_storage(self.socket_dir)
        self.backup_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        for p in (self.root, self.data, self.socket_dir):
            os.chown(p, self.user.pw_uid, self.user.pw_gid)
            p.chmod(0o700)
        if self.pending.exists():
            raise RuntimeError("Previous database initialization or restoration was interrupted; do not overwrite local data")
        fresh = not (self.data / "PG_VERSION").exists()
        if fresh:
            if any(self.data.iterdir()):
                raise RuntimeError("Refusing to initialize a nonempty, unrecognized PostgreSQL data directory")
            self.pending.touch(mode=0o600)
            self.as_postgres("initdb", "-D", str(self.data), "--encoding=UTF8",
                             "--locale=C.UTF-8", "--auth-local=peer", "--auth-host=scram-sha-256")
        self.proc = subprocess.Popen(
            ["runuser", "-u", "postgres", "--", str(self.bin / "postgres"),
             "-D", str(self.data), "-h", "127.0.0.1", "-p", "5432", "-k", str(self.socket_dir),
             "-c", "password_encryption=scram-sha-256"],
            env=self.clean_env, start_new_session=True,
        )
        deadline = time.monotonic() + self.start_timeout
        while time.monotonic() < deadline and not STOP.is_set():
            if self.proc.poll() is not None:
                raise RuntimeError(f"PostgreSQL exited with code {self.proc.returncode}")
            try:
                if self.admin("SELECT 1;") == "1":
                    break
            except subprocess.CalledProcessError:
                STOP.wait(1)
        else:
            raise RuntimeError("PostgreSQL readiness timed out or shutdown was requested")

        # Private app role; password is passed via stdin, never command-line argv.
        # Escape the SQL literal explicitly with standard-conforming strings.
        literal = "'" + self.secret.replace("'", "''") + "'"
        if self.admin("SELECT 1 FROM pg_roles WHERE rolname='openwebui';") != "1":
            self.admin("CREATE ROLE openwebui LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE;")
        self.admin("SET standard_conforming_strings=on; ALTER ROLE openwebui PASSWORD " + literal + ";")
        if self.admin("SELECT 1 FROM pg_database WHERE datname='openwebui';") != "1":
            self.admin("CREATE DATABASE openwebui OWNER openwebui;")
        if fresh and self.latest.exists():
            log.info("Restoring PostgreSQL from persistent logical backup")
            archive = self.root / "restore.dump"
            atomic_copy(self.latest, archive)
            self.client("pg_restore", "--exit-on-error", "--single-transaction",
                        "--no-owner", "--no-privileges", "--dbname", DB, str(archive))
            archive.unlink()
        self.client("psql", "-X", "-qAt", "-v", "ON_ERROR_STOP=1", "-c", "SELECT 1",
                    stdout=subprocess.DEVNULL)
        self.pending.unlink(missing_ok=True)
        self.ready_file.parent.mkdir(parents=True, exist_ok=True)
        self.ready_file.touch(mode=0o600)
        self.ready = True
        log.info("PostgreSQL ready (private loopback, app role is not a superuser)")

    def snapshot(self):
        if not self.ready or self.proc.poll() is not None:
            return
        archive = self.root / "backup.dump"
        try:
            self.client("pg_dump", "--format=custom", "--no-owner", "--no-privileges",
                        "--file", str(archive), DB, timeout=600)
            self.client("pg_restore", "--list", str(archive), stdout=subprocess.DEVNULL, timeout=60)
            if not archive.is_file() or not archive.stat().st_size:
                raise RuntimeError("Empty backup")
            if self.latest.exists():
                atomic_copy(self.latest, self.previous)
            atomic_copy(archive, self.latest)
            log.info("Persistent PostgreSQL backup saved")
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            log.error("PostgreSQL backup failed (%s); previous backup retained", type(exc).__name__)
        finally:
            archive.unlink(missing_ok=True)

    def close(self):
        self.ready_file.unlink(missing_ok=True)
        if self.proc is not None and self.proc.poll() is None:
            if self.ready:
                self.snapshot()
            try:
                self.as_postgres("pg_ctl", "-D", str(self.data), "-m", "fast", "-w",
                                 "-t", "25", "stop", timeout=30)
                self.proc.wait(timeout=10)
            except (subprocess.SubprocessError, OSError):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGTERM)
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    self.proc.wait()

    def run(self):
        try:
            self.launch()
            due = time.monotonic() + self.interval
            while not STOP.wait(1):
                if self.proc.poll() is not None:
                    raise RuntimeError(f"PostgreSQL stopped with code {self.proc.returncode}")
                if time.monotonic() >= due:
                    self.snapshot()
                    due = time.monotonic() + self.interval
        finally:
            self.close()


if __name__ == "__main__":
    os.umask(0o077)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    Service().run()
