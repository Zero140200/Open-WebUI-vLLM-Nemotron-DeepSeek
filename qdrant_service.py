"""Supervise local Qdrant and back up full snapshots to persistent storage.

The live database never uses the NFS network volume. Snapshots are regular files,
created locally and atomically copied to the volume. Only one pod may use a
given backup directory.
"""
import contextlib
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import ssl
import subprocess
import tempfile
import threading
import time
import urllib.request

import certifi

log = logging.getLogger("qdrant-supervisor")
logging.basicConfig(level=logging.INFO, format="%(levelname)s [qdrant-supervisor] %(message)s")
STOP = threading.Event()


def interrupted(_signum, _frame):
    STOP.set()


def check_local_disk(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    fs = subprocess.check_output(["stat", "-f", "-c", "%T", str(path)], text=True).strip()
    if fs.startswith(("nfs", "fuse", "cifs", "smb", "9p", "ceph")):
        raise RuntimeError(f"Qdrant live storage requires local POSIX block storage; found {fs}")
    return fs


def atomic_copy(source, destination):
    """Do not replace the last valid backup until the new copy is complete."""
    temp = destination.with_name(destination.name + ".tmp")
    try:
        with source.open("rb") as src, temp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temp, destination)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temp.unlink()


QDRANT_URL = "https://127.0.0.1:6333"


def prepare_tls(directory):
    """Generate a local-only CA and leaf certificate, never persist private keys.

    A new CA is generated on each supervisor launch. Its signing key is destroyed
    before the server starts. The WebUI trust bundle keeps the normal CA roots
    (or the operator's existing bundle) in addition to this ephemeral local CA.
    """
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        work = Path(temp)

        def openssl(*args):
            subprocess.run(["openssl", *args], cwd=work, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-keyout", "ca.key", "-out", "ca.pem", "-days", "366",
                "-sha256", "-subj", "/CN=Private Qdrant Local CA",
                "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
                "-addext", "keyUsage=critical,keyCertSign,cRLSign")
        openssl("req", "-new", "-newkey", "rsa:2048", "-nodes",
                "-keyout", "server.key", "-out", "server.csr",
                "-subj", "/CN=127.0.0.1")
        (work / "server.ext").write_text(
            "basicConstraints=critical,CA:FALSE\n"
            "keyUsage=critical,digitalSignature,keyEncipherment\n"
            "extendedKeyUsage=serverAuth\n"
            "subjectAltName=IP:127.0.0.1,DNS:localhost\n"
        )
        openssl("x509", "-req", "-in", "server.csr", "-CA", "ca.pem",
                "-CAkey", "ca.key", "-CAcreateserial", "-out", "server.pem",
                "-days", "365", "-sha256", "-extfile", "server.ext")
        openssl("verify", "-CAfile", "ca.pem", "-verify_ip", "127.0.0.1",
                "server.pem")
        base = Path(os.getenv("SSL_CERT_FILE") or certifi.where())
        # Never make a previous generated bundle a root of trust on restart.
        if base.resolve() == (directory / "webui-ca-bundle.pem").resolve():
            base = Path(certifi.where())
        (work / "webui-ca-bundle.pem").write_bytes(
            base.read_bytes() + b"\n" + (work / "ca.pem").read_bytes()
        )
        for name in ("ca.pem", "server.pem", "server.key", "webui-ca-bundle.pem"):
            (work / name).chmod(0o600)
            os.replace(work / name, directory / name)
    # The CA key, CSR and serial file are deleted with the temporary directory.
    log.info("Qdrant loopback TLS certificates generated")


def tls_opener(cafile):
    # No external proxy and no disabled hostname/certificate verification.
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=str(cafile))),
    )


class Service:
    def __init__(self):
        self.root = Path(os.getenv("QDRANT_LOCAL_ROOT", "/var/lib/qdrant")).resolve()
        self.storage = self.root / "storage"
        self.snapshots = self.root / "snapshots"
        self.backup = Path(os.getenv("QDRANT_BACKUP_DIR", "/workspace/qdrant-backups")).resolve()
        self.latest = self.backup / "latest.snapshot"
        self.marker = self.root / ".restore-pending"
        self.ready_file = Path(os.getenv("QDRANT_READY_FILE", "/run/qdrant-stack.ready"))
        self.interval = max(60, int(os.getenv("QDRANT_BACKUP_INTERVAL", "300")))
        self.start_timeout = int(os.getenv("QDRANT_START_TIMEOUT", "900"))
        self.tls_dir = Path(os.getenv("QDRANT_TLS_DIR", "/run/qdrant-stack-tls")).resolve()
        self.opener = None
        self.key = os.environ["QDRANT_API_KEY"]
        self.proc = None
        self.ready = False
        if not self.key or self.key.startswith("REPLACE_WITH_PRIVATE_"):
            raise ValueError("A private Qdrant API key is required")

    def request(self, path, method="GET", timeout=10):
        req = urllib.request.Request(QDRANT_URL + path,
                                     headers={"api-key": self.key}, method=method)
        with self.opener.open(req, timeout=timeout) as response:
            return json.load(response)

    def launch(self):
        self.ready_file.unlink(missing_ok=True)
        check_local_disk(self.root)
        self.storage.mkdir(mode=0o700, exist_ok=True)
        self.snapshots.mkdir(mode=0o700, exist_ok=True)
        # Check the actual subpaths as well, in case a user mounted one separately.
        log.info("Qdrant live storage filesystem: %s", check_local_disk(self.storage))
        check_local_disk(self.snapshots)
        self.backup.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.marker.exists():
            raise RuntimeError("Previous snapshot restore was interrupted; inspect local data before retrying")
        prepare_tls(self.tls_dir)
        self.opener = tls_opener(self.tls_dir / "ca.pem")
        command = ["/opt/qdrant/qdrant"]
        restore_local = self.root / "restore.snapshot"
        if not any(self.storage.iterdir()) and self.latest.exists():
            log.info("Restoring Qdrant from persistent snapshot")
            self.marker.touch(mode=0o600)
            atomic_copy(self.latest, restore_local)
            command += ["--storage-snapshot", str(restore_local)]
        env = {k: v for k, v in os.environ.items() if k not in {
            "OPENAI_API_KEY", "OPENAI_API_KEYS", "WEBUI_SECRET_KEY", "POSTGRES_PASSWORD", "DATABASE_URL", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "LANGGRAPH_CHECKPOINT_KEY"
        }}
        env.update({
            "RUN_MODE": "production",
            "QDRANT__TELEMETRY_DISABLED": "true",
            "QDRANT__SERVICE__HOST": "127.0.0.1",
            "QDRANT__SERVICE__HTTP_PORT": "6333",
            "QDRANT__SERVICE__GRPC_PORT": "6334",
            "QDRANT__SERVICE__API_KEY": self.key,
            "QDRANT__SERVICE__ENABLE_TLS": "true",
            "QDRANT__SERVICE__VERIFY_HTTPS_CLIENT_CERTIFICATE": "false",
            "QDRANT__TLS__CERT": str(self.tls_dir / "server.pem"),
            "QDRANT__TLS__KEY": str(self.tls_dir / "server.key"),
            "QDRANT__STORAGE__STORAGE_PATH": str(self.storage),
            "QDRANT__STORAGE__SNAPSHOTS_PATH": str(self.snapshots),
        })
        self.proc = subprocess.Popen(command, cwd="/opt/qdrant", env=env, start_new_session=True)
        deadline = time.monotonic() + self.start_timeout
        while time.monotonic() < deadline and not STOP.is_set():
            if self.proc.poll() is not None:
                raise RuntimeError(f"Qdrant exited with code {self.proc.returncode}")
            try:
                result = self.request("/collections")
                if result.get("status") == "ok":
                    self.marker.unlink(missing_ok=True)
                    restore_local.unlink(missing_ok=True)
                    self.ready_file.parent.mkdir(parents=True, exist_ok=True)
                    self.ready_file.touch(mode=0o600)
                    self.ready = True
                    log.info("Qdrant ready (authenticated, certificate-verified HTTPS)")
                    return
            except (OSError, ValueError):
                pass
            STOP.wait(1)
        raise RuntimeError("Qdrant readiness timed out or shutdown requested")

    def snapshot(self):
        if not self.ready or self.proc.poll() is not None:
            return
        try:
            result = self.request("/snapshots?wait=true", "POST", timeout=600)
            name = result["result"]["name"]
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".snapshot"):
                raise ValueError("Unexpected snapshot filename")
            local = self.snapshots / name
            # Snapshot creation takes place on local block storage. Copy only
            # completed archives to NFS, then atomically replace prior backup.
            if not local.is_file() or not local.stat().st_size:
                raise ValueError("Snapshot file does not exist or is empty")
            atomic_copy(local, self.latest)
            local.unlink()
            log.info("Persistent Qdrant snapshot saved")
        except Exception as exc:
            # Never remove a prior backup on failure or kill a healthy server.
            log.error("Qdrant snapshot failed (%s); previous backup retained", type(exc).__name__)

    def close(self):
        self.ready_file.unlink(missing_ok=True)
        if self.proc is not None and self.proc.poll() is None:
            if self.ready:
                self.snapshot()
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()

    def run(self):
        try:
            self.launch()
            next_backup = time.monotonic() + self.interval
            while not STOP.wait(1):
                if self.proc.poll() is not None:
                    raise RuntimeError(f"Qdrant stopped with code {self.proc.returncode}")
                if time.monotonic() >= next_backup:
                    self.snapshot()
                    next_backup = time.monotonic() + self.interval
        finally:
            self.close()


if __name__ == "__main__":
    os.umask(0o077)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    Service().run()
