"""Guard the first Open WebUI launch without confusing bootstrap files with legacy data."""
import json
import os
from pathlib import Path
import sys
import tempfile

VERSION = "0.14.3"
READY = ".private-stack-webui-version"
PENDING = ".private-stack-webui-upgrade-pending"
REASONS = {"fresh", "backup-confirmed", "risk-accepted"}


def path(name, default):
    return Path(os.environ.get(name) or default).resolve()


def storage():
    return {
        "webui": path("DATA_DIR", "/workspace/webui"),
        "pg_local": path("PG_LOCAL_ROOT", "/var/lib/pg-stack"),
        "pg_backups": path("PG_BACKUP_DIR", "/workspace/postgres-backups"),
        "qdrant_local": path("QDRANT_LOCAL_ROOT", "/var/lib/qdrant"),
        "qdrant_backups": path("QDRANT_BACKUP_DIR", "/workspace/qdrant-backups"),
    }


def present(p):
    return p.exists() or p.is_symlink()


def populated(p, ignore=()):
    # Unknown files, including previous backups and interrupted restores, count
    # as existing data. Empty service directories alone do not.
    if p.is_symlink():
        return True
    try:
        return any(entry.name not in ignore for entry in p.iterdir())
    except FileNotFoundError:
        return False
    except NotADirectoryError:
        return True


def read(p):
    try:
        return p.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None


def atomic_write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=p.name + ".", dir=p.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(value + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, p)
    finally:
        Path(temporary).unlink(missing_ok=True)


def pending_record(paths, reason):
    return {
        "version": VERSION,
        "reason": reason,
        "storage": {name: str(p) for name, p in paths.items()},
        "app_db": os.environ.get("APP_DB") or "postgresql",
        "vector_db": os.environ.get("VECTOR_DB") or "qdrant",
    }


def approved_pending(paths):
    raw = read(paths["webui"] / PENDING)
    if raw is None:
        return None
    try:
        record = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(record, dict):
        return None
    reason = record.get("reason")
    if isinstance(reason, str) and reason in REASONS and record == pending_record(paths, reason):
        return reason
    return None


def existing_data(paths):
    webui = paths["webui"]
    pg = paths["pg_local"]
    qdrant = paths["qdrant_local"]
    return (
        # A generated secrets directory is not proof of a legacy database.
        populated(webui, ignore=(".secrets",))
        or populated(pg / "data")
        or present(pg / ".initializing")
        or populated(paths["pg_backups"])
        or populated(qdrant / "storage")
        or populated(qdrant / "snapshots")
        or present(qdrant / ".restore-pending")
        or present(qdrant / "restore.snapshot")
        or populated(paths["qdrant_backups"])
    )


def begin(paths):
    webui = paths["webui"]
    if read(webui / READY) == VERSION:
        return 0
    reason = approved_pending(paths)
    if reason:
        print(f"Resuming Open WebUI {VERSION} startup ({reason}); readiness not yet recorded.", flush=True)
        return 0
    if not existing_data(paths):
        reason = "fresh"
    elif os.environ.get("WEBUI_UPGRADE_ALLOW_UNBACKED") == "true":
        reason = "risk-accepted"
        print("WARNING: proceeding without a verified independent backup; migration may be irreversible.", file=sys.stderr, flush=True)
    elif os.environ.get("WEBUI_UPGRADE_BACKUP_CONFIRMED") == "true":
        reason = "backup-confirmed"
    else:
        print(
            f"Open WebUI {VERSION} startup detected existing data. "
            "Set WEBUI_UPGRADE_BACKUP_CONFIRMED=true only after verifying independent backups, "
            "or explicitly accept the risk with WEBUI_UPGRADE_ALLOW_UNBACKED=true. "
            "No data has been modified by the upgrade guard. See README.",
            file=sys.stderr, flush=True,
        )
        return 2
    # Record approval BEFORE creating databases/secrets or invoking migrations.
    # A retry of this same version and storage configuration needs no new waiver.
    atomic_write(webui / PENDING, json.dumps(pending_record(paths, reason), sort_keys=True))
    print(f"Open WebUI {VERSION} startup authorized ({reason}); awaiting readiness.", flush=True)
    return 0


def ready(paths):
    webui = paths["webui"]
    if read(webui / READY) != VERSION:
        if not approved_pending(paths):
            raise RuntimeError("No matching startup approval; refusing to mark ready")
        atomic_write(webui / READY, VERSION)
    (webui / PENDING).unlink(missing_ok=True)
    return 0


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("begin", "ready"):
        return 2
    try:
        return (begin if sys.argv[1] == "begin" else ready)(storage())
    except (OSError, UnicodeError, RuntimeError) as exc:
        print(f"Open WebUI upgrade guard failed ({type(exc).__name__}); inspect storage before retrying.", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
