"""Resolve exact allowed browser origins without trusting wildcard origins."""
import os
import re
from urllib.parse import urlsplit


def origins(configured="", pod_id=""):
    local = ["http://localhost:8080", "http://127.0.0.1:8080"]
    configured = configured.strip()
    values = configured.split(";") if configured and configured != "*" else []
    if pod_id:
        if not re.fullmatch(r"[A-Za-z0-9-]+", pod_id):
            raise ValueError("Invalid RunPod pod ID")
        values.append(f"https://{pod_id.lower()}-8080.proxy.runpod.net")
    values += local
    validated = []
    for raw in values:
        value = raw.strip()
        parsed = urlsplit(value)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or
                parsed.username or parsed.password or parsed.path or parsed.query or
                parsed.fragment or "*" in value or any(c.isspace() for c in value)):
            raise ValueError("CORS origins must be exact HTTP(S) scheme + host + optional port")
        # Accessing .port validates malformed ports.
        _ = parsed.port
        if value not in validated:
            validated.append(value)
    return ";".join(validated)


if __name__ == "__main__":
    print(origins(os.getenv("CORS_ALLOW_ORIGIN", ""), os.getenv("RUNPOD_POD_ID", "")))
