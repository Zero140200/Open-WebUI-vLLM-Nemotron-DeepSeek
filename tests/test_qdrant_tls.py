"""Offline certificate/hostname validation with a real TLS handshake."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import ssl
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import URLError
from urllib.request import urlopen

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qdrant_service import prepare_tls, tls_opener


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ready")

    def log_message(self, *_args):
        pass


class QdrantTLS(unittest.TestCase):
    def test_local_ca_and_certificate(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ):
            os.environ.pop("SSL_CERT_FILE", None)
            # Keep this offline test independent of host proxy configuration.
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                         "http_proxy", "https_proxy", "all_proxy"):
                os.environ.pop(name, None)
            directory = Path(temp) / "tls"
            prepare_tls(directory)
            self.assertEqual({p.name for p in directory.iterdir()}, {
                "ca.pem", "server.pem", "server.key", "webui-ca-bundle.pem"
            })
            self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
            for p in directory.iterdir():
                self.assertEqual(p.stat().st_mode & 0o777, 0o600)
            # A boot generates a new CA; a stale CA cannot validate the new leaf.
            old_ca = (directory / "ca.pem").read_bytes()
            prepare_tls(directory)
            self.assertNotEqual(old_ca, (directory / "ca.pem").read_bytes())
            self.assertIn((directory / "ca.pem").read_bytes(),
                          (directory / "webui-ca-bundle.pem").read_bytes())
            result = subprocess.run([
                "openssl", "verify", "-CAfile", str(directory / "ca.pem"),
                "-verify_ip", "192.0.2.1", str(directory / "server.pem")
            ], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            with HTTPServer(("127.0.0.1", 0), Handler) as server:
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                context.load_cert_chain(directory / "server.pem", directory / "server.key")
                server.socket = context.wrap_socket(server.socket, server_side=True)
                worker = threading.Thread(target=server.serve_forever, daemon=True)
                worker.start()
                uri = f"https://127.0.0.1:{server.server_port}/"
                try:
                    with tls_opener(directory / "ca.pem").open(uri, timeout=5) as response:
                        self.assertEqual(response.read(), b"ready")
                    with urlopen(uri, context=ssl.create_default_context(
                        cafile=str(directory / "webui-ca-bundle.pem")
                    ), timeout=5) as response:
                        self.assertEqual(response.read(), b"ready")
                    # qdrant-client's HTTPX transport loads SSL_CERT_FILE by default.
                    os.environ["SSL_CERT_FILE"] = str(directory / "webui-ca-bundle.pem")
                    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
                    os.environ["no_proxy"] = os.environ["NO_PROXY"]
                    with httpx.Client(timeout=5) as client:
                        self.assertEqual(client.get(uri).text, "ready")
                    with self.assertRaises(URLError) as failure:
                        urlopen(uri, context=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT), timeout=5)
                    self.assertIsInstance(failure.exception.reason, ssl.SSLCertVerificationError)
                    with self.assertRaises(OSError):
                        urlopen(uri.replace("https:", "http:"), timeout=5)
                finally:
                    server.shutdown()
                    worker.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
