"""No network, model weights, or private data required."""
import ast
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from privacy_config import origins
from private_webui_patch import PRINTS, SHARED_ROUTES, patch_middleware, patch_chats, patch_launcher, verify


class PrivacyTest(unittest.TestCase):
    def test_origins(self):
        self.assertEqual(origins("*", "abc123"), "https://abc123-8080.proxy.runpod.net;http://localhost:8080;http://127.0.0.1:8080")
        self.assertIn("https://private.example.org", origins("https://private.example.org"))
        for invalid in ["https://*.example.org", "https://host/path", "https://user@host", "https://host;*", "null"]:
            with self.assertRaises(ValueError):
                origins(invalid)

    def test_patch_and_verify(self):
        source = "async def run():\n" + "".join("    " + call + "\n" for call in sorted(PRINTS))
        chats = "".join(f"async def {name}():\n    return 'synthetic'\n" for name in sorted(SHARED_ROUTES))
        launcher = 'uvicorn.run(\n        forwarded_allow_ips="*",\n        workers=UVICORN_WORKERS,\n)'
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "utils").mkdir()
            (root / "routers").mkdir()
            (root / "utils/middleware.py").write_text(patch_middleware(source))
            (root / "routers/chats.py").write_text(patch_chats(chats))
            (root / "__init__.py").write_text(patch_launcher(launcher))
            verify(root)
            with self.assertRaises(RuntimeError):
                patch_middleware(source + "    print('unexpected new payload')\n")
            with self.assertRaises(RuntimeError):
                patch_chats("async def unexpected(): pass\n")
            with self.assertRaises(RuntimeError):
                patch_launcher("pass\n")


if __name__ == "__main__":
    unittest.main()
