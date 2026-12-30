"""No network, model weights, or private data required."""
import ast
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from privacy_config import origins
from private_webui_patch import (SHARED_ROUTES, WEB_ROUTES, WEB_TOOLS, DENIED_SHARE,
    DENIED_WEB, DENIED_TOOL, LEGACY, SOURCE_HASHES, PATCHED_HASHES, patch, transform)


class PrivacyTest(unittest.TestCase):
    def test_origins(self):
        self.assertEqual(origins("*", "abc123"), "https://abc123-8080.proxy.runpod.net;http://localhost:8080;http://127.0.0.1:8080")
        self.assertIn("https://private.example.org", origins("https://private.example.org"))
        for invalid in ["https://*.example.org", "https://host/path", "https://user@host", "https://host;*", "null"]:
            with self.assertRaises(ValueError):
                origins(invalid)

    def test_denial_routes(self):
        for path, names, denial in [
            ('routers/chats.py', SHARED_ROUTES, DENIED_SHARE),
            ('routers/retrieval.py', WEB_ROUTES, DENIED_WEB),
            ('tools/builtin.py', WEB_TOOLS, DENIED_TOOL),
        ]:
            source = ''.join(f'async def {name}():\n    """doc"""\n    return "synthetic"\n' for name in sorted(names))
            result = transform(path, source)
            for node in ast.parse(result).body:
                self.assertEqual(ast.get_docstring(node), 'doc')
                self.assertEqual(ast.dump(node.body[1]), ast.dump(ast.parse(denial).body[0]))
            with self.assertRaises(RuntimeError):
                transform(path, 'async def unexpected(): pass\n')

    def test_logs_and_legacy(self):
        source = ('async def process_chat_payload(metadata):\n'
                  '    log.debug("payload: %s", private)\n'
                  '    log.exception("failed")\n'
                  '    log.warning("static")\n')
        result = transform('utils/middleware.py', source)
        self.assertNotIn('payload:', result)
        self.assertNotIn('log.exception', result)
        self.assertIn('log.warning("static")', result)
        self.assertEqual(ast.dump(ast.parse(result).body[0].body[0]), ast.dump(ast.parse(LEGACY).body[0]))

    def test_launcher(self):
        result = transform('__init__.py', 'uvicorn.run(\n    app,\n)\nuvicorn.run(\n    app,\n)\n')
        self.assertEqual(result.count('access_log=False'), 2)
        ast.parse(result)
        with self.assertRaises(RuntimeError):
            transform('__init__.py', 'pass\n')

    def test_exact_hash_guard(self):
        self.assertEqual(set(SOURCE_HASHES), set(PATCHED_HASHES))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in SOURCE_HASHES:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text('pass\n')
            with self.assertRaisesRegex(RuntimeError, 'Unreviewed upstream'):
                patch(root)
            self.assertTrue(all((root / name).read_text() == 'pass\n' for name in SOURCE_HASHES))

    def test_legal_source_in_build_context(self):
        root = Path(__file__).resolve().parents[1]
        self.assertIn('!legal_research.py', (root / '.dockerignore').read_text().splitlines())


if __name__ == '__main__':
    unittest.main()
