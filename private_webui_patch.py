"""Fail closed if the selected Open WebUI wheel or patch differs from reviewed sources."""
import argparse
import ast
import hashlib
import importlib.metadata
from pathlib import Path

VERSION = '0.14.3'
SOURCE_HASHES = {
    '__init__.py': '4e7b2b691eba7fac3953daf4a911af947b97cd6cf1f37b5987fd4cac06045a7c',
    'main.py': '0cde0a265a955bcea5670813986d09a813a41b0aee77b54f49343283c1270241',
    'utils/middleware.py': '14714b38f3a0cd8065d35a31cae65d16ee7c9f0e3223538406d42b3105777513',
    'routers/chats.py': '6abb47a8e54f4ce6da6fdef47a0f9cf191fc9f4058ac9f6f996e9f5fe6c27332',
    'routers/retrieval.py': 'b2ed29aa208b5480bfa91e759cefcd3fbd58d409eb61d50dc9c7cef2ad9b6a11',
    'tools/builtin.py': '18504d0fbc341110baf4aa59d5a61024589142db5f87b8f098a151f7712b9ba3',
}
PATCHED_HASHES = {'__init__.py': 'e69d7d4fecd6fc62443a3d161978ee13c533aff029905d0580180ab80b53d747',
 'main.py': '99dd8be545ec8d9b07d940abcd28ce03e8fd68a75730a1117219880be98261ae',
 'utils/middleware.py': '7e816b72493a99bc7ce87010bf5f0ae19e4ccde74109886c0f7d72bf820fd7e8',
 'routers/chats.py': '116dc77a2ebfcd1a87a1dfd995cdc184a55e2363ad8695e127460bb139a60a0c',
 'routers/retrieval.py': '95564c55bb24ee3d0b8ad58d537db6018885ae25a63ce32c406a1178424d90aa',
 'tools/builtin.py': '543ff4369ace8d9acac299567da6fbb879ab5be5cb1ab0a8c19c396465aec63c'}
SHARED_ROUTES = {
    'get_shared_session_user_chat_list', 'get_shared_chat_by_id', 'clone_shared_chat_by_id',
    'share_chat_by_id', 'update_shared_chat_access_by_id', 'get_shared_chat_access_by_id',
}
WEB_ROUTES = {'search_web', 'process_web', 'process_url', 'process_web_search'}
WEB_TOOLS = {'search_web', 'fetch_url'}
DENIED_SHARE = "raise HTTPException(status_code=403, detail='Chat sharing disabled on this private stack')"
DENIED_WEB = "raise HTTPException(status_code=403, detail='General web access disabled on this private stack')"
DENIED_TOOL = "return JSONCodec.dumps({'error': 'General web access disabled on this private stack'})"
LEGACY = "metadata['params'] = dict(metadata.get('params') or {})\nmetadata['params']['function_calling'] = 'legacy'"


def digest(source):
    return hashlib.sha256(source.encode('utf-8')).hexdigest()


def insert_at_functions(source, names, statement):
    lines = source.splitlines(keepends=True)
    edits = []
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names:
            first = n.body[1] if ast.get_docstring(n) is not None else n.body[0]
            edits.append((n.name, first.lineno - 1, first.col_offset))
    if len(edits) != len(names) or {e[0] for e in edits} != names:
        raise RuntimeError('Unexpected function targets')
    for _, row, col in sorted(edits, key=lambda e: e[1], reverse=True):
        lines[row:row] = [' ' * col + line + '\n' for line in statement.splitlines()]
    return ''.join(lines)


def redact_logs(source):
    """Retain static operational logging but never interpolate request/exception data."""
    lines = source.splitlines(keepends=True)
    edits = []
    for n in ast.walk(ast.parse(source)):
        if not isinstance(n, ast.Expr) or not isinstance(n.value, ast.Call):
            continue
        c = n.value
        f = c.func
        if not isinstance(f, ast.Attribute) or not isinstance(f.value, ast.Name) or f.value.id != 'log':
            continue
        if f.attr not in {'debug', 'info', 'warning', 'error', 'exception', 'critical', 'log'}:
            continue
        static = len(c.args) == 1 and isinstance(c.args[0], ast.Constant) and isinstance(c.args[0].value, str) and not c.keywords
        if static and f.attr != 'exception':
            continue
        level = f.attr if f.attr in {'debug', 'info', 'warning', 'error', 'critical'} else 'error'
        edits.append((n.lineno - 1, n.end_lineno, n.col_offset, level))
    for start, end, col, level in sorted(edits, reverse=True):
        lines[start:end] = [' ' * col + f"log.{level}('Private WebUI event at source line {start+1}; details redacted')\n"]
    return ''.join(lines)


def patch_launcher(source):
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'uvicorn.run']
    if len(calls) != 2 or any(k.arg == 'access_log' for n in calls for k in n.keywords):
        raise RuntimeError('Unexpected launcher')
    lines = source.splitlines(keepends=True)
    for n in sorted(calls, key=lambda n: n.lineno, reverse=True):
        lines[n.end_lineno-1:n.end_lineno-1] = [' ' * (n.col_offset + 4) + 'access_log=False,\n']
    return ''.join(lines)


def transform(path, source):
    if path == '__init__.py':
        return patch_launcher(source)
    if path == 'main.py':
        return redact_logs(source)
    if path == 'utils/middleware.py':
        return insert_at_functions(redact_logs(source), {'process_chat_payload'}, LEGACY)
    if path == 'routers/chats.py':
        return insert_at_functions(source, SHARED_ROUTES, DENIED_SHARE)
    if path == 'routers/retrieval.py':
        return insert_at_functions(source, WEB_ROUTES, DENIED_WEB)
    if path == 'tools/builtin.py':
        return insert_at_functions(source, WEB_TOOLS, DENIED_TOOL)
    raise RuntimeError('Unknown patch target')


def verify(root):
    for path, expected in PATCHED_HASHES.items():
        source = (root / path).read_text(encoding='utf-8')
        if digest(source) != expected:
            raise RuntimeError(f'Patched source mismatch: {path}')
        ast.parse(source)
    if set(PATCHED_HASHES) != set(SOURCE_HASHES):
        raise RuntimeError('Incomplete patch verification')


def patch(root):
    outputs = {}
    for path, expected in SOURCE_HASHES.items():
        source = (root / path).read_text(encoding='utf-8')
        if digest(source) != expected:
            raise RuntimeError(f'Unreviewed upstream source: {path}')
        result = transform(path, source)
        ast.parse(result)
        if digest(result) != PATCHED_HASHES.get(path):
            raise RuntimeError(f'Unexpected transformed source: {path}')
        outputs[path] = result
    for path, result in outputs.items():
        (root / path).write_text(result, encoding='utf-8')
    verify(root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    dist = importlib.metadata.distribution('open-webui')
    if dist.version != VERSION:
        raise RuntimeError(f'Unsupported Open WebUI version: {dist.version}')
    root = Path(dist.locate_file('open_webui'))
    (verify if args.check else patch)(root)
    print(f'Open WebUI {VERSION} private-stack patch verified')


if __name__ == '__main__':
    main()
