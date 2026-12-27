"""Fail-closed privacy patch for the pinned Open WebUI 0.6.32 wheel."""
import argparse
import ast
import importlib.metadata
from pathlib import Path

VERSION = "0.6.32"
# These are unconditional stdout writes in the upstream pinned release. Logging
# configuration alone does not prevent them.
PRINTS = {
    'print("Final form_data:", form_data)',
    'print("Final metadata:", metadata)',
    'print("Final events:", events)',
    'print("tool_call", tool_call)',
    'print(kwargs)', 'print(client)', 'print(await client.list_tool_specs())',
    'print(f"Tool {tool_function_name} result: {tool_result}", tool_result_files, tool_result_embeds)',
}
SHARED_ROUTES = {"get_shared_chat_by_id", "clone_shared_chat_by_id", "share_chat_by_id"}
DENY = 'raise HTTPException(status_code=403, detail="Chat sharing disabled on this private stack")'


def patch_middleware(source):
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Expr)
             and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
             and node.value.func.id == "print"]
    expected = {ast.dump(ast.parse(expr).body[0].value) for expr in PRINTS}
    observed = {ast.dump(node.value) for node in calls}
    if observed != expected or len(calls) != len(expected):
        raise RuntimeError("Unexpected upstream middleware stdout calls; review the pinned wheel")
    for node in sorted(calls, key=lambda n: n.lineno, reverse=True):
        indent = " " * node.col_offset
        lines[node.lineno - 1:node.end_lineno] = [indent + "pass  # private stack: no data-bearing stdout\n"]
    result = "".join(lines)
    ast.parse(result)
    return result


def patch_chats(source):
    tree = ast.parse(source)
    routes = [node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)
              and node.name in SHARED_ROUTES]
    if {node.name for node in routes} != SHARED_ROUTES or len(routes) != len(SHARED_ROUTES):
        raise RuntimeError("Unexpected upstream chat sharing routes")
    lines = source.splitlines(keepends=True)
    for node in sorted(routes, key=lambda n: n.lineno, reverse=True):
        first = node.body[0]
        lines[first.lineno - 1:first.lineno - 1] = [" " * first.col_offset + DENY + "\n"]
    result = "".join(lines)
    ast.parse(result)
    return result


def patch_launcher(source):
    needle = '        forwarded_allow_ips="*",\n        workers=UVICORN_WORKERS,'
    if source.count(needle) != 1:
        raise RuntimeError("Unexpected upstream WebUI launcher")
    return source.replace(needle, '        access_log=False,\n' + needle)


def verify(root):
    middleware = ast.parse((root / "utils/middleware.py").read_text())
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
           and node.func.id == "print" for node in ast.walk(middleware)):
        raise RuntimeError("Unpatched WebUI middleware print")
    chats = ast.parse((root / "routers/chats.py").read_text())
    routes = {node.name: node for node in chats.body if isinstance(node, ast.AsyncFunctionDef)}
    expected = ast.dump(ast.parse(DENY).body[0])
    for name in SHARED_ROUTES:
        if name not in routes or ast.dump(routes[name].body[0]) != expected:
            raise RuntimeError("Unpatched shared chat route")
    if "access_log=False," not in (root / "__init__.py").read_text():
        raise RuntimeError("WebUI access logging not disabled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dist = importlib.metadata.distribution("open-webui")
    if dist.version != VERSION:
        raise RuntimeError("Review privacy patch before changing Open WebUI version")
    root = Path(dist.locate_file("open_webui"))
    if not args.check:
        updates = {"utils/middleware.py": patch_middleware,
                   "routers/chats.py": patch_chats,
                   "__init__.py": patch_launcher}
        patched = {name: edit((root / name).read_text()) for name, edit in updates.items()}
        for name, source in patched.items():
            (root / name).write_text(source)
    verify(root)
    print("Private WebUI patch verified: prompt stdout, chat sharing, access logs")


if __name__ == "__main__":
    main()
