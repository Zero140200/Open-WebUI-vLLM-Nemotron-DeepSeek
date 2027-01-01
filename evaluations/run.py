#!/usr/bin/env python3
"""Run synthetic evidence reasoning comparisons against the private local router."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent.parent
ENDPOINT = "http://127.0.0.1:8000/v1/chat/completions"
LEGACY_MODELS = ("deepseek", "nemotron")
MODELS = (*LEGACY_MODELS, "qwen")


def selected_models(selection):
    if selection == "all":
        return MODELS
    if selection == "both":
        return LEGACY_MODELS
    return (selection,)


def load_cases(path):
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Evaluation cases must be a non-empty list")
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"] or case["id"] in seen:
            raise ValueError("Missing or duplicate case ID")
        seen.add(case["id"])
        if not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            raise ValueError("Missing case prompt")
        if not isinstance(case.get("rubric"), list) or not case["rubric"] or not all(isinstance(s, str) and s.strip() for s in case["rubric"]):
            raise ValueError("Missing review rubric")
    return cases


def payload(model, question, profile, prompt, max_tokens, role="system", temperature=None):
    messages = [{"role": "user", "content": question}]
    if profile == "guided":
        if role == "system":
            messages.insert(0, {"role": "system", "content": prompt})
        else:
            messages[0]["content"] = prompt + "\n\nQuestion:\n" + question
    data = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": False}
    if temperature is not None:
        data["temperature"] = temperature
    return data


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_completion(data, key, timeout):
    # Fixed loopback endpoint; never send the router key or prompts to any external host.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    req = urllib.request.Request(ENDPOINT, data=json.dumps(data).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as reply:
        return json.load(reply)


def result_fields(reply):
    choice = reply["choices"][0]
    message = choice["message"]
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Missing final answer (reasoning alone is not a result)")
    finish = choice.get("finish_reason")
    return {"answer": content, "finish_reason": finish,
            "usage": reply.get("usage"), "reported_model": reply.get("model"),
            "status": "complete" if finish == "stop" else "incomplete"}


def evaluate(model, case, profile, prompt, max_tokens, role, key, timeout, request=request_completion, temperature=None):
    record = {"model": model, "case_id": case["id"], "profile": profile,
              "question": case["prompt"], "rubric": case["rubric"],
              "review_status": "manual_review_required",
              "max_tokens": max_tokens, "temperature": temperature, "prompt_role": role if profile == "guided" else None}
    started = time.monotonic()
    try:
        response = request(payload(model, case["prompt"], profile, prompt, max_tokens, role, temperature), key, timeout)
        record.update(result_fields(response))
    except urllib.error.HTTPError as exc:
        record.update(status="error", error=f"HTTP {exc.code}")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        record.update(status="error", error=type(exc).__name__)
    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODELS, "both", "all"), default="both",
                        help="both = existing DeepSeek/Nemotron pair; all = all three base models")
    parser.add_argument("--mode", choices=("baseline", "guided", "both"), default="guided")
    parser.add_argument("--prompt-role", choices=("system", "user"), default="system")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=None, help="Explicit matched sampling temperature for all requests")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/evaluations"))
    args = parser.parse_args()
    if args.max_tokens <= 0 or args.timeout <= 0:
        parser.error("Token and timeout limits must be positive")
    if args.temperature is not None and (not math.isfinite(args.temperature) or not 0 <= args.temperature <= 2):
        parser.error("Temperature must be between 0 and 2")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        secret = Path(os.environ.get("DATA_DIR", "/workspace/webui")) / ".secrets/OPENAI_API_KEY"
        try:
            key = secret.read_text(encoding="utf-8").strip()
        except OSError:
            parser.error("Set OPENAI_API_KEY to the private router key or use the stack's saved key")
    if not key:
        parser.error("Router key is empty")

    cases = load_cases(ROOT / "evaluations/cases.json")
    prompt = (ROOT / "prompts/evidence-review.md").read_text(encoding="utf-8")
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    models = selected_models(args.model)
    modes = ("baseline", "guided") if args.mode == "both" else (args.mode,)
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.output_dir / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex + ".jsonl")
    # Exclusive creation, restrictive mode, incremental durable results for long GPU runs.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    incomplete = 0
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        for model in models:
            for mode in modes:
                for case in cases:
                    record = evaluate(model, case, mode, prompt, args.max_tokens, args.prompt_role, key, args.timeout, temperature=args.temperature)
                    record["profile_sha256"] = prompt_hash if mode == "guided" else None
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    os.fsync(out.fileno())
                    print(f"{model} / {mode} / {case['id']}: {record['status']}", flush=True)
                    incomplete += record["status"] != "complete"
    print(f"Results: {path}; {incomplete} incomplete/error; all answers require manual rubric review.")
    return 1 if incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
