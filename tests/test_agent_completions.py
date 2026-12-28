"""Exercise the actual stage request/parser/retry path with synthetic HTTP responses."""
import asyncio
import io
import json
import logging
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = ["/opt/agent-app", str(Path(__file__).resolve().parents[1])]
import httpx
import agent_service as agent

PROMPT = "PRIVATE_SYNTHETIC_SOURCE"
REASONING = "PRIVATE_SYNTHETIC_REASONING"
PARTIAL = "PRIVATE_SYNTHETIC_PARTIAL"
ANSWER = "Completed synthetic answer."


def completion(finish, content, reasoning=None):
    message = {"content": content, "reasoning_content": reasoning}
    return httpx.Response(200, json={
        "choices": [{"finish_reason": finish, "message": message}],
        "usage": {"prompt_tokens": 53, "completion_tokens": 4096,
                  "completion_tokens_details": {"reasoning_tokens": 3900}},
    })


async def simulate(responses, alias="nemotron", cap=8192, stage="independent", thinking=2048):
    calls = []
    remaining = iter(responses)
    original = httpx.AsyncClient

    def handler(request):
        assert request.headers["Authorization"] == "Bearer synthetic"
        assert str(request.url) == agent.ROUTER
        calls.append(json.loads(request.content))
        assert PROMPT in calls[-1]["messages"][0]["content"]
        assert REASONING not in calls[-1]["messages"][0]["content"]
        assert PARTIAL not in calls[-1]["messages"][0]["content"]
        response = next(remaining)
        if isinstance(response, Exception):
            raise response
        return response

    def client(**kwargs):
        return original(transport=httpx.MockTransport(handler), **kwargs)

    with patch.object(agent.httpx, "AsyncClient", side_effect=client), \
         patch.object(agent, "INITIAL_TOKENS", 4096), \
         patch.object(agent, "MAX_ATTEMPTS", 2), \
         patch.object(agent, "NEMOTRON_THINKING_TOKENS", thinking), \
         patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic"}):
        try:
            result = await agent.call_model(alias, PROMPT, cap, stage=stage)
            return calls, result, None
        except agent.WorkflowError as exc:
            return calls, None, str(exc)


async def run():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    old_level = agent.log.level
    agent.log.addHandler(handler)
    agent.log.setLevel(logging.INFO)
    try:
        calls, answer, error = await simulate([
            completion("length", PARTIAL, REASONING),
            completion("stop", ANSWER, REASONING)])
        assert answer == ANSWER and error is None
        assert [r["max_tokens"] for r in calls] == [4096, 8192]
        assert all(r["thinking_token_budget"] == 2048 for r in calls)

        calls, answer, error = await simulate([
            completion("stop", None, REASONING),
            completion("stop", ANSWER)], alias="deepseek", stage="primary")
        assert answer == ANSWER and error is None
        assert all("thinking_token_budget" not in r for r in calls)

        calls, answer, error = await simulate([
            completion("length", PARTIAL), completion("length", PARTIAL)],
            cap=512, stage="reconcile")
        assert answer is None and "reconcile" in error and "512-token" in error
        assert len(calls) == 2 and all(r["max_tokens"] == 512 for r in calls)
        assert all(r["thinking_token_budget"] == 256 for r in calls)

        calls, answer, error = await simulate([
            completion("stop", "<think>" + REASONING + "</think>"),
            completion("stop", ANSWER)])
        assert answer == ANSWER and error is None and len(calls) == 2

        calls, answer, error = await simulate([
            httpx.Response(400, json={"error": {"param": "thinking_token_budget", "message": PROMPT}}),
            completion("stop", ANSWER)])
        assert answer == ANSWER and error is None
        assert "thinking_token_budget" in calls[0] and "thinking_token_budget" not in calls[1]

        calls, answer, error = await simulate([
            httpx.Response(400, json={"error": {"message": PROMPT}})])
        assert answer is None and "400" in error and len(calls) == 1 and PROMPT not in error

        calls, answer, error = await simulate([completion("stop", ANSWER)], thinking=0)
        assert answer == ANSWER and "thinking_token_budget" not in calls[0]

        for reason in ["tool_calls", None, PROMPT]:
            calls, answer, error = await simulate([completion(reason, PARTIAL)])
            assert answer is None and "finish_reason=" in error and len(calls) == 1
            assert PROMPT not in error and PARTIAL not in error
        calls, answer, error = await simulate([httpx.Response(200, json={"choices": []})])
        assert answer is None and "invalid completion" in error and len(calls) == 1
        calls, answer, error = await simulate([httpx.ReadTimeout(PROMPT)])
        assert answer is None and "timed out" in error and len(calls) == 1 and PROMPT not in error
        logs = stream.getvalue()
        assert "finish=length" in logs and "stage=reconcile" in logs
        assert "reasoning_tokens=3900" in logs and "reasoning_present=True" in logs
        assert all(value not in logs for value in [PROMPT, REASONING, PARTIAL, ANSWER, "Bearer synthetic"])
    finally:
        agent.log.removeHandler(handler)
        agent.log.setLevel(old_level)

    body = {"model": agent.ALIAS, "messages": [{"role": "user", "content": "test"}]}
    for invalid in (0, -1, True, "100"):
        try:
            agent.validate_request(dict(body, max_tokens=invalid))
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid client token limit accepted")
    assert agent.validate_request(dict(body, max_tokens=512))["final_tokens"] == 512
    assert agent.validate_request(dict(body, max_tokens=99999))["final_tokens"] == agent.FINAL_TOKENS
    assert agent.validate_request(dict(body, max_completion_tokens=123, max_tokens=512))["final_tokens"] == 123
    print("Agent stage completion parsing, bounded retry, token caps, reasoning compatibility and safe diagnostics passed")


if __name__ == "__main__":
    asyncio.run(run())
