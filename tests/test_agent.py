"""Exercise the actual LangGraph/PG implementation with synthetic local model responses."""
import argparse
import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, "/opt/agent-app")
import agent_service as agent
from fastapi.testclient import TestClient
import psycopg

MARKER = "PRIVATE_SYNTHETIC_CHECKPOINT_TEST_ONLY"
PRIMARY = "PRIMARY_REVIEW_MARKER"
SECONDARY = "INDEPENDENT_REVIEW_MARKER"
FINAL = "FINAL_RECONCILED_MARKER"
AUTH = {"Authorization": "Bearer agent-test-only"}
BODY = {"model": agent.ALIAS, "messages": [{"role": "user", "content": MARKER}]}


def write(path):
    calls = []

    async def infer(alias, prompt, max_tokens, *, stage):
        assert stage in {"primary", "independent", "reconcile"}
        calls.append(alias)
        assert max_tokens > 0
        if "FAIL_STAGE" in prompt or ("FAIL_INDEPENDENT" in prompt and stage == "independent"):
            raise agent.WorkflowError("Synthetic stage failure")
        assert MARKER in prompt
        if alias == "deepseek":
            assert PRIMARY not in prompt
            return PRIMARY
        if PRIMARY not in prompt:
            return SECONDARY
        assert SECONDARY in prompt
        return FINAL

    with patch.object(agent, "call_model", infer), TestClient(agent.app) as client:
        url = "/v1/chat/completions"
        assert client.get("/health").json()["workflow"] == agent.ALIAS
        assert client.post(url, json=BODY).status_code == 401
        assert client.post(url, headers=AUTH, json=dict(BODY, tools=[{"type":"function"}])).status_code == 400
        response = client.post(url, headers=AUTH, json=BODY)
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == FINAL
        assert calls == ["deepseek", "nemotron", "nemotron"]
        run_id = response.headers["X-Agent-Run-ID"]
        Path(path).write_text(run_id)
        with client.stream("POST", url, headers=AUTH, json=dict(BODY, stream=True)) as response:
            assert response.status_code == 200
            assert response.headers["X-Agent-Run-ID"] != run_id
            events = response.read().decode()
            assert FINAL in events and "data: [DONE]" in events
        assert calls == ["deepseek", "nemotron", "nemotron"] * 2
        failure = dict(BODY, messages=[{"role":"user", "content":"FAIL_STAGE"}])
        response = client.post(url, headers=AUTH, json=failure)
        assert response.status_code == 503
        assert calls[-1] == "deepseek" and len(calls) == 7
        assert FINAL not in response.text
        failure = dict(BODY, messages=[{"role":"user", "content":MARKER + " FAIL_INDEPENDENT"}])
        with client.stream("POST", url, headers=AUTH, json=dict(failure, stream=True)) as response:
            assert response.status_code == 200
            events = response.read().decode()
            assert "Workflow stopped" in events and "No final review was produced" in events
            assert FINAL not in events and PRIMARY not in events and SECONDARY not in events
        assert calls[-2:] == ["deepseek", "nemotron"] and len(calls) == 9

    # Check that sensitive test text is not present in serialized checkpoint values.
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT checkpoint::text, metadata::text FROM langgraph_agent.checkpoints")
            rows = cur.fetchall()
            assert rows
            for row in rows:
                assert MARKER not in str(row) and PRIMARY not in str(row)
            cur.execute("SELECT type, blob FROM langgraph_agent.checkpoint_blobs WHERE blob IS NOT NULL")
            blobs = cur.fetchall()
            assert any("+aes" in kind for kind, _ in blobs)
            assert all(MARKER.encode() not in bytes(blob) for _, blob in blobs)
    print("LangGraph: authenticating, independent passes, streaming, fail-closed and encrypted checkpoint verified")


async def restore(path):
    async with agent.checkpoint_saver() as saver:
        graph = agent.compile_graph(saver)
        state = await graph.aget_state({"configurable": {"thread_id": Path(path).read_text()}})
        assert state.values["final"]["text"] == FINAL
        assert MARKER in state.values["request"]["transcript"]
    print("LangGraph encrypted checkpoint survived actual PostgreSQL restore")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["write", "restore"])
    parser.add_argument("path")
    args = parser.parse_args()
    if args.mode == "write":
        write(args.path)
    else:
        asyncio.run(restore(args.path))
