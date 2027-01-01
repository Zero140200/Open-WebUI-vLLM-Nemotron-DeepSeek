"""Offline validation of synthetic fixtures and evaluation transport/result handling."""
import importlib.util
from pathlib import Path
import unittest
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluation_runner", ROOT / "evaluations/run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.cases = runner.load_cases(ROOT / "evaluations/cases.json")
        self.prompt = (ROOT / "prompts/evidence-review.md").read_text()
        self.case = self.cases[0]

    def test_qwen_and_compatible_model_selection(self):
        self.assertEqual(runner.selected_models("all"), ("deepseek", "nemotron", "qwen"))
        self.assertEqual(runner.selected_models("both"), ("deepseek", "nemotron"))
        self.assertEqual(runner.selected_models("qwen"), ("qwen",))
        self.assertEqual(runner.payload("qwen", "question", "guided", self.prompt, 4096)["model"], "qwen")

    def test_fixture_coverage_and_payload(self):
        self.assertEqual(len(self.cases), 5)
        self.assertEqual(len({c["id"] for c in self.cases}), 5)
        baseline = runner.payload("deepseek", "question", "baseline", self.prompt, 4096)
        guided = runner.payload("deepseek", "question", "guided", self.prompt, 4096)
        self.assertEqual(baseline["messages"], [{"role": "user", "content": "question"}])
        self.assertEqual(guided["messages"][0], {"role": "system", "content": self.prompt})
        self.assertEqual(guided["messages"][1], baseline["messages"][0])
        user = runner.payload("nemotron", "question", "guided", self.prompt, 4096, "user")
        self.assertEqual(len(user["messages"]), 1)
        self.assertIn(self.prompt, user["messages"][0]["content"])
        self.assertFalse(guided["stream"])
        self.assertEqual(guided["max_tokens"], baseline["max_tokens"])

    def evaluate(self, request):
        return runner.evaluate("nemotron", self.case, "guided", self.prompt, 4096, "system", "test-only", 10, request)

    def test_explicit_temperature_is_sent_and_logged(self):
        def reply(data, key, timeout):
            self.assertEqual(data["temperature"], 0.2)
            return {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]}
        record = runner.evaluate("nemotron", self.case, "guided", self.prompt, 4096, "system", "test-only", 10, reply, temperature=0.2)
        self.assertEqual(record["temperature"], 0.2)
        self.assertEqual(record["status"], "complete")

    def test_completed_and_truncated_results_are_distinct(self):
        for finish, status in [("stop", "complete"), ("length", "incomplete"), (None, "incomplete")]:
            response = {"choices": [{"message": {"content": "answer", "reasoning_content": "hidden"}, "finish_reason": finish}], "usage": {"completion_tokens": 12}}
            result = self.evaluate(lambda *args: response)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["answer"], "answer")
            self.assertNotIn("reasoning_content", result)
            self.assertEqual(result["review_status"], "manual_review_required")
            self.assertNotIn("test-only", repr(result))

    def test_empty_or_malformed_response(self):
        for response in ({}, {"choices": []}, {"choices": [{"message": {"content": None, "reasoning_content": "reasoning only"}}]}):
            self.assertEqual(self.evaluate(lambda *args: response)["status"], "error")

    def test_http_error_does_not_log_secret_or_body(self):
        def fail(*args):
            raise urllib.error.HTTPError(runner.ENDPOINT, 503, "sensitive test-only marker", {}, None)
        result = self.evaluate(fail)
        self.assertEqual(result["error"], "HTTP 503")
        self.assertNotIn("test-only", repr(result))


if __name__ == "__main__":
    unittest.main()
