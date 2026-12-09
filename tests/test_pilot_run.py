import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from google.genai.errors import APIError

from experiments import pilot_run
from src.llm import DEFAULT_MODEL


class PilotAPIError(APIError):
    def __init__(self, code, message):
        Exception.__init__(self, message)
        self.code = code


class PilotRunTests(unittest.TestCase):
    def test_rate_limit_stops_without_retry(self):
        error = PilotAPIError(429, "RESOURCE_EXHAUSTED")
        log = io.StringIO()
        with (
            patch.object(pilot_run, "generate_text", side_effect=error) as generate,
            patch.object(pilot_run.time, "sleep") as sleep,
            redirect_stdout(log),
        ):
            with self.assertRaises(SystemExit) as raised:
                pilot_run.call("prompt")

        self.assertEqual(raised.exception.code, 1)
        generate.assert_called_once()
        sleep.assert_not_called()
        self.assertIn("429/RESOURCE_EXHAUSTED", log.getvalue())

    def test_same_retryable_error_three_times_stops(self):
        error = PilotAPIError(503, "service unavailable")
        log = io.StringIO()
        with (
            patch.object(pilot_run, "generate_text", side_effect=error) as generate,
            patch.object(pilot_run.time, "sleep") as sleep,
            redirect_stdout(log),
        ):
            with self.assertRaises(SystemExit) as raised:
                pilot_run.call("prompt")

        self.assertEqual(raised.exception.code, 1)
        self.assertEqual(generate.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [10, 20])
        self.assertIn("same error occurred 3 times in a row", log.getvalue())

    def test_retries_transient_error_then_returns(self):
        error = PilotAPIError(503, "service unavailable")
        with (
            patch.object(
                pilot_run,
                "generate_text",
                side_effect=[error, "ANSWER: 11"],
            ) as generate,
            patch.object(pilot_run.time, "sleep") as sleep,
        ):
            self.assertEqual(pilot_run.call("prompt"), "ANSWER: 11")

        self.assertEqual(generate.call_count, 2)
        sleep.assert_called_once_with(10)

    def test_report_summarizes_answers_and_usage_log(self):
        problem = {
            "id": "sched_p01",
            "tier": "easy",
            "text": "Schedule a meeting.",
            "names": ["m"],
            "ground_truth": {
                "feasible": True,
                "solutions": [{"m": 11}],
            },
        }
        raw = [
            {
                "id": "sched_p01",
                "tier": "easy",
                "correct_of_3": 1,
                "outputs": [
                    "ANSWER: 11",
                    "No final answer.",
                    "ANSWER: unsure",
                ],
            }
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            usage_path = Path(temp_dir) / "usage.jsonl"
            cache_key = pilot_run._cache_path(
                problem["text"] + "\n\n(sample 1)", DEFAULT_MODEL, 0.0
            ).stem
            usage_path.write_text(
                json.dumps(
                    {
                        "model": DEFAULT_MODEL,
                        "cache_key": cache_key,
                        "total_tokens": 20,
                        "estimated_cost_usd": 0.0001,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with patch.object(pilot_run, "CACHE_DIR", Path(temp_dir)):
                report = pilot_run.build_report([problem], raw)

        self.assertIn("easy      33.3% (1 problems)", report)
        self.assertIn("UNPARSEABLE answers: 2/3", report)
        self.assertIn("Missing ANSWER: line: 1", report)
        self.assertIn("Malformed ANSWER: line: 1", report)
        self.assertIn("sched_p01", report)
        self.assertIn("Tokens: 20", report)
        self.assertIn("Estimated cost: $0.00010000 USD", report)


if __name__ == "__main__":
    unittest.main()
