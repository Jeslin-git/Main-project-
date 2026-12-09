import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from google.genai.errors import APIError

from experiments import gen_check
from src.gen_scheduling import generate
from src.llm import DEFAULT_MODEL


class GeneratedCheckAPIError(APIError):
    def __init__(self, code, message):
        Exception.__init__(self, message)
        self.code = code


class GeneratedCheckTests(unittest.TestCase):
    def test_rate_limit_stops_without_retry(self):
        error = GeneratedCheckAPIError(429, "quota exceeded")
        log = io.StringIO()
        with (
            patch.object(gen_check, "generate_text", side_effect=error) as generate_text,
            patch.object(gen_check.time, "sleep") as sleep,
            redirect_stdout(log),
        ):
            with self.assertRaises(SystemExit) as raised:
                gen_check.call("prompt")

        self.assertEqual(raised.exception.code, 1)
        generate_text.assert_called_once()
        sleep.assert_not_called()
        self.assertIn("429/RESOURCE_EXHAUSTED", log.getvalue())

    def test_retries_503_then_returns(self):
        error = GeneratedCheckAPIError(503, "service unavailable")
        with (
            patch.object(
                gen_check,
                "generate_text",
                side_effect=[error, "ANSWER: 12"],
            ) as generate_text,
            patch.object(gen_check.time, "sleep") as sleep,
        ):
            self.assertEqual(gen_check.call("prompt"), "ANSWER: 12")

        self.assertEqual(generate_text.call_count, 2)
        sleep.assert_called_once_with(10)

    def test_same_error_three_times_stops(self):
        error = GeneratedCheckAPIError(504, "gateway timeout")
        log = io.StringIO()
        with (
            patch.object(gen_check, "generate_text", side_effect=error) as generate_text,
            patch.object(gen_check.time, "sleep") as sleep,
            redirect_stdout(log),
        ):
            with self.assertRaises(SystemExit) as raised:
                gen_check.call("prompt")

        self.assertEqual(raised.exception.code, 1)
        self.assertEqual(generate_text.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [10, 20])
        self.assertIn("same error occurred 3 times in a row", log.getvalue())

    def test_report_includes_unparseable_answer_and_usage_totals(self):
        problem = generate(1, seed=100)[0]
        result = gen_check._make_result(problem, "No final answer.")
        cache_key = gen_check._cache_path(
            problem["text"], DEFAULT_MODEL, 0.0
        ).stem

        with tempfile.TemporaryDirectory() as temp_dir:
            usage_path = Path(temp_dir) / "usage.jsonl"
            usage_path.write_text(
                json.dumps(
                    {
                        "model": DEFAULT_MODEL,
                        "cache_key": cache_key,
                        "total_tokens": 7,
                        "estimated_cost_usd": 0.00002,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with patch.object(gen_check, "CACHE_DIR", Path(temp_dir)):
                report = gen_check.build_report([problem], [result])

        self.assertIn("Problems: 1", report)
        self.assertIn("UNPARSEABLE answers: 1/1", report)
        self.assertIn(f"{problem['id']}: <no ANSWER: line>", report)
        self.assertIn("Tokens: 7", report)
        self.assertIn("Estimated cost: $0.00002000 USD", report)


if __name__ == "__main__":
    unittest.main()
