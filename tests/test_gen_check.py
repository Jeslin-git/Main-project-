import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from google.genai.errors import APIError

from experiments import gen_check
from src.gen_advanced_scheduling import generate_advanced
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

    def test_hard_results_require_all_valid_hours(self):
        problem = {
            "id": "AH_100_0000",
            "answer_mode": "all",
            "names": ["m"],
            "text": "Schedule a test meeting.",
            "gen_settings": {
                "n_people": 6,
                "n_extra": 8,
                "time_zones": False,
                "negation": True,
            },
            "ground_truth": {
                "feasible": True,
                "solutions": [{"m": 9}, {"m": 10}, {"m": 14}],
            },
        }

        correct = gen_check._make_result(problem, "ANSWER: 9, 10, 14")
        incomplete = gen_check._make_result(problem, "ANSWER: 9, 14")
        with patch.object(gen_check, "_usage_totals", return_value=None):
            report = gen_check.build_report([problem], [incomplete])

        self.assertTrue(correct["correct"])
        self.assertFalse(correct["unparseable"])
        self.assertFalse(incomplete["correct"])
        self.assertIn("hard (exact solution set) mode", report)
        self.assertIn("6-8: 0.0% (1 problems)", report)
        self.assertIn("8-12: 0.0% (1 problems)", report)
        self.assertIn("ANSWER: 9, 14", report)

    def test_advanced_results_score_half_hour_and_multi_meeting_answers(self):
        problems = generate_advanced(12, seed=100)
        half_hour = next(
            problem for problem in problems if problem["variant"] == "half_hour_all"
        )
        half_hour_truth = half_hour["ground_truth"]["solutions"]
        half_hour_answer = (
            "ANSWER: "
            + ", ".join(
                f"{solution['m'] // 2:02d}:{(solution['m'] % 2) * 30:02d}"
                for solution in half_hour_truth
            )
            if half_hour_truth
            else "ANSWER: none"
        )
        half_hour_result = gen_check._make_result(half_hour, half_hour_answer)
        self.assertTrue(half_hour_result["correct"])
        self.assertFalse(half_hour_result["unparseable"])

        multi = next(
            problem
            for problem in problems
            if problem["answer_mode"] == "schedule"
            and problem["ground_truth"]["feasible"]
        )
        schedule = multi["ground_truth"]["solutions"][0]
        multi_answer = "ANSWER: " + ", ".join(
            f"{meeting}={start // 2:02d}:{(start % 2) * 30:02d}"
            for meeting, start in schedule.items()
        )
        multi_result = gen_check._make_result(multi, multi_answer)
        self.assertTrue(multi_result["correct"])
        self.assertFalse(multi_result["unparseable"])
        with patch.object(gen_check, "_usage_totals", return_value=None):
            report = gen_check.build_report(
                [half_hour, multi],
                [half_hour_result, multi_result],
            )
        self.assertIn("advanced mixed mode", report)
        self.assertIn("half_hour_all: 100.0% (1 problems)", report)
        self.assertIn(f"{multi['variant']}: 100.0% (1 problems)", report)


if __name__ == "__main__":
    unittest.main()
