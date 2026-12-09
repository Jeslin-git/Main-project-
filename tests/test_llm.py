import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from google.genai.errors import APIError

from src import llm


class FakeClient:
    def __init__(self, response):
        self.models = SimpleNamespace(generate_content=Mock())
        self.models.generate_content.return_value = response
        self.close = Mock()


class RetryableAPIError(APIError):
    def __init__(self, code):
        Exception.__init__(self, f"HTTP {code}")
        self.code = code


class DailyQuotaAPIError(APIError):
    def __init__(self):
        Exception.__init__(self, "429 daily quota limit exceeded")
        self.code = 429


class GenerateTextTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.temp_dir.name)
        self.cache_patch = patch.object(llm, "CACHE_DIR", self.cache_dir)
        self.cache_patch.start()
        self.addCleanup(self.cache_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)
        llm.RUNNING_TOTAL_TOKENS = 0
        llm.RUNNING_TOTAL_ESTIMATED_COST_USD = 0.0

    def test_caches_response_and_logs_estimated_cost(self):
        response = SimpleNamespace(
            text="hello",
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=50,
                thoughts_token_count=20,
                total_token_count=170,
            ),
        )
        client = FakeClient(response)

        log = io.StringIO()
        with redirect_stdout(log):
            with (
                patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}),
                patch.object(llm.genai, "Client", return_value=client) as client_factory,
            ):
                self.assertEqual(
                    llm.generate_text("say hello", temperature=0.25), "hello"
                )
                self.assertEqual(
                    llm.generate_text("say hello", temperature=0.25), "hello"
                )
        self.assertEqual(client.models.generate_content.call_count, 1)
        client.close.assert_called_once_with()
        self.assertEqual(
            client_factory.call_args.kwargs["http_options"].timeout,
            llm.REQUEST_TIMEOUT_MS,
        )
        self.assertEqual(
            client.models.generate_content.call_args.kwargs["config"].temperature,
            0.25,
        )

        events = [
            json.loads(line)
            for line in (self.cache_dir / "usage.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        self.assertEqual(events[0]["output_tokens"], 70)
        self.assertEqual(events[0]["thoughts_tokens"], 20)
        self.assertEqual(events[0]["total_tokens"], 170)
        self.assertAlmostEqual(events[0]["estimated_cost_usd"], 0.000205)
        self.assertIn("cost=$0.00020500", log.getvalue())
        self.assertIn("running total=170 tokens", log.getvalue())

    def test_retries_transient_api_errors(self):
        response = SimpleNamespace(
            text="retried",
            usage_metadata=SimpleNamespace(
                prompt_token_count=1,
                candidates_token_count=1,
                total_token_count=2,
            ),
        )
        client = FakeClient(response)
        client.models.generate_content.side_effect = [
            RetryableAPIError(503),
            response,
        ]

        with (
            patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}),
            patch.object(llm.genai, "Client", return_value=client),
            patch.object(llm.time, "sleep") as sleep,
        ):
            self.assertEqual(
                llm.generate_text("retry me", max_retries=1), "retried"
            )

        self.assertEqual(client.models.generate_content.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_requires_api_key_for_owned_client(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
                llm.generate_text("missing key")

    def test_daily_quota_error_is_not_retried(self):
        client = FakeClient(None)
        client.models.generate_content.side_effect = DailyQuotaAPIError()

        with (
            patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}),
            patch.object(llm.genai, "Client", return_value=client),
            patch.object(llm.time, "sleep") as sleep,
        ):
            with self.assertRaises(DailyQuotaAPIError):
                llm.generate_text("daily quota", max_retries=3)

        self.assertEqual(client.models.generate_content.call_count, 1)
        sleep.assert_not_called()

    def test_cache_key_includes_model_prompt_and_temperature(self):
        baseline = llm._cache_path("same prompt", "gemini-3.8-flash", 0.0)
        other_model = llm._cache_path("same prompt", "gemini-3.8-pro", 0.0)
        other_prompt = llm._cache_path("different prompt", "gemini-3.8-flash", 0.0)
        other_temperature = llm._cache_path("same prompt", "gemini-3.8-flash", 0.5)

        self.assertNotEqual(baseline, other_model)
        self.assertNotEqual(baseline, other_prompt)
        self.assertNotEqual(baseline, other_temperature)


if __name__ == "__main__":
    unittest.main()
