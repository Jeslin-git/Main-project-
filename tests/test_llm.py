import json
import tempfile
import unittest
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


class GenerateTextTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.temp_dir.name)
        self.cache_patch = patch.object(llm, "CACHE_DIR", self.cache_dir)
        self.cache_patch.start()
        self.addCleanup(self.cache_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def test_caches_response_and_logs_estimated_cost(self):
        response = SimpleNamespace(
            text="hello",
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=50,
                total_token_count=150,
            ),
        )
        client = FakeClient(response)

        with (
            patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}),
            patch.object(llm.genai, "Client", return_value=client),
        ):
            self.assertEqual(
                llm.generate_text(
                    "say hello",
                    input_cost_per_million_tokens=1.0,
                    output_cost_per_million_tokens=2.0,
                ),
                "hello",
            )
            self.assertEqual(llm.generate_text("say hello"), "hello")
        self.assertEqual(client.models.generate_content.call_count, 1)
        client.close.assert_called_once_with()

        events = [
            json.loads(line)
            for line in (self.cache_dir / "usage.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        self.assertEqual(events[0]["total_tokens"], 150)
        self.assertAlmostEqual(events[0]["estimated_cost_usd"], 0.0002)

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


if __name__ == "__main__":
    unittest.main()
