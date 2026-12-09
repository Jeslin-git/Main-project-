import hashlib
import json
import math
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from google import genai
from google.genai.errors import APIError
from google.genai.types import GenerateContentConfig


DEFAULT_MODEL = "gemini-3.8-flash"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache" / "llm"


def _cache_path(prompt: str, model: str) -> Path:
    key = json.dumps(
        {"model": model, "prompt": prompt}, ensure_ascii=False, sort_keys=True
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.json"


def _write_json_atomically(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temporary_path = Path(file.name)
            json.dump(value, file, ensure_ascii=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _log_usage(
    model: str,
    usage: object,
    input_cost_per_million_tokens: float | None,
    output_cost_per_million_tokens: float | None,
) -> None:
    prompt_tokens = getattr(usage, "prompt_token_count", None)
    output_tokens = getattr(usage, "candidates_token_count", None)
    total_tokens = getattr(usage, "total_token_count", None)
    estimated_cost = None

    if input_cost_per_million_tokens is not None and output_cost_per_million_tokens is not None:
        if prompt_tokens is not None and output_tokens is not None:
            estimated_cost = (
                prompt_tokens * input_cost_per_million_tokens
                + output_tokens * output_cost_per_million_tokens
            ) / 1_000_000

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": estimated_cost,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with (CACHE_DIR / "usage.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(event, ensure_ascii=False) + "\n")


def generate_text(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    max_retries: int = 3,
    input_cost_per_million_tokens: float | None = None,
    output_cost_per_million_tokens: float | None = None,
) -> str:
    """Generate text with Gemini, caching responses and recording token usage."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not model:
        raise ValueError("model must be a non-empty string")
    if (
        not isinstance(max_retries, int)
        or isinstance(max_retries, bool)
        or max_retries < 0
    ):
        raise ValueError("max_retries must be a non-negative integer")
    for name, price in (
        ("input_cost_per_million_tokens", input_cost_per_million_tokens),
        ("output_cost_per_million_tokens", output_cost_per_million_tokens),
    ):
        if price is not None and (not math.isfinite(price) or price < 0):
            raise ValueError(f"{name} must be a finite non-negative number")

    cache_path = _cache_path(prompt, model)
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as file:
            cached = json.load(file)
        if not isinstance(cached, dict) or not isinstance(cached.get("text"), str):
            raise ValueError(f"Invalid cached response in {cache_path}")
        return cached["text"]

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY before calling Gemini.")
    client = genai.Client(api_key=api_key)

    try:
        for attempt in range(max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=GenerateContentConfig(temperature=0),
                )
                break
            except APIError as error:
                if (
                    error.code not in RETRYABLE_STATUS_CODES
                    or attempt == max_retries
                ):
                    raise
                time.sleep(min(2**attempt, 8))

        text = response.text
        if not isinstance(text, str) or not text:
            raise RuntimeError("Gemini returned no text content.")

        usage = response.usage_metadata
        _log_usage(
            model,
            usage,
            input_cost_per_million_tokens,
            output_cost_per_million_tokens,
        )
        _write_json_atomically(cache_path, {"text": text})
        return text
    finally:
        client.close()
