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
from google.genai.types import GenerateContentConfig, HttpOptions


DEFAULT_MODEL = "gemini-3.5-flash-lite"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
REQUEST_TIMEOUT_MS = 60_000
# Standard-tier rates from https://ai.google.dev/gemini-api/docs/pricing.
INPUT_USD_PER_MILLION_TOKENS = 0.30
OUTPUT_USD_PER_MILLION_TOKENS = 2.50
CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache" / "llm"
RUNNING_TOTAL_TOKENS = 0
RUNNING_TOTAL_ESTIMATED_COST_USD = 0.0


def _cache_path(prompt: str, model: str, temperature: float) -> Path:
    key = json.dumps(
        {"model": model, "prompt": prompt, "temperature": temperature},
        ensure_ascii=False,
        sort_keys=True,
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.json"


def is_daily_quota_error(error: APIError) -> bool:
    if error.code != 429:
        return False
    message = str(error).lower()
    return any(
        marker in message
        for marker in ("per day", "perday", "daily quota", "requestsperday")
    )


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
    cache_key: str,
) -> None:
    global RUNNING_TOTAL_TOKENS, RUNNING_TOTAL_ESTIMATED_COST_USD

    prompt_tokens = getattr(usage, "prompt_token_count", None)
    candidate_tokens = getattr(usage, "candidates_token_count", None)
    thoughts_tokens = getattr(usage, "thoughts_token_count", 0) or 0
    output_tokens = (
        candidate_tokens + thoughts_tokens
        if candidate_tokens is not None
        else None
    )
    total_tokens = getattr(usage, "total_token_count", None)
    input_rate = (
        input_cost_per_million_tokens
        if input_cost_per_million_tokens is not None
        else INPUT_USD_PER_MILLION_TOKENS
    )
    output_rate = (
        output_cost_per_million_tokens
        if output_cost_per_million_tokens is not None
        else OUTPUT_USD_PER_MILLION_TOKENS
    )

    estimated_cost = None
    if prompt_tokens is not None and output_tokens is not None:
        estimated_cost = (
            prompt_tokens * input_rate + output_tokens * output_rate
        ) / 1_000_000
        total_tokens = prompt_tokens + output_tokens

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "cache_key": cache_key,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "thoughts_tokens": thoughts_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": estimated_cost,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with (CACHE_DIR / "usage.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(event, ensure_ascii=False) + "\n")

    if total_tokens is not None:
        RUNNING_TOTAL_TOKENS += total_tokens
    if estimated_cost is not None:
        RUNNING_TOTAL_ESTIMATED_COST_USD += estimated_cost

    cost_text = (
        f"${estimated_cost:.8f}" if estimated_cost is not None else "unavailable"
    )
    print(
        f"Usage: input={prompt_tokens} output={output_tokens} "
        f"(thinking={thoughts_tokens}) tokens; cost={cost_text}; "
        f"running total={RUNNING_TOTAL_TOKENS} tokens, "
        f"${RUNNING_TOTAL_ESTIMATED_COST_USD:.8f}"
    )


def generate_text(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    max_retries: int = 3,
    input_cost_per_million_tokens: float | None = None,
    output_cost_per_million_tokens: float | None = None,
) -> str:
    """Generate text with Gemini, caching responses and recording token usage."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not model:
        raise ValueError("model must be a non-empty string")
    if not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be a finite number between 0 and 2")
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

    cache_path = _cache_path(prompt, model, temperature)
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as file:
            cached = json.load(file)
        if not isinstance(cached, dict) or not isinstance(cached.get("text"), str):
            raise ValueError(f"Invalid cached response in {cache_path}")
        return cached["text"]

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY before calling Gemini.")
    client = genai.Client(
        api_key=api_key,
        http_options=HttpOptions(timeout=REQUEST_TIMEOUT_MS),
    )

    try:
        last_error_signature = None
        consecutive_error_count = 0
        for attempt in range(max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=GenerateContentConfig(temperature=temperature),
                )
                break
            except APIError as error:
                if is_daily_quota_error(error):
                    raise
                signature = (type(error).__name__, error.code)
                if signature == last_error_signature:
                    consecutive_error_count += 1
                else:
                    last_error_signature = signature
                    consecutive_error_count = 1
                if (
                    error.code not in RETRYABLE_STATUS_CODES
                    or consecutive_error_count >= 3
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
            cache_path.stem,
        )
        _write_json_atomically(cache_path, {"text": text})
        return text
    finally:
        client.close()
