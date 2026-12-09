import json
import time
from pathlib import Path

import httpx
from google.genai.errors import APIError

from experiments.pilot_problems import is_correct, parse_answer
from src.gen_scheduling import generate
from src.llm import CACHE_DIR, DEFAULT_MODEL, _cache_path, generate_text

N = 40
SEED = 100
OUT = Path("data/pilot/gen_check_runs.json")
REPORT_OUT = Path("data/pilot/gen_check_report.txt")
RETRYABLE_STATUS_CODES = {503, 504}
N_PEOPLE_BUCKETS = ((2, 3), (4, 5), (6, 8))
N_EXTRA_BUCKETS = ((1, 3), (4, 6), (7, 10))


def _is_rate_limit_error(error):
    code = getattr(error, "code", None)
    message = str(error).upper()
    return code == 429 or str(code) == "429" or "RESOURCE_EXHAUSTED" in message


def _error_signature(error):
    if isinstance(error, APIError):
        return type(error).__name__, getattr(error, "code", None)
    return type(error).__name__, str(error)


def _stop(message):
    print(f"Stopping generated-problem check: {message}", flush=True)
    raise SystemExit(1)


def call(prompt):
    last_signature = None
    consecutive_errors = 0

    for attempt in range(4):
        try:
            return generate_text(prompt, max_retries=0)
        except (httpx.TransportError, APIError) as error:
            if isinstance(error, APIError) and _is_rate_limit_error(error):
                _stop("API returned 429/RESOURCE_EXHAUSTED; stopping without retry.")

            signature = _error_signature(error)
            if signature == last_signature:
                consecutive_errors += 1
            else:
                last_signature = signature
                consecutive_errors = 1

            status = getattr(error, "code", "n/a")
            error_label = f"{type(error).__name__}, status={status}"
            if consecutive_errors >= 3:
                _stop(f"the same error occurred 3 times in a row ({error_label}).")

            retryable = isinstance(error, httpx.TransportError) or (
                isinstance(error, APIError) and status in RETRYABLE_STATUS_CODES
            )
            if not retryable:
                _stop(f"non-retryable API/network error ({error_label}).")
            if attempt == 3:
                _stop(f"request failed after retries ({error_label}).")

            wait = 10 * (attempt + 1)
            print(
                f"   transient error ({error_label}); retrying in {wait}s",
                flush=True,
            )
            time.sleep(wait)

    _stop("request ended without a response.")


def _answer_line(output):
    lines = [line.strip() for line in output.splitlines() if "ANSWER:" in line.upper()]
    return lines[-1] if lines else "<no ANSWER: line>"


def _ground_truth_text(record):
    if not record["feasible"]:
        return "none (no feasible schedule)"
    hours = [solution["m"] for solution in record["solutions"]]
    return f"valid start hour(s): {hours}"


def _usage_totals(problems):
    cache_keys = {
        _cache_path(problem["text"], DEFAULT_MODEL, 0.0).stem
        for problem in problems
    }
    usage_path = CACHE_DIR / "usage.jsonl"
    if not usage_path.exists():
        return None

    matched_events = []
    with usage_path.open(encoding="utf-8") as file:
        for line in file:
            event = json.loads(line)
            if (
                event.get("model") == DEFAULT_MODEL
                and event.get("cache_key") in cache_keys
            ):
                matched_events.append(event)

    token_events = [
        event["total_tokens"]
        for event in matched_events
        if isinstance(event.get("total_tokens"), (int, float))
    ]
    cost_events = [
        event["estimated_cost_usd"]
        for event in matched_events
        if isinstance(event.get("estimated_cost_usd"), (int, float))
    ]
    return {
        "tokens": sum(token_events),
        "cost": sum(cost_events),
        "matched_events": len(matched_events),
        "token_events": len(token_events),
        "cost_events": len(cost_events),
        "expected_prompts": len(cache_keys),
    }


def _accuracy_line(label, records):
    if not records:
        return f"  {label}: N/A (0 problems)"
    accuracy = sum(record["correct"] for record in records) / len(records)
    return f"  {label}: {accuracy:.1%} ({len(records)} problems)"


def _bucket_records(records, field, low, high):
    return [
        record for record in records
        if low <= record[field] <= high
    ]


def build_report(problems, results):
    total = len(results)
    correct_count = sum(record["correct"] for record in results)
    accuracy = correct_count / total if total else 0.0
    unparseable = sum(record["unparseable"] for record in results)

    report_lines = [
        "Generated scheduling difficulty check",
        f"Model: {DEFAULT_MODEL}",
        f"Problems: {total}",
        f"Overall accuracy: {accuracy:.1%} ({correct_count}/{total})",
        f"UNPARSEABLE answers: {unparseable}/{total}",
        "",
        "Accuracy by n_people:",
    ]

    for low, high in N_PEOPLE_BUCKETS:
        label = f"{low}-{high}"
        report_lines.append(
            _accuracy_line(label, _bucket_records(results, "n_people", low, high))
        )

    report_lines.append("")
    report_lines.append("Accuracy by n_extra:")
    for low, high in N_EXTRA_BUCKETS:
        label = f"{low}-{high}"
        report_lines.append(
            _accuracy_line(label, _bucket_records(results, "n_extra", low, high))
        )

    report_lines.extend(["", "Accuracy by time_zones:"])
    for value in (False, True):
        subset = [record for record in results if record["time_zones"] is value]
        report_lines.append(_accuracy_line(str(value), subset))

    report_lines.extend(["", "Accuracy by negation:"])
    for value in (False, True):
        subset = [record for record in results if record["negation"] is value]
        report_lines.append(_accuracy_line(str(value), subset))

    report_lines.extend(["", "Accuracy by ground truth:"])
    for feasible, label in ((True, "feasible"), (False, "no solution")):
        subset = [record for record in results if record["feasible"] is feasible]
        report_lines.append(_accuracy_line(label, subset))

    wrong = [record for record in results if not record["correct"]]
    report_lines.extend(
        [
            "",
            f"Wrong problems: {len(wrong)}",
        ]
    )
    if wrong:
        for record in wrong:
            report_lines.append(
                f"  {record['id']}: {_answer_line(record['output'])} | "
                f"ground truth: {_ground_truth_text(record)}"
            )
    else:
        report_lines.append("  none")

    usage = _usage_totals(problems)
    if usage is None:
        report_lines.extend(["", "Usage totals: unavailable (usage log not found)."])
    else:
        report_lines.extend(
            [
                "",
                "Usage totals from the llm.py cost log:",
                f"  Tokens: {usage['tokens']}",
                f"  Estimated cost: ${usage['cost']:.8f} USD",
                (
                    f"  Matching usage events: {usage['matched_events']} "
                    f"(expected prompts: {usage['expected_prompts']}; "
                    f"token totals recorded: {usage['token_events']}; "
                    f"cost totals recorded: {usage['cost_events']})"
                ),
            ]
        )
    return "\n".join(report_lines) + "\n"


def _make_result(problem, output):
    settings = problem["gen_settings"]
    ground_truth = problem["ground_truth"]
    return {
        "id": problem["id"],
        "n_people": settings["n_people"],
        "n_extra": settings["n_extra"],
        "time_zones": settings["time_zones"],
        "negation": settings["negation"],
        "feasible": ground_truth["feasible"],
        "solutions": ground_truth["solutions"],
        "output": output,
        "correct": is_correct(problem, output),
        "unparseable": parse_answer(output, problem["names"]) == "UNPARSEABLE",
    }


def main():
    problems = generate(N, seed=SEED)
    expected_ids = {problem["id"] for problem in problems}
    results = []
    if OUT.exists():
        with OUT.open(encoding="utf-8") as file:
            results = json.load(file)

    saved_ids = [record["id"] for record in results]
    if len(saved_ids) != len(set(saved_ids)) or not set(saved_ids).issubset(expected_ids):
        raise ValueError(f"Unexpected or duplicate IDs in {OUT}.")
    done = set(saved_ids)
    print(
        f"Loaded {len(done)}/{len(problems)} saved problems; "
        f"checking seed {SEED}.",
        flush=True,
    )

    for index, problem in enumerate(problems, start=1):
        if problem["id"] in done:
            print(f'{problem["id"]} already saved; skipping.', flush=True)
            continue

        print(
            f"[{index}/{len(problems)}] {problem['id']} "
            f"(people={problem['gen_settings']['n_people']}, "
            f"extra={problem['gen_settings']['n_extra']})...",
            flush=True,
        )
        output = call(problem["text"])
        results.append(_make_result(problem, output))
        done.add(problem["id"])

        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)
        print(f"   {problem['id']} saved.", flush=True)

    results_by_id = {record["id"]: record for record in results}
    ordered_results = [results_by_id[problem["id"]] for problem in problems]
    report = build_report(problems, ordered_results)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
