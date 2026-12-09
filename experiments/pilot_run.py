import json
import time
from collections import defaultdict
from pathlib import Path

import httpx
from google.genai.errors import APIError

from experiments.pilot_problems import is_correct, parse_answer
from src.llm import (
    CACHE_DIR,
    DEFAULT_MODEL,
    RETRYABLE_STATUS_CODES,
    _cache_path,
    generate_text,
)

N = 3
OUT = Path("data/pilot/pilot_runs.json")
REPORT_OUT = Path("data/pilot/pilot_report.txt")
TIERS = ("easy", "medium", "hard", "very_hard")
FINAL_ANSWER_PROBLEM_IDS = ("sched_p12", "sched_p17", "sched_p19")


def _is_rate_limit_error(error):
    message = str(error).upper()
    return getattr(error, "code", None) == 429 or "RESOURCE_EXHAUSTED" in message


def _error_signature(error):
    if isinstance(error, APIError):
        return type(error).__name__, getattr(error, "code", None)
    return type(error).__name__, str(error)


def _stop(message):
    print(f"Stopping pilot: {message}", flush=True)
    raise SystemExit(1)


def call(prompt):
    last_signature = None
    consecutive_errors = 0

    for attempt in range(4):
        try:
            return generate_text(prompt, max_retries=0)
        except (httpx.TransportError, APIError) as error:
            if isinstance(error, APIError) and _is_rate_limit_error(error):
                _stop(
                    "API returned 429/RESOURCE_EXHAUSTED; stopping without retry."
                )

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
                isinstance(error, APIError)
                and status in RETRYABLE_STATUS_CODES
                and status != 429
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


def _has_answer_line(output):
    return any("ANSWER:" in line.upper() for line in output.splitlines())


def _final_answer_line(output):
    lines = [line.strip() for line in output.splitlines() if "ANSWER:" in line.upper()]
    return lines[-1] if lines else "<no ANSWER: line>"


def _ground_truth_text(problem):
    ground_truth = problem["ground_truth"]
    if not ground_truth["feasible"]:
        return "none (no feasible schedule)"
    solutions = ground_truth["solutions"]
    return "; ".join(
        ", ".join(f"{name}={hour}" for name, hour in solution.items())
        for solution in solutions
    )


def _pilot_usage_totals(problems):
    cache_keys = {
        _cache_path(
            problem["text"] + f"\n\n(sample {sample + 1})",
            DEFAULT_MODEL,
            0.0,
        ).stem
        for problem in problems
        for sample in range(N)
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

    tokens = sum(
        event["total_tokens"]
        for event in matched_events
        if isinstance(event.get("total_tokens"), (int, float))
    )
    cost = sum(
        event["estimated_cost_usd"]
        for event in matched_events
        if isinstance(event.get("estimated_cost_usd"), (int, float))
    )
    complete_token_events = sum(
        isinstance(event.get("total_tokens"), (int, float))
        for event in matched_events
    )
    complete_cost_events = sum(
        isinstance(event.get("estimated_cost_usd"), (int, float))
        for event in matched_events
    )
    return {
        "tokens": tokens,
        "cost": cost,
        "matched_events": len(matched_events),
        "complete_token_events": complete_token_events,
        "complete_cost_events": complete_cost_events,
        "expected_prompts": len(cache_keys),
    }


def build_report(problems, raw):
    problem_by_id = {problem["id"]: problem for problem in problems}
    tier_correct = defaultdict(int)
    tier_problem_count = defaultdict(int)
    wrong_ids = []
    total_correct = 0
    unparseable = 0
    missing_answer_line = 0
    malformed_answer_line = 0
    total_answers = 0

    for record in raw:
        problem = problem_by_id[record["id"]]
        correct = record["correct_of_3"]
        tier_correct[record["tier"]] += correct
        tier_problem_count[record["tier"]] += 1
        total_correct += correct
        if correct < 2:
            wrong_ids.append(record["id"])

        for output in record["outputs"]:
            total_answers += 1
            if parse_answer(output, problem["names"]) == "UNPARSEABLE":
                unparseable += 1
                if _has_answer_line(output):
                    malformed_answer_line += 1
                else:
                    missing_answer_line += 1

    report_lines = ["Week 2 pilot report", f"Model: {DEFAULT_MODEL}", ""]
    report_lines.append("Accuracy by tier (majority vote per problem):")
    for tier in TIERS:
        count = tier_problem_count[tier]
        if count:
            accuracy = tier_correct[tier] / (N * count)
            report_lines.append(f"  {tier:9} {accuracy:.1%} ({count} problems)")
        else:
            report_lines.append(f"  {tier:9} N/A (0 problems)")

    overall_accuracy = total_correct / (N * len(raw)) if raw else 0.0
    report_lines.extend(
        [
            f"  {'overall':9} {overall_accuracy:.1%} ({len(raw)} problems)",
            "",
            f"UNPARSEABLE answers: {unparseable}/{total_answers}",
            f"  Missing ANSWER: line: {missing_answer_line}",
            f"  Malformed ANSWER: line: {malformed_answer_line}",
            "Problems the model got wrong (fewer than 2/3 correct):",
            f"  {', '.join(wrong_ids) if wrong_ids else 'none'}",
            "",
            "Final ANSWER lines vs. ground truth:",
        ]
    )

    for problem_id in FINAL_ANSWER_PROBLEM_IDS:
        problem = problem_by_id.get(problem_id)
        record = next((item for item in raw if item["id"] == problem_id), None)
        if problem is None or record is None:
            report_lines.append(f"  {problem_id}: not present in completed results")
            continue
        report_lines.append(
            f"  {problem_id} ground truth: {_ground_truth_text(problem)}"
        )
        for index, output in enumerate(record["outputs"], start=1):
            report_lines.append(
                f"    sample {index}: {_final_answer_line(output)}"
            )

    usage = _pilot_usage_totals(problems)
    if usage is None:
        report_lines.extend(
            ["", "Usage totals: unavailable (llm.py usage log not found)."]
        )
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
                    f"token totals recorded: {usage['complete_token_events']}; "
                    f"cost totals recorded: {usage['complete_cost_events']})"
                ),
            ]
        )
    return "\n".join(report_lines) + "\n"


def main():
    with open("data/pilot/pilot_problems.json", encoding="utf-8") as file:
        problems = json.load(file)
    raw = []
    if OUT.exists():
        with OUT.open(encoding="utf-8") as file:
            raw = json.load(file)
    done = {record["id"] for record in raw}
    print(
        f"Loaded {len(done)}/{len(problems)} saved problems; "
        f"sampling each unfinished problem {N} times.",
        flush=True,
    )

    for problem in problems:
        if problem["id"] in done:
            print(f'{problem["id"]} already saved; skipping.', flush=True)
            continue
        outputs = []
        for sample in range(N):
            print(
                f'{problem["id"]} sample {sample + 1}/{N}...',
                flush=True,
            )
            output = call(problem["text"] + f"\n\n(sample {sample + 1})")
            outputs.append(output)
            if sample < N - 1:
                time.sleep(3)

        correct = sum(is_correct(problem, output) for output in outputs)
        raw.append(
            {
                "id": problem["id"],
                "tier": problem["tier"],
                "correct_of_3": correct,
                "outputs": outputs,
            }
        )
        done.add(problem["id"])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("w", encoding="utf-8") as file:
            json.dump(raw, file, indent=2)
        print(
            f'{problem["id"]} [{problem["tier"]:9}] {correct}/{N} saved.',
            flush=True,
        )

    if len(done) != len(problems):
        print(
            f"\n{len(done)}/{len(problems)} done. Rerun to finish the rest.",
            flush=True,
        )
        return 1

    report = build_report(problems, raw)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
