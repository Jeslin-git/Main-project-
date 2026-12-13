import argparse
import json
import time
from pathlib import Path

import httpx
from google.genai.errors import APIError

from experiments.pilot_problems import is_correct, parse_answer
from src.gen_advanced_scheduling import (
    generate_advanced,
    is_correct_advanced,
    parse_multi_schedule,
)
from src.gen_scheduling import generate, is_correct_gen, parse_hours
from src.llm import CACHE_DIR, DEFAULT_MODEL, _cache_path, generate_text

N = 40
SEED = 100
NORMAL_OUT = Path("data/pilot/gen_check_runs.json")
NORMAL_REPORT_OUT = Path("data/pilot/gen_check_report.txt")
HARD_OUT = Path("data/pilot/gen_check_hard_runs.json")
HARD_REPORT_OUT = Path("data/pilot/gen_check_hard_report.txt")
ADVANCED_OUT = Path("data/pilot/gen_check_advanced_runs.json")
ADVANCED_REPORT_OUT = Path("data/pilot/gen_check_advanced_report.txt")
TARGETED_SEED = 101
TARGETED_OUT = Path("data/pilot/gen_check_advanced_targeted_runs.json")
TARGETED_REPORT_OUT = Path("data/pilot/gen_check_advanced_targeted_report.txt")
INTENSIVE_SEED = 102
INTENSIVE_OUT = Path("data/pilot/gen_check_advanced_intensive_runs.json")
INTENSIVE_REPORT_OUT = Path("data/pilot/gen_check_advanced_intensive_report.txt")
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
    if record.get("answer_mode") == "schedule":
        if not record["feasible"]:
            return "none (no feasible schedule)"
        return "one valid schedule: " + ", ".join(
            f"{meeting}={_format_slot(start)}"
            for meeting, start in record["solutions"][0].items()
        )
    if not record["feasible"]:
        return "none (no feasible schedule)"
    hours = [solution["m"] for solution in record["solutions"]]
    unit = "start time(s)" if record.get("slot_minutes") == 30 else "start hour(s)"
    return f"valid {unit}: {hours}"


def _format_slot(slot):
    return f"{slot // 2:02d}:{(slot % 2) * 30:02d}"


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
    advanced_mode = bool(problems and problems[0].get("variant") in {
        "half_hour_all", "two_meetings", "three_meetings"
    })
    evaluation_mix = problems[0].get("evaluation_mix") if problems else None
    hard_mode = bool(problems and problems[0].get("answer_mode") == "all")
    mode = (
        "advanced intensive"
        if advanced_mode and evaluation_mix == "intensive"
        else "advanced targeted"
        if advanced_mode and evaluation_mix == "targeted"
        else "advanced mixed"
        if advanced_mode
        else "hard (exact solution set)"
        if hard_mode
        else "normal"
    )
    n_people_buckets = (
        ((8, 9), (10, 11), (12, 12))
        if advanced_mode
        else
        ((6, 8), (9, 10), (11, 12))
        if hard_mode
        else N_PEOPLE_BUCKETS
    )
    n_extra_buckets = (
        ((12, 14), (15, 17), (18, 20))
        if advanced_mode
        else
        ((8, 12), (13, 16), (17, 20))
        if hard_mode
        else N_EXTRA_BUCKETS
    )

    report_lines = [
        f"Generated scheduling difficulty check ({mode} mode)",
        f"Model: {DEFAULT_MODEL}",
        f"Problems: {total}",
        f"Overall accuracy: {accuracy:.1%} ({correct_count}/{total})",
        f"UNPARSEABLE answers: {unparseable}/{total}",
    ]

    if advanced_mode:
        report_lines.extend(["", "Accuracy by variant:"])
        for variant in ("half_hour_all", "two_meetings", "three_meetings"):
            subset = [record for record in results if record["variant"] == variant]
            report_lines.append(_accuracy_line(variant, subset))
    report_lines.extend(["", "Accuracy by n_people:"])

    for low, high in n_people_buckets:
        label = f"{low}-{high}"
        report_lines.append(
            _accuracy_line(label, _bucket_records(results, "n_people", low, high))
        )

    report_lines.append("")
    report_lines.append("Accuracy by n_extra:")
    for low, high in n_extra_buckets:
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
    if problem.get("variant") in {
        "half_hour_all", "two_meetings", "three_meetings"
    }:
        correct = is_correct_advanced(problem, output)
        if problem["answer_mode"] == "schedule":
            unparseable = parse_multi_schedule(
                output, problem["gen_settings"]["meetings"]
            ) is None
        else:
            unparseable = parse_hours(
                output, problem.get("slot_minutes", 60)
            ) is None
    elif problem.get("answer_mode") == "all":
        correct = is_correct_gen(problem, output)
        unparseable = parse_hours(output) is None
    else:
        correct = is_correct(problem, output)
        unparseable = parse_answer(output, problem["names"]) == "UNPARSEABLE"
    return {
        "id": problem["id"],
        "variant": problem.get("variant", "normal"),
        "evaluation_mix": problem.get("evaluation_mix", "balanced"),
        "answer_mode": problem.get("answer_mode", "one"),
        "slot_minutes": problem.get("slot_minutes", 60),
        "n_people": settings["n_people"],
        "n_extra": settings["n_extra"],
        "time_zones": settings["time_zones"],
        "negation": settings["negation"],
        "feasible": ground_truth["feasible"],
        "solutions": ground_truth["solutions"],
        "output": output,
        "correct": correct,
        "unparseable": unparseable,
    }


def main(hard=False, advanced=False, targeted=False, intensive=False):
    if sum((hard, advanced, targeted, intensive)) > 1:
        raise ValueError(
            "Choose only one of --hard, --advanced, --targeted, or --intensive."
        )
    if advanced:
        problems = generate_advanced(N, seed=SEED)
        seed = SEED
        output_path = ADVANCED_OUT
        report_path = ADVANCED_REPORT_OUT
        mode = "advanced"
    elif targeted:
        seed = TARGETED_SEED
        problems = generate_advanced(N, seed=seed, mix="targeted")
        output_path = TARGETED_OUT
        report_path = TARGETED_REPORT_OUT
        mode = "advanced targeted"
    elif intensive:
        seed = INTENSIVE_SEED
        problems = generate_advanced(N, seed=seed, mix="intensive")
        output_path = INTENSIVE_OUT
        report_path = INTENSIVE_REPORT_OUT
        mode = "advanced intensive"
    else:
        seed = SEED
        problems = generate(N, seed=seed, hard=hard)
        output_path = HARD_OUT if hard else NORMAL_OUT
        report_path = HARD_REPORT_OUT if hard else NORMAL_REPORT_OUT
        mode = "hard" if hard else "normal"
    expected_ids = {problem["id"] for problem in problems}
    results = []
    if output_path.exists():
        with output_path.open(encoding="utf-8") as file:
            results = json.load(file)

    saved_ids = [record["id"] for record in results]
    if len(saved_ids) != len(set(saved_ids)) or not set(saved_ids).issubset(expected_ids):
        raise ValueError(f"Unexpected or duplicate IDs in {output_path}.")
    done = set(saved_ids)
    print(
        f"Loaded {len(done)}/{len(problems)} saved problems; "
        f"checking seed {seed} ({mode} mode).",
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

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)
        print(f"   {problem['id']} saved.", flush=True)

    results_by_id = {record["id"]: record for record in results}
    ordered_results = [results_by_id[problem["id"]] for problem in problems]
    report = build_report(problems, ordered_results)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check generated scheduling difficulty.")
    parser.add_argument("--hard", action="store_true", help="evaluate hard mode")
    parser.add_argument(
        "--advanced",
        action="store_true",
        help="evaluate half-hour and multiple-meeting variants",
    )
    parser.add_argument(
        "--targeted",
        action="store_true",
        help="evaluate a separate mix weighted toward three-meeting problems",
    )
    parser.add_argument(
        "--intensive",
        action="store_true",
        help="evaluate mostly three-meeting problems, excluding easy half-hour cases",
    )
    args = parser.parse_args()
    raise SystemExit(
        main(
            hard=args.hard,
            advanced=args.advanced,
            targeted=args.targeted,
            intensive=args.intensive,
        )
    )
