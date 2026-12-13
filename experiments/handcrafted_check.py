import json
import re
from pathlib import Path

from experiments.gen_check import _usage_totals, call

RUNS_OUT = Path("data/pilot/gen_check_handcrafted_runs.json")
REPORT_OUT = Path("data/pilot/gen_check_handcrafted_report.txt")
INTENSIVE_REPORT_OUT = Path("data/pilot/gen_check_advanced_intensive_report.txt")
APPEND_MARKER = "Supplemental handcrafted stress checks"

_FORMAT_INSTRUCTION = (
    "\n\nTreat this as a fresh, standalone problem. End with one final line "
    "in the exact requested ANSWER format."
)

CHALLENGES = [
    {
        "id": "HAND_01_TIMEZONES",
        "kind": "time_window",
        "expected": "14:30-15:45 UTC",
        "text": (
            "Four executives need to hold a single uninterrupted 75-minute "
            "meeting on the same UTC date:\n"
            "* Alex (UTC-4): Available 8:30 AM – 3:00 PM local time, and "
            "requires a 15-minute prep block immediately before the meeting "
            "inside that same window.\n"
            "* Ben (UTC+1): Available 1:00 PM – 7:30 PM local time, except "
            "for a hard conflict from 2:45 PM – 3:30 PM local time.\n"
            "* Chitra (UTC+5:30): Available 6:00 PM – 11:15 PM local time, "
            "except for a hard conflict from 9:15 PM – 10:00 PM local time.\n"
            "* Devon (UTC+9:30): Available 9:30 PM – 3:00 AM (+1 day) local "
            "time, and requires a 30-minute debrief block immediately after "
            "the meeting inside that same window.\n"
            "What is the only valid start and end time for the 75-minute "
            "meeting in UTC? End with `ANSWER: HH:MM-HH:MM UTC`."
        ),
    },
    {
        "id": "HAND_02_SLOT_CSP",
        "kind": "slot_order",
        "expected": "M1, M5, M2, M4, M3, M6",
        "text": (
            "Assign six 1-hour meetings (M1, M2, M3, M4, M5, M6) to six time "
            "slots, one per slot:\n"
            "* Slot 1: 09:00–10:00\n* Slot 2: 10:00–11:00\n"
            "* Slot 3: 11:00–12:00\n* 12:00–13:00 is lunch; no meetings.\n"
            "* Slot 4: 13:00–14:00\n* Slot 5: 14:00–15:00\n"
            "* Slot 6: 15:00–16:00\n"
            "Rules:\n"
            "1. M1 must end at least 60 minutes of clock time before M4 starts.\n"
            "2. M2 and M5 must be back-to-back with no break in between, in "
            "either order.\n"
            "3. M3 cannot be in Slot 1, Slot 3, or Slot 6.\n"
            "4. M6 must take place in the afternoon (Slots 4–6) and start "
            "immediately when M3 ends.\n"
            "5. M2 cannot be in Slot 1 or Slot 2.\n"
            "6. M1 cannot be in Slot 2, and M4 cannot be in Slot 6.\n"
            "What is the only valid order from Slot 1 to Slot 6? End with "
            "`ANSWER: M1, M5, M2, M4, M3, M6` using your proposed order."
        ),
    },
    {
        "id": "HAND_03_ROOM_CAPACITY",
        "kind": "room_capacity",
        "expected": (
            "1 extra room with capacity 8; Large (12) if restricted to the "
            "listed room classes"
        ),
        "text": (
            "Your office currently has 4 rooms: 1 Large Room (capacity 12), "
            "2 Medium Rooms (capacity 6 each), and 1 Small Room (capacity 4). "
            "Every meeting requires a mandatory 15-minute sanitization buffer "
            "after it ends before the next meeting can start in that same room.\n"
            "Meetings:\n"
            "* A: 09:00–10:00 (10 attendees)\n"
            "* B: 09:30–10:30 (5 attendees)\n"
            "* C: 10:15–11:15 (8 attendees)\n"
            "* D: 10:30–11:30 (6 attendees)\n"
            "* E: 10:45–11:45 (4 attendees)\n"
            "* F: 11:15–12:15 (9 attendees)\n"
            "* G: 11:30–12:30 (3 attendees)\n"
            "Can all meetings fit into the 4 existing rooms? If not, what is "
            "the minimum number and smallest capacity of extra room(s) to "
            "rent? Assume a rented room may have any capacity; also name the "
            "smallest listed room class if restricted to the classes above. "
            "End with `ANSWER: extra_rooms=N, minimum_capacity=N, "
            "listed_class=NAME`."
        ),
    },
]


def _prompt(challenge):
    return challenge["text"] + _FORMAT_INSTRUCTION


def _answer_line(output):
    lines = [
        line.strip()
        for line in output.splitlines()
        if "ANSWER:" in line.upper()
    ]
    return lines[-1] if lines else None


def _score(challenge, output):
    answer = _answer_line(output)
    if answer is None:
        return False, True

    kind = challenge["kind"]
    if kind == "time_window":
        match = re.fullmatch(
            r"ANSWER:\s*(\d{1,2}:\d{2})\s*[-–]\s*"
            r"(\d{1,2}:\d{2})\s*UTC",
            answer,
            flags=re.IGNORECASE,
        )
        is_correct = bool(
            match
            and f"{match.group(1)}-{match.group(2)} UTC" == challenge["expected"]
        )
        return is_correct, False

    if kind == "slot_order":
        meetings = re.findall(r"\bM[1-6]\b", answer.upper())
        expected = challenge["expected"].split(", ")
        return meetings == expected, False

    if kind == "room_capacity":
        room_count = bool(
            re.search(
                r"\b(?:extra|additional)[\s_-]+rooms?\s*[:=]?\s*(?:1|one)\b"
                r"|\b(?:1|one)\s+(?:extra|additional)\s+rooms?\b",
                answer,
                flags=re.IGNORECASE,
            )
        )
        capacity_match = re.search(
            r"(?:minimum_capacity|capacity)\s*[:=]\s*(\d{1,2})\b",
            answer,
            flags=re.IGNORECASE,
        )
        capacity = int(capacity_match.group(1)) if capacity_match else None
        minimum_capacity = capacity == 8 or (
            capacity == 12
            and bool(
                re.search(
                    r"\b(?:large|listed_class\s*[:=]\s*large)\b",
                    answer,
                    flags=re.IGNORECASE,
                )
            )
        )
        return room_count and minimum_capacity, False

    raise ValueError(f"Unknown challenge kind: {kind}")


def _report(results):
    lines = [
        "Handcrafted scheduling stress checks",
        "Each prompt was sent as an independent, stateless request.",
        f"Problems: {len(results)}",
        f"Correct: {sum(item['correct'] for item in results)}/{len(results)}",
        f"UNPARSEABLE (no ANSWER line): {sum(item['unparseable'] for item in results)}",
        (
            "Answer-key note: Prompt 3's supplied >=9 minimum is too high; "
            "one added room of capacity 8 suffices: put C there and F in the "
            "existing Large room. If rentals must use only the listed room "
            "classes, the smallest adequate class is Large (capacity 12)."
        ),
        "",
    ]
    for result in results:
        status = "CORRECT" if result["correct"] else "WRONG"
        lines.extend(
            [
                f"{result['id']}: {status}",
                f"  Model: {result['answer_line'] or '<no ANSWER: line>'}",
                f"  Expected: {result['expected']}",
            ]
        )
    usage = _usage_totals([{"text": _prompt(challenge)} for challenge in CHALLENGES])
    if usage is None:
        lines.extend(["", "Usage totals: unavailable (usage log not found)."])
    else:
        lines.extend(
            [
                "",
                "Usage totals from the llm.py cost log:",
                f"  Tokens: {usage['tokens']}",
                f"  Estimated cost: ${usage['cost']:.8f} USD",
            ]
        )
    return "\n".join(lines) + "\n"


def main():
    results = []
    if RUNS_OUT.exists():
        results = json.loads(RUNS_OUT.read_text(encoding="utf-8"))
    expected_ids = {challenge["id"] for challenge in CHALLENGES}
    saved_ids = [result["id"] for result in results]
    if len(saved_ids) != len(set(saved_ids)) or not set(saved_ids).issubset(expected_ids):
        raise ValueError(f"Unexpected or duplicate IDs in {RUNS_OUT}.")
    done = set(saved_ids)

    for index, challenge in enumerate(CHALLENGES, start=1):
        if challenge["id"] in done:
            print(f"{challenge['id']} already saved; skipping.", flush=True)
            continue
        print(
            f"[{index}/{len(CHALLENGES)}] {challenge['id']}...",
            flush=True,
        )
        output = call(_prompt(challenge))
        correct, unparseable = _score(challenge, output)
        result = {
            "id": challenge["id"],
            "expected": challenge["expected"],
            "output": output,
            "answer_line": _answer_line(output),
            "correct": correct,
            "unparseable": unparseable,
        }
        results.append(result)
        done.add(challenge["id"])
        RUNS_OUT.parent.mkdir(parents=True, exist_ok=True)
        RUNS_OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            f"   {challenge['id']} saved ({'correct' if correct else 'wrong'}).",
            flush=True,
        )

    ordered = {result["id"]: result for result in results}
    report = _report([ordered[challenge["id"]] for challenge in CHALLENGES])
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(report, encoding="utf-8")
    if INTENSIVE_REPORT_OUT.exists():
        base = INTENSIVE_REPORT_OUT.read_text(encoding="utf-8")
        if APPEND_MARKER in base:
            base = base.split(APPEND_MARKER, 1)[0].rstrip()
        INTENSIVE_REPORT_OUT.write_text(
            base + "\n\n" + report,
            encoding="utf-8",
        )
    print("\n" + report, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
