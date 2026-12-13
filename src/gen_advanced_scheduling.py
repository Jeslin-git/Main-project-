import random
import re

from z3 import And, Implies, Int, Or, Solver, sat

from src.gen_scheduling import (
    CITIES,
    NAMES,
    is_correct_gen,
    make_problem,
)

SLOTS_PER_HOUR = 2
DAY_END = 24 * SLOTS_PER_HOUR
def _multi_answer_format(meeting_names):
    example = ", ".join(f"{meeting}=09:00" for meeting in meeting_names)
    return (
        "Return ONE valid complete schedule including every meeting exactly once. "
        "End with a final line exactly in the form "
        f"`ANSWER: {example}`, or `ANSWER: none` if no schedule exists."
    )


def _format_time(slot):
    hour, half_hour = divmod(slot, SLOTS_PER_HOUR)
    return f"{hour:02d}:{half_hour * 30:02d}"


def _within(start, duration, begin, end):
    return And(start >= begin, start + duration <= end)


def _build_multi_solver(problem):
    settings = problem["gen_settings"]
    meeting_names = settings["meetings"]
    durations = settings["durations"]
    participants = settings["participants"]
    offsets = settings["offsets"]
    windows = settings["windows"]
    variables = {name: Int(name) for name in meeting_names}
    solver = Solver()

    for meeting in meeting_names:
        start = variables[meeting]
        duration = durations[meeting]
        solver.add(start >= 0, start < DAY_END)
        for person in participants[meeting]:
            offset = offsets[person]
            window = windows[person]
            local_start = start + offset
            solver.add(
                local_start >= window["a"],
                local_start + duration <= window["b"],
            )

    for previous, following in zip(meeting_names, meeting_names[1:]):
        solver.add(
            variables[previous] + durations[previous] + settings["gap_slots"]
            <= variables[following]
        )

    for constraint in settings["constraints"]:
        meeting = constraint["meeting"]
        start = variables[meeting]
        duration = durations[meeting]
        person = constraint.get("person")
        offset = offsets[person] if person is not None else 0
        local_start = start + offset
        kind = constraint["kind"]

        if kind == "blocked":
            solver.add(
                Or(
                    local_start + duration <= constraint["a"],
                    local_start >= constraint["b"],
                )
            )
        elif kind == "start_after":
            solver.add(local_start >= constraint["h"])
        elif kind == "end_by":
            solver.add(local_start + duration <= constraint["h"])
        elif kind == "room":
            solver.add(
                Or(
                    _within(start, duration, constraint["a"], constraint["b"]),
                    _within(start, duration, constraint["c"], constraint["e"]),
                )
            )
        elif kind == "rule_unless":
            solver.add(
                Implies(
                    start + duration > constraint["end"],
                    start >= constraint["start"],
                )
            )
        else:
            raise ValueError(f"Unknown multi-meeting constraint: {kind}")

    return solver, variables


def _enumerate_multi_solutions(problem):
    solver, variables = _build_multi_solver(problem)
    meeting_names = problem["gen_settings"]["meetings"]
    solutions = []
    while solver.check() == sat:
        model = solver.model()
        solution = {
            meeting: model[variables[meeting]].as_long()
            for meeting in meeting_names
        }
        solutions.append(solution)
        solver.add(
            Or(
                [
                    variables[meeting] != solution[meeting]
                    for meeting in meeting_names
                ]
            )
        )
    return sorted(
        solutions,
        key=lambda solution: tuple(solution[meeting] for meeting in meeting_names),
    )


def parse_multi_schedule(text, meeting_names):
    answer_lines = [
        line for line in text.splitlines() if "ANSWER:" in line.upper()
    ]
    if not answer_lines:
        return None

    answer = answer_lines[-1].split(":", 1)[1].strip()
    if answer.lower() == "none":
        return {}

    schedule = {}
    for item in answer.split(","):
        match = re.fullmatch(r"\s*(M\d+)\s*=\s*(\d{1,2}):(\d{2})\s*", item)
        if match is None:
            return None
        meeting, hour_text, minute_text = match.groups()
        hour, minute = int(hour_text), int(minute_text)
        if hour > 23 or minute not in (0, 30) or meeting in schedule:
            return None
        schedule[meeting] = hour * SLOTS_PER_HOUR + minute // 30

    if list(schedule) != meeting_names:
        return None
    return schedule


def is_correct_multi(problem, text):
    schedule = parse_multi_schedule(text, problem["gen_settings"]["meetings"])
    if schedule is None:
        return False
    if not problem["ground_truth"]["feasible"]:
        return not schedule
    if not schedule:
        return False

    solver, variables = _build_multi_solver(problem)
    solver.add(
        [
            variables[meeting] == start
            for meeting, start in schedule.items()
        ]
    )
    return solver.check() == sat


def _multi_meeting_problem(
    rng,
    problem_id,
    n_people,
    n_meetings,
    n_extra,
    negation,
    time_zones,
    time_zone_probability=0.1,
):
    people = rng.sample(NAMES, n_people)
    cities = {
        person: rng.choice(CITIES) if time_zones else ("", 0)
        for person in people
    }
    offsets = {person: cities[person][1] * SLOTS_PER_HOUR for person in people}
    meeting_names = [f"M{index + 1}" for index in range(n_meetings)]
    durations = {
        meeting: rng.choice((2, 3, 4))
        for meeting in meeting_names
    }

    shared_people = rng.sample(people, 2)
    remaining = [person for person in people if person not in shared_people]
    participants = {}
    for meeting in meeting_names:
        extra_count = rng.randint(1, min(4, len(remaining)))
        participants[meeting] = shared_people + rng.sample(remaining, extra_count)
    assigned = {person for group in participants.values() for person in group}
    for person in people:
        if person not in assigned:
            participants[rng.choice(meeting_names)].append(person)

    target_schedule = {}
    cursor = rng.choice((16, 18))
    for meeting in meeting_names:
        target_schedule[meeting] = cursor
        cursor += durations[meeting] + rng.randint(1, 2)

    windows = {}
    for person in people:
        attended = [
            meeting for meeting in meeting_names if person in participants[meeting]
        ]
        starts = [
            target_schedule[meeting] + offsets[person]
            for meeting in attended
        ]
        ends = [
            target_schedule[meeting] + durations[meeting] + offsets[person]
            for meeting in attended
        ]
        windows[person] = {
            "a": max(0, min(starts) - rng.randint(2, 8)),
            "b": min(DAY_END, max(ends) + rng.randint(2, 8)),
        }

    constraints = []
    for _ in range(n_extra):
        meeting = rng.choice(meeting_names)
        meeting_people = participants[meeting]
        person = rng.choice(meeting_people)
        target = target_schedule[meeting]
        duration = durations[meeting]
        local_target = target + offsets[person]
        kind_options = ["blocked", "start_after", "end_by", "room"]
        if negation:
            kind_options.append("rule_unless")
        kind = rng.choice(kind_options)
        impossible_sample = rng.random() < time_zone_probability

        if kind == "blocked":
            width = rng.choice((1, 2, 3))
            if impossible_sample:
                start = local_target
            else:
                candidates = [
                    slot
                    for slot in range(DAY_END - width + 1)
                    if slot + width <= local_target
                    or slot >= local_target + duration
                ]
                start = rng.choice(candidates)
            constraint = {
                "kind": kind,
                "meeting": meeting,
                "person": person,
                "a": start,
                "b": start + width,
            }
        elif kind == "start_after":
            threshold = (
                local_target + 1
                if impossible_sample
                else max(0, local_target - rng.randint(0, 8))
            )
            constraint = {
                "kind": kind,
                "meeting": meeting,
                "person": person,
                "h": threshold,
            }
        elif kind == "end_by":
            target_end = local_target + duration
            threshold = (
                target_end - 1
                if impossible_sample
                else min(DAY_END, target_end + rng.randint(0, 8))
            )
            constraint = {
                "kind": kind,
                "meeting": meeting,
                "person": person,
                "h": threshold,
            }
        elif kind == "room":
            if impossible_sample:
                start = min(target + duration + 1, DAY_END - duration)
                a, b = start, start + duration
            else:
                a = max(0, target - rng.randint(0, 8))
                b = min(DAY_END, target + duration + rng.randint(0, 8))
            if a > 0:
                c, e = max(0, a - rng.randint(2, 8)), a
            else:
                c = min(DAY_END - duration, b + 1)
                e = min(DAY_END, c + duration + 2)
            constraint = {
                "kind": kind,
                "meeting": meeting,
                "a": a,
                "b": b,
                "c": c,
                "e": e,
            }
        else:
            end = min(DAY_END, target + duration + rng.randint(0, 4))
            start = (
                target + 1
                if impossible_sample
                else max(0, target - rng.randint(0, 4))
            )
            constraint = {
                "kind": kind,
                "meeting": meeting,
                "end": end,
                "start": start,
            }
        constraints.append(constraint)

    settings = {
        "n_people": n_people,
        "n_extra": n_extra,
        "negation": negation,
        "time_zones": time_zones,
        "slot_minutes": 30,
        "meetings": meeting_names,
        "durations": durations,
        "participants": participants,
        "offsets": offsets,
        "windows": windows,
        "constraints": constraints,
        "gap_slots": 1,
    }

    intro = ["Schedule these meetings in one room on the same day:"]
    for meeting in meeting_names:
        duration_hours = durations[meeting] / SLOTS_PER_HOUR
        attendees = ", ".join(participants[meeting])
        intro.append(
            f"{meeting} is a {duration_hours:g}-hour meeting for {attendees}."
        )

    sentences = []
    for person in people:
        city, utc_offset = cities[person]
        local_time_note = (
            f" ({city}, UTC{utc_offset:+d})" if time_zones else ""
        )
        window = windows[person]
        sentences.append(
            f"{person}{local_time_note} is available "
            f"{_format_time(window['a'])}-{_format_time(window['b'])} local time "
            "for every meeting they attend."
        )

    for constraint in constraints:
        meeting = constraint["meeting"]
        person = constraint.get("person")
        if constraint["kind"] == "blocked":
            if negation:
                sentences.append(
                    f"For {meeting}, {person} cannot attend between "
                    f"{_format_time(constraint['a'])} and "
                    f"{_format_time(constraint['b'])} local time."
                )
            else:
                sentences.append(
                    f"For {meeting}, {person} has a commitment from "
                    f"{_format_time(constraint['a'])} to "
                    f"{_format_time(constraint['b'])} local time."
                )
        elif constraint["kind"] == "start_after":
            sentences.append(
                f"For {meeting}, {person} can only start from "
                f"{_format_time(constraint['h'])} local time onward."
            )
        elif constraint["kind"] == "end_by":
            sentences.append(
                f"For {meeting}, {person} must leave by "
                f"{_format_time(constraint['h'])} local time."
            )
        elif constraint["kind"] == "room":
            sentences.append(
                f"{meeting} can use the room from "
                f"{_format_time(constraint['a'])} to {_format_time(constraint['b'])} "
                f"or from {_format_time(constraint['c'])} to "
                f"{_format_time(constraint['e'])} London time."
            )
        else:
            sentences.append(
                f"{meeting} may not end after {_format_time(constraint['end'])} "
                f"unless it starts at or after {_format_time(constraint['start'])} "
                "London time."
            )

    order_rules = [
        f"{previous} must finish at least 30 minutes before {following} starts"
        for previous, following in zip(meeting_names, meeting_names[1:])
    ]
    sentences.append(
        "The meetings must not overlap, and " + ", and ".join(order_rules) + "."
    )
    if time_zones:
        sentences.append("Use London time (UTC+0) for the schedule.")
    sentences.append(_multi_answer_format(meeting_names))

    problem = {
        "id": problem_id,
        "domain": "scheduling",
        "variant": f"{n_meetings}_meetings",
        "text": " ".join(intro + sentences),
        "names": meeting_names,
        "answer_mode": "schedule",
        "slot_minutes": 30,
        "features": {},
        "llm_correct": None,
        "solver_correct": None,
        "label": None,
        "gen_settings": settings,
    }
    solutions = _enumerate_multi_solutions(problem)
    problem["ground_truth"] = {
        "feasible": bool(solutions),
        "n_solutions": len(solutions),
        "solutions": solutions,
    }
    return problem


def generate_advanced(n=40, seed=100, mix="balanced"):
    rng = random.Random(seed)
    if mix == "balanced":
        single_count = n // 2
        two_meeting_count = (n - single_count) // 2
    elif mix == "targeted":
        if n < 3:
            raise ValueError("The targeted mix needs at least 3 problems.")
        single_count = max(1, n // 10)
        two_meeting_count = max(1, n // 5)
    elif mix == "intensive":
        if n < 2:
            raise ValueError("The intensive mix needs at least 2 problems.")
        single_count = 0
        two_meeting_count = max(1, n // 10)
    else:
        raise ValueError("mix must be 'balanced', 'targeted', or 'intensive'")
    three_meeting_count = n - single_count - two_meeting_count
    variants = (
        ["half_hour_all"] * single_count
        + ["two_meetings"] * two_meeting_count
        + ["three_meetings"] * three_meeting_count
    )
    rng.shuffle(variants)

    problems = []
    for index, variant in enumerate(variants):
        problem_id = f"AX_{seed}_{index:04d}"
        n_people = rng.randint(8, 12)
        n_extra = rng.randint(12, 20)
        negation = rng.random() < 0.5
        time_zones = rng.random() < 0.5

        if variant == "half_hour_all":
            problem = make_problem(
                rng,
                problem_id,
                n_people=n_people,
                n_extra=n_extra,
                negation=negation,
                tzmode=time_zones,
                p_break=0.08,
                p_bad=0.03,
                answer_mode="all",
                base_pad=rng.randint(3, 5),
                slot_minutes=30,
            )
            problem["variant"] = variant
        else:
            n_meetings = 2 if variant == "two_meetings" else 3
            problem = _multi_meeting_problem(
                rng,
                problem_id,
                n_people,
                n_meetings,
                n_extra,
                negation,
                time_zones,
            )
            problem["variant"] = variant
        problem["evaluation_mix"] = mix
        problems.append(problem)
    return problems


def is_correct_advanced(problem, text):
    if problem["answer_mode"] == "schedule":
        return is_correct_multi(problem, text)
    return is_correct_gen(problem, text)
