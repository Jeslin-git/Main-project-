"""
Week 5: scheduling problem generator (Domain A).

Run from repo root:
    python -m src.gen_scheduling --n 20 --seed 0 --show
    python -m src.gen_scheduling --n 20 --seed 0 --hard --show
    python -m src.gen_scheduling --n 300 --seed 1 --out data/domainA/raw.json

Knobs (sampled per problem, or fixed with make_problem):
    n_people   2-8        n_extra  1-10 (constraints beyond each person's window)
    negation   on/off     time_zones on/off
    hard mode  6-12       n_extra  8-20; list every valid start hour

Each constraint is stored as data, then BOTH the sentence and the Z3 clause
are built from it, so the text and the ground truth cannot disagree.
Hours are whole numbers, 24h clock. Answers are start hours (London time
when time zones are on).
"""
import argparse
import json
import os
import random
import re

from z3 import And, Implies, Int, Or, Solver, sat

NAMES = ["Ana", "Ben", "Cara", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivy", "Jo", "Kai", "Lena"]
CITIES = [("London", 0), ("Lisbon", 0), ("Berlin", 1), ("Cairo", 2),
          ("Moscow", 3), ("Dubai", 4), ("Sao Paulo", -3), ("New York", -5)]

ANSWER_FMT = ("End with a final line exactly in the form `ANSWER: <start hour>` "
              "(e.g. `ANSWER: 14`), or `ANSWER: none` if no valid slot exists.")
ALL_FMT = ("List EVERY valid start hour in increasing order. End with a final line exactly in the form "
           "`ANSWER: 9, 10, 14`, or `ANSWER: none` if no valid slot exists.")
ALL_HALF_FMT = ("List EVERY valid start time in increasing order. End with a final line exactly in the form "
                "`ANSWER: 09:00, 09:30, 14:00`, or `ANSWER: none` if no valid slot exists.")
TZ_NOTE = "Give the start hours in London time (UTC+0)."


# ---------- z3 helpers -------------------------------------------------------
def within(s, d, a, b):
    return And(s >= a, s + d <= b)

def avoid(s, d, a, b):
    return Or(s + d <= a, s >= b)

def solve_all(build, lo=0, hi=23):
    m = Int("m")
    s = Solver()
    s.add(m >= lo, m <= hi)
    s.add(*build(m))
    sols = []
    while s.check() == sat:
        v = s.model()[m].as_long()
        sols.append({"m": v})
        s.add(m != v)
    sols.sort(key=lambda solution: solution["m"])
    return sols


# ---------- constraint -> z3 clause -------------------------------------------
def to_z3(c, d, offs):
    k = c["kind"]
    off = offs[c["person"]] if "person" in c else 0
    if k == "window":
        return lambda m: within(m, d, c["a"] - off, c["b"] - off)
    if k == "blocked":
        return lambda m: avoid(m, d, c["a"] - off, c["b"] - off)
    if k == "start_after":
        return lambda m: m >= c["h"] - off
    if k == "end_by":
        return lambda m: m + d <= c["h"] - off
    if k == "room":
        return lambda m: Or(within(m, d, c["a"], c["b"]), within(m, d, c["c"], c["e"]))
    if k == "rule_unless":
        return lambda m: Implies(m + d > c["end"], m >= c["start"])
    raise ValueError(k)


# ---------- constraint -> sentence --------------------------------------------
def h(x, scale=1):
    hours, units = divmod(x, scale)
    if scale == 1:
        return f"{hours}:00"
    minutes = units * (60 // scale)
    return f"{hours:02d}:{minutes:02d}"

def render(c, people, cities, tzmode, negation, rng, scale=1):
    k = c["kind"]
    p = people[c["person"]] if "person" in c else None
    if k == "window":
        if tzmode:
            city, off = cities[c["person"]]
            return f"{p} ({city}, UTC{off:+d}) is available {h(c['a'], scale)}-{h(c['b'], scale)} local time."
        return f"{p} is available {h(c['a'], scale)}-{h(c['b'], scale)}."
    lt = " local time" if tzmode else ""
    if k == "blocked":
        if negation:
            return rng.choice([f"{p} is unavailable from {h(c['a'], scale)} to {h(c['b'], scale)}{lt}.",
                               f"{p} cannot attend between {h(c['a'], scale)} and {h(c['b'], scale)}{lt}."])
        return f"{p} has a call from {h(c['a'], scale)} to {h(c['b'], scale)}{lt}."
    if k == "start_after":
        if negation:
            return f"{p} cannot attend a meeting that starts before {h(c['h'], scale)}{lt}."
        return f"{p} can only start meetings from {h(c['h'], scale)}{lt} onward."
    if k == "end_by":
        if negation:
            return f"{p} cannot be in a meeting that ends after {h(c['h'], scale)}{lt}."
        return f"{p} must leave by {h(c['h'], scale)}{lt}."
    if k == "room":
        t = (f"The only meeting room is free from {h(c['a'], scale)} to {h(c['b'], scale)} "
             f"and from {h(c['c'], scale)} to {h(c['e'], scale)}")
        return t + (" London time." if tzmode else ".")
    if k == "rule_unless":
        t = (f"A meeting may not run past {h(c['end'], scale)} unless it starts at or after {h(c['start'], scale)}")
        return t + (" London time." if tzmode else ".")
    raise ValueError(k)


# ---------- problem builder ------------------------------------------------------
def make_problem(
    rng,
    pid,
    n_people,
    n_extra,
    negation,
    tzmode,
    p_break=0.15,
    p_bad=0.08,
    answer_mode="one",
    base_pad=0,
    slot_minutes=60,
):
    if slot_minutes not in (30, 60):
        raise ValueError("slot_minutes must be 30 or 60")
    scale = 60 // slot_minutes
    day_end = 24 * scale
    base_pad_slots = base_pad * scale
    d = rng.choice([1, 2]) * scale
    people = rng.sample(NAMES, n_people)

    for _ in range(500):  # pick cities so a sensible hidden slot t0 exists
        cities = [rng.choice(CITIES) for _ in people] if tzmode else [("", 0)] * n_people
        offs = [c[1] * scale for c in cities]
        lo, hi = 9 * scale - min(offs), 19 * scale - d - max(offs)
        if lo <= hi:
            break
    t0 = rng.randint(lo, hi)  # hidden "good" slot in UTC: most windows contain it

    cons = []
    for i, off in enumerate(offs):  # one availability window per person
        if base_pad:
            a = max(0, t0 + off - base_pad_slots - rng.randint(0, 2 * scale))
            b = min(day_end, t0 + d + off + base_pad_slots + rng.randint(0, 2 * scale))
        else:
            a = t0 + off - rng.randint(0, 3 * scale)
            b = t0 + d + off + rng.randint(0, 3 * scale)
        cons.append({"kind": "window", "person": i, "a": a, "b": b})

    if rng.random() < p_break:  # sometimes push one window past the slot
        i = rng.randrange(n_people)
        a = t0 + offs[i] + d + rng.randint(0, 2 * scale)
        b = min(day_end, a + d + rng.randint(0, 2 * scale))
        cons[i].update(a=a, b=b)

    kinds = ["blocked", "start_after", "end_by", "room"] + (["rule_unless"] if negation else [])
    used, extras, tries = set(), [], 0
    while len(extras) < n_extra and tries < (300 if base_pad else 60):
        tries += 1
        k = rng.choice(kinds + ["blocked"])  # blocked is a bit more common
        i = rng.randrange(n_people)
        off = offs[i]
        if k in ("start_after", "end_by") and (k, i) in used:
            continue
        if k in ("room", "rule_unless") and (k,) in used:
            continue
        if k == "blocked":
            if rng.random() < p_bad:
                x = t0 + rng.randint(-scale, d)       # overlaps the good slot
                w = rng.randint(1, 2) * scale
            elif base_pad:
                if rng.random() < 0.5:
                    candidates = [
                        hour
                        for hour in range(
                            t0 - base_pad_slots - scale,
                            t0 + d + base_pad_slots + scale,
                        )
                        if not (t0 - scale < hour < t0 + d)
                    ]
                    x = rng.choice(candidates)
                else:
                    x = t0 + rng.choice([-1, 1]) * (
                        base_pad_slots + rng.randint(3, 6) * scale
                    )
                w = scale
            else:
                x = (
                    t0 + d + rng.randint(0, 3 * scale)
                    if rng.random() < 0.5
                    else t0 - rng.randint(1, 3 * scale)
                )
                w = rng.randint(1, 2) * scale
            a = max(0, x + off)
            if base_pad:
                a = min(day_end - scale, a)
            c = {"kind": k, "person": i, "a": a, "b": min(day_end, a + w)}
        elif k == "start_after":
            if base_pad:
                v = t0 + off - (
                    rng.randint(0, base_pad_slots)
                    if rng.random() < 0.3
                    else base_pad_slots + scale + rng.randint(0, 2 * scale)
                )
            else:
                v = t0 + off - rng.randint(0, 2 * scale)
            if rng.random() < p_bad:
                v = t0 + off + rng.randint(1, 2 * scale)
            if base_pad:
                v = min(day_end, max(0, v))
            c = {"kind": k, "person": i, "h": v}
            used.add((k, i))
        elif k == "end_by":
            if base_pad:
                v = t0 + d + off + (
                    rng.randint(0, base_pad_slots)
                    if rng.random() < 0.3
                    else base_pad_slots + scale + rng.randint(0, 2 * scale)
                )
            else:
                v = t0 + d + off + rng.randint(0, 2 * scale)
            if rng.random() < p_bad:
                v = t0 + d + off - rng.randint(1, 2 * scale)
            if base_pad:
                v = min(day_end, max(0, v))
            c = {"kind": k, "person": i, "h": v}
            used.add((k, i))
        elif k == "room":
            if base_pad:
                a = (
                    t0 - rng.randint(0, 2 * scale)
                    if rng.random() > p_bad
                    else min(t0 + d + scale, day_end - d)
                )
                a = max(0, a)
                b = min(day_end, a + d + rng.randint(0, 2 * scale))
            else:
                a = (
                    t0 - rng.randint(0, 2 * scale)
                    if rng.random() > p_bad
                    else t0 + d + scale
                )
                b = a + d + rng.randint(0, 2 * scale)
            if b <= 20 * scale:                # second interval after the first
                c1 = b + rng.randint(1, 3 * scale)
                e = min(c1 + rng.randint(1, 3 * scale), day_end)
                if c1 >= e:
                    c1, e = max(0, b - 2 * scale), b
                pair = [(a, b), (c1, e)]
            else:                             # too late in the day: put it before
                e = min(day_end, a - rng.randint(1, 3 * scale))
                c1 = max(0, e - rng.randint(1, 3 * scale))
                pair = [(c1, e), (a, b)]
            c = {"kind": k, "a": pair[0][0], "b": pair[0][1], "c": pair[1][0], "e": pair[1][1]}
            used.add((k,))
        else:  # rule_unless
            end = t0 + d + rng.randint(0, scale)
            start = t0 + (
                rng.choice([scale, 2 * scale]) if rng.random() < p_bad else 0
            )
            if base_pad:
                end = min(day_end, end)
                start = min(day_end, start)
            c = {"kind": k, "end": end, "start": start}
            used.add((k,))
        extras.append(c)

    if len(extras) != n_extra:
        raise RuntimeError(f"Could not generate {n_extra} extra constraints for {pid}.")

    # ground truth from z3
    clauses = [to_z3(c, d, offs) for c in cons + extras]
    sols = solve_all(lambda m: [f(m) for f in clauses], hi=day_end - 1)

    # text
    duration_text = f"{d / scale:g}"
    intro = f"Schedule a {duration_text}-hour meeting for {', '.join(people[:-1])} and {people[-1]}."
    win = [render(c, people, cities, tzmode, negation, rng, scale) for c in cons]
    ext = [render(c, people, cities, tzmode, negation, rng, scale) for c in extras]
    rng.shuffle(ext)
    answer_format = (
        ALL_HALF_FMT
        if answer_mode == "all" and scale == 2
        else ALL_FMT
        if answer_mode == "all"
        else ANSWER_FMT
    )
    tail = (TZ_NOTE + " " if tzmode else "") + answer_format
    text = " ".join([intro] + win + ext + [tail])

    return {
        "id": pid,
        "domain": "scheduling",
        "text": text,
        "names": ["m"],
        "answer_mode": answer_mode,
        "slot_minutes": slot_minutes,
        "ground_truth": {"feasible": bool(sols), "n_solutions": len(sols), "solutions": sols},
        "features": {},
        "llm_correct": None,
        "solver_correct": None,
        "label": None,
        "gen_settings": {
            "n_people": n_people, "n_extra": len(extras), "negation": negation,
            "time_zones": tzmode, "duration": d,
            "n_constraints_expected": n_people + len(extras),
            "constraints": cons + extras, "offsets": offs,
            "slot_minutes": slot_minutes,
        },
    }


def generate(n, seed=0, hard=False):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        if hard:
            out.append(
                make_problem(
                    rng,
                    f"AH_{seed}_{i:04d}",
                    n_people=rng.randint(6, 12),
                    n_extra=rng.randint(8, 20),
                    negation=rng.random() < 0.5,
                    tzmode=rng.random() < 0.5,
                    p_break=0.10,
                    p_bad=0.025,
                    answer_mode="all",
                    base_pad=rng.randint(2, 4),
                )
            )
        else:
            out.append(
                make_problem(
                    rng,
                    f"A_{seed}_{i:04d}",
                    n_people=rng.randint(2, 8),
                    n_extra=rng.randint(1, 10),
                    negation=rng.random() < 0.5,
                    tzmode=rng.random() < 0.5,
                )
            )
    return out


def parse_hours(text, slot_minutes=60):
    """Return start-time units, [] for none, or None for an invalid answer line."""
    lines = [line for line in text.splitlines() if "ANSWER:" in line.upper()]
    if not lines:
        return None
    answer = lines[-1].split(":", 1)[1].strip()
    if answer.lower() == "none":
        return []
    if slot_minutes == 60:
        if not re.fullmatch(r"\d{1,2}(?:\s*,\s*\d{1,2})*", answer):
            return None
        return [int(hour.strip()) for hour in answer.split(",")]
    if slot_minutes == 30:
        if not re.fullmatch(r"\d{1,2}:\d{2}(?:\s*,\s*\d{1,2}:\d{2})*", answer):
            return None
        times = []
        for value in answer.split(","):
            hour, minute = (int(part) for part in value.strip().split(":"))
            if minute not in (0, 30) or hour > 23:
                return None
            times.append(hour * 2 + minute // 30)
        return times
    raise ValueError("slot_minutes must be 30 or 60")


def is_correct_gen(problem, llm_text):
    """Check one valid slot in normal mode or the exact slot list in hard mode."""
    slot_minutes = problem.get("slot_minutes", 60)
    prediction = parse_hours(llm_text, slot_minutes)
    if prediction is None:
        return False
    truth = sorted(solution["m"] for solution in problem["ground_truth"]["solutions"])
    if problem.get("answer_mode", "one") == "all":
        return prediction == truth
    if not truth:
        return prediction == []
    return len(prediction) == 1 and prediction[0] in truth


def summarize(probs):
    n = len(probs)
    feas = sum(p["ground_truth"]["feasible"] for p in probs)
    print(f"\n{n} problems | feasible {feas} ({feas / n:.0%}) | no solution {n - feas} ({(n - feas) / n:.0%})")
    for name, key in [("time zones", "time_zones"), ("negation", "negation")]:
        for val in (False, True):
            sub = [p for p in probs if p["gen_settings"][key] == val]
            if sub:
                f = sum(p["ground_truth"]["feasible"] for p in sub)
                print(f"  {name}={val!s:5}: {len(sub):3} problems, feasible {f / len(sub):.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--hard",
        action="store_true",
        help="hard mode: 6-12 people, 8-20 extra constraints, list every valid start hour",
    )
    ap.add_argument("--show", action="store_true", help="print each problem to read it")
    a = ap.parse_args()
    probs = generate(a.n, a.seed, hard=a.hard)
    if a.show:
        for p in probs:
            g = p["ground_truth"]
            print(f'\n[{p["id"]}] {p["gen_settings"]}')
            print(p["text"])
            print("TRUTH:", [s["m"] for s in g["solutions"]] if g["feasible"] else "none")
    summarize(probs)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(probs, open(a.out, "w"), indent=2)
        print("wrote", a.out)