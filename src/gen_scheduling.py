"""
Week 5: scheduling problem generator (Domain A).

Run from repo root:
    python -m src.gen_scheduling --n 20 --seed 0 --show
    python -m src.gen_scheduling --n 300 --seed 1 --out data/domainA/raw.json

Knobs (sampled per problem, or fixed with make_problem):
    n_people   2-8        n_extra  1-10 (constraints beyond each person's window)
    negation   on/off     time_zones on/off

Each constraint is stored as data, then BOTH the sentence and the Z3 clause
are built from it, so the text and the ground truth cannot disagree.
Hours are whole numbers, 24h clock. Answers are start hours (London time
when time zones are on).
"""
import argparse
import json
import os
import random

from z3 import And, Implies, Int, Or, Solver, sat

NAMES = ["Ana", "Ben", "Cara", "Dev", "Eli", "Fay", "Gus", "Hana"]
CITIES = [("London", 0), ("Lisbon", 0), ("Berlin", 1), ("Cairo", 2),
          ("Moscow", 3), ("Dubai", 4), ("Sao Paulo", -3), ("New York", -5)]

ANSWER_FMT = ("End with a final line exactly in the form `ANSWER: <start hour>` "
              "(e.g. `ANSWER: 14`), or `ANSWER: none` if no valid slot exists.")
TZ_NOTE = "Give the start hour in London time (UTC+0)."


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
def h(x):
    return f"{x}:00"

def render(c, people, cities, tzmode, negation, rng):
    k = c["kind"]
    p = people[c["person"]] if "person" in c else None
    if k == "window":
        if tzmode:
            city, off = cities[c["person"]]
            return f"{p} ({city}, UTC{off:+d}) is available {h(c['a'])}-{h(c['b'])} local time."
        return f"{p} is available {h(c['a'])}-{h(c['b'])}."
    lt = " local time" if tzmode else ""
    if k == "blocked":
        if negation:
            return rng.choice([f"{p} is unavailable from {h(c['a'])} to {h(c['b'])}{lt}.",
                               f"{p} cannot attend between {h(c['a'])} and {h(c['b'])}{lt}."])
        return f"{p} has a call from {h(c['a'])} to {h(c['b'])}{lt}."
    if k == "start_after":
        if negation:
            return f"{p} cannot attend a meeting that starts before {h(c['h'])}{lt}."
        return f"{p} can only start meetings from {h(c['h'])}{lt} onward."
    if k == "end_by":
        if negation:
            return f"{p} cannot be in a meeting that ends after {h(c['h'])}{lt}."
        return f"{p} must leave by {h(c['h'])}{lt}."
    if k == "room":
        t = (f"The only meeting room is free from {h(c['a'])} to {h(c['b'])} "
             f"and from {h(c['c'])} to {h(c['e'])}")
        return t + (" London time." if tzmode else ".")
    if k == "rule_unless":
        t = (f"A meeting may not run past {h(c['end'])} unless it starts at or after {h(c['start'])}")
        return t + (" London time." if tzmode else ".")
    raise ValueError(k)


# ---------- problem builder ------------------------------------------------------
def make_problem(rng, pid, n_people, n_extra, negation, tzmode, p_break=0.15, p_bad=0.08):
    d = rng.choice([1, 2])
    people = rng.sample(NAMES, n_people)

    for _ in range(500):  # pick cities so a sensible hidden slot t0 exists
        cities = [rng.choice(CITIES) for _ in people] if tzmode else [("", 0)] * n_people
        offs = [c[1] for c in cities]
        lo, hi = 9 - min(offs), 19 - d - max(offs)
        if lo <= hi:
            break
    t0 = rng.randint(lo, hi)  # hidden "good" slot in UTC: most windows contain it

    cons = []
    for i, off in enumerate(offs):  # one availability window per person
        a = t0 + off - rng.randint(0, 3)
        b = t0 + d + off + rng.randint(0, 3)
        cons.append({"kind": "window", "person": i, "a": a, "b": b})

    if rng.random() < p_break:  # sometimes push one window past the slot
        i = rng.randrange(n_people)
        a = t0 + offs[i] + d + rng.randint(0, 2)
        b = min(24, a + d + rng.randint(0, 2))
        cons[i].update(a=a, b=b)

    kinds = ["blocked", "start_after", "end_by", "room"] + (["rule_unless"] if negation else [])
    used, extras, tries = set(), [], 0
    while len(extras) < n_extra and tries < 60:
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
                x = t0 + rng.randint(-1, d)          # overlaps the good slot
            else:
                x = t0 + d + rng.randint(0, 3) if rng.random() < 0.5 else t0 - rng.randint(1, 3)
            a = max(0, x + off)
            c = {"kind": k, "person": i, "a": a, "b": min(24, a + rng.randint(1, 2))}
        elif k == "start_after":
            v = t0 + off - rng.randint(0, 2)
            if rng.random() < p_bad:
                v = t0 + off + rng.randint(1, 2)
            c = {"kind": k, "person": i, "h": v}
            used.add((k, i))
        elif k == "end_by":
            v = t0 + d + off + rng.randint(0, 2)
            if rng.random() < p_bad:
                v = t0 + d + off - rng.randint(1, 2)
            c = {"kind": k, "person": i, "h": v}
            used.add((k, i))
        elif k == "room":
            a = t0 - rng.randint(0, 2) if rng.random() > p_bad else t0 + d + 1
            b = a + d + rng.randint(0, 2)
            if b <= 20:                       # second interval after the first
                c1 = b + rng.randint(1, 3)
                e = min(c1 + rng.randint(1, 3), 24)
                pair = [(a, b), (c1, e)]
            else:                             # too late in the day: put it before
                e = a - rng.randint(1, 3)
                c1 = max(0, e - rng.randint(1, 3))
                pair = [(c1, e), (a, b)]
            c = {"kind": k, "a": pair[0][0], "b": pair[0][1], "c": pair[1][0], "e": pair[1][1]}
            used.add((k,))
        else:  # rule_unless
            c = {"kind": k, "end": t0 + d + rng.randint(0, 1), "start": t0 + (rng.choice([1, 2]) if rng.random() < p_bad else 0)}
            used.add((k,))
        extras.append(c)

    # ground truth from z3
    clauses = [to_z3(c, d, offs) for c in cons + extras]
    sols = solve_all(lambda m: [f(m) for f in clauses])

    # text
    intro = f"Schedule a {d}-hour meeting for {', '.join(people[:-1])} and {people[-1]}."
    win = [render(c, people, cities, tzmode, negation, rng) for c in cons]
    ext = [render(c, people, cities, tzmode, negation, rng) for c in extras]
    rng.shuffle(ext)
    tail = (TZ_NOTE + " " if tzmode else "") + ANSWER_FMT
    text = " ".join([intro] + win + ext + [tail])

    return {
        "id": pid,
        "domain": "scheduling",
        "text": text,
        "names": ["m"],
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
        },
    }


def generate(n, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        out.append(make_problem(
            rng, f"A_{seed}_{i:04d}",
            n_people=rng.randint(2, 8), n_extra=rng.randint(1, 10),
            negation=rng.random() < 0.5, tzmode=rng.random() < 0.5))
    return out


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
    ap.add_argument("--show", action="store_true", help="print each problem to read it")
    a = ap.parse_args()
    probs = generate(a.n, a.seed)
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