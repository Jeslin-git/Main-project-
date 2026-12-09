"""
Week 2 pilot: 20 hand-written scheduling problems with Z3 ground truth.

Run from repo root:   python -m experiments.pilot_problems
Writes:               data/pilot/pilot_problems.json

Conventions
- All start times are whole hours, 24-hour clock.
- Problems with time zones: answer is in London time (UTC+0).
- A window "free 9:00-12:00" means the meeting must START >= 9 and END <= 12.
- Ground truth = the COMPLETE set of valid answers (Z3 enumerates all of them),
  so an LLM answer is correct iff it is in the set (or "none" when unsat).
"""
import json
import os
import re

from z3 import And, Implies, Int, Not, Or, Solver, sat

# ---------- helpers ----------------------------------------------------------

def within(s, d, a, b):
    """meeting [s, s+d) lies inside window [a, b)"""
    return And(s >= a, s + d <= b)

def avoid(s, d, a, b):
    """meeting [s, s+d) does not overlap blocked interval [a, b)"""
    return Or(s + d <= a, s >= b)

def tz(a, b, offset):
    """local window [a, b) at UTC offset -> window in UTC/London time"""
    return a - offset, b - offset

def solve_all(names, build, lo=0, hi=23):
    vs = {n: Int(n) for n in names}
    s = Solver()
    for v in vs.values():
        s.add(v >= lo, v <= hi)
    s.add(*build(vs))
    sols = []
    while s.check() == sat:
        m = s.model()
        sol = {n: m[v].as_long() for n, v in vs.items()}
        sols.append(sol)
        s.add(Or([v != sol[n] for n, v in vs.items()]))
    return sols

SINGLE = "End with a final line exactly in the form `ANSWER: <start hour>` (e.g. `ANSWER: 14`), or `ANSWER: none` if no valid slot exists."
TZ_NOTE = " Give the start hour in London time (UTC+0)."

def multi_fmt(names):
    ex = ", ".join(f"{n}=<hour>" for n in names)
    return f"End with a final line exactly in the form `ANSWER: {ex}`, or `ANSWER: none` if no valid schedule exists."

# ---------- problems ---------------------------------------------------------
P = []

def add(pid, tier, n_people, n_meetings, has_tz, has_neg, text, names, build, lo=0, hi=23):
    fmt = SINGLE if len(names) == 1 else multi_fmt(names)
    if has_tz:
        fmt = TZ_NOTE.strip() + " " + fmt
    P.append(dict(id=pid, tier=tier, n_people=n_people, n_meetings=n_meetings,
                  has_timezones=has_tz, has_negation=has_neg,
                  text=text + " " + fmt, names=names, build=build, lo=lo, hi=hi))

# ===== EASY: 2 people, ~1 constraint =========================================
add("sched_p01", "easy", 2, 1, False, False,
    "Alice is free from 9:00 to 12:00. Bob is free from 11:00 to 14:00. Find a start time for a 1-hour meeting that works for both.",
    ["m"], lambda v: [within(v["m"], 1, 9, 12), within(v["m"], 1, 11, 14)])

add("sched_p02", "easy", 2, 1, False, False,
    "Alice is free from 10:00 to 13:00. Bob is free from 9:00 to 12:00. They need a 2-hour meeting. Find a start time that works for both.",
    ["m"], lambda v: [within(v["m"], 2, 10, 13), within(v["m"], 2, 9, 12)])

add("sched_p03", "easy", 2, 1, False, False,
    "Alice is free from 13:00 to 17:00. Bob is free from 8:00 to 11:00. They need a 1-hour meeting. Find a start time that works for both.",
    ["m"], lambda v: [within(v["m"], 1, 13, 17), within(v["m"], 1, 8, 11)])

add("sched_p04", "easy", 2, 1, False, True,
    "Priya and Dev are both free from 9:00 to 17:00 and need a 1-hour meeting. Dev cannot attend any meeting that starts before 14:00.",
    ["m"], lambda v: [within(v["m"], 1, 9, 17), v["m"] >= 14])

add("sched_p05", "easy", 2, 1, False, True,
    "Sam and Lee are both free from 9:00 to 17:00 and need a 2-hour meeting. Lee is at lunch from 12:00 to 13:00 and cannot attend during that time.",
    ["m"], lambda v: [within(v["m"], 2, 9, 17), avoid(v["m"], 2, 12, 13)])

# ===== MEDIUM: 3 people, 2-3 constraints =====================================
add("sched_p06", "medium", 3, 1, False, True,
    "Ana is free 9:00-15:00, Ben is free 10:00-16:00 and Chloe is free 8:00-12:00. They need a 1-hour meeting. Chloe cannot attend a meeting that starts at 11:00 or later.",
    ["m"], lambda v: [within(v["m"], 1, 9, 15), within(v["m"], 1, 10, 16),
                      within(v["m"], 1, 8, 12), v["m"] < 11])

add("sched_p07", "medium", 3, 1, False, True,
    "Ana, Ben and Cy are all free 9:00-18:00 and need a 2-hour meeting. Ana has a standup from 9:00 to 10:00. Ben has a call from 11:00 to 12:00. Cy must leave by 15:00, so the meeting must end by 15:00.",
    ["m"], lambda v: [within(v["m"], 2, 9, 18), avoid(v["m"], 2, 9, 10),
                      avoid(v["m"], 2, 11, 12), v["m"] + 2 <= 15])

add("sched_p08", "medium", 3, 1, False, False,
    "Ana is free 9:00-11:00, Ben is free 10:00-12:00 and Cy is free 11:00-13:00. They need a 1-hour meeting with all three present. Find a start time.",
    ["m"], lambda v: [within(v["m"], 1, 9, 11), within(v["m"], 1, 10, 12), within(v["m"], 1, 11, 13)])

add("sched_p09", "medium", 3, 1, False, True,
    "Ana is free 9:00-15:00, Ben is free 10:00-17:00 and Cy is free 9:00-17:00, but Cy cannot attend any meeting that starts before 12:00. The meeting needs a room for 1 hour, and the only room is available 10:00-12:00 and 14:00-16:00. Find a start time.",
    ["m"], lambda v: [within(v["m"], 1, 9, 15), within(v["m"], 1, 10, 17), within(v["m"], 1, 9, 17),
                      v["m"] >= 12,
                      Or(within(v["m"], 1, 10, 12), within(v["m"], 1, 14, 16))])

add("sched_p10", "medium", 3, 1, False, True,
    "Ana, Ben and Cy are all free 9:00-17:00, except Ben, who is only free from 10:00. They need a 2-hour meeting. A meeting may not run past 12:00 unless it starts at 13:00 or later.",
    ["m"], lambda v: [within(v["m"], 2, 9, 17), v["m"] >= 10,
                      Implies(v["m"] + 2 > 12, v["m"] >= 13)])

# ===== HARD: 3-5 people, time zones, cannot-clauses, 2 meetings ==============
def tzwin(v, d, a, b, off):
    lo_, hi_ = tz(a, b, off)
    return within(v, d, lo_, hi_)

add("sched_p11", "hard", 3, 1, True, False,
    "Ana is in London (UTC+0), Ben is in New York (UTC-5) and Maya is in Berlin (UTC+1). Each is available 9:00-17:00 in their own local time. Find a start time for a 1-hour meeting.",
    ["m"], lambda v: [tzwin(v["m"], 1, 9, 17, 0), tzwin(v["m"], 1, 9, 17, -5), tzwin(v["m"], 1, 9, 17, 1)])

add("sched_p12", "hard", 3, 1, True, True,
    "Ana is in London (UTC+0), Ben is in New York (UTC-5) and Maya is in Berlin (UTC+1). Each is available 9:00-17:00 in their own local time. Maya cannot be in a meeting that ends after 15:00 Berlin time. Find a start time for a 1-hour meeting.",
    ["m"], lambda v: [tzwin(v["m"], 1, 9, 17, 0), tzwin(v["m"], 1, 9, 17, -5), tzwin(v["m"], 1, 9, 17, 1),
                      v["m"] + 1 <= 15 - 1])

add("sched_p13", "hard", 4, 1, True, True,
    "Ana is in London (UTC+0), Omar in Dubai (UTC+4), Ivan in Moscow (UTC+3) and Nour in Cairo (UTC+2). Each is available 9:00-17:00 local time. Nour is unavailable from 12:00 to 13:00 Cairo time. They need a 2-hour meeting.",
    ["m"], lambda v: [tzwin(v["m"], 2, 9, 17, 0), tzwin(v["m"], 2, 9, 17, 4),
                      tzwin(v["m"], 2, 9, 17, 3), tzwin(v["m"], 2, 9, 17, 2),
                      avoid(v["m"], 2, 12 - 2, 13 - 2)])

add("sched_p14", "hard", 5, 1, True, True,
    "Ana (London, UTC+0) is available 9:00-17:00 local. Ben (New York, UTC-5) is available 9:00-17:00 local. Carla (Sao Paulo, UTC-3) is available 9:00-17:00 local. Dev (Lisbon, UTC+0) is available 10:00-18:00 local. Eve (Reykjavik, UTC+0) is available 8:00-16:00 local. Dev cannot attend a meeting that starts at 15:00 Lisbon time. They need a 1-hour meeting.",
    ["m"], lambda v: [tzwin(v["m"], 1, 9, 17, 0), tzwin(v["m"], 1, 9, 17, -5),
                      tzwin(v["m"], 1, 9, 17, -3), tzwin(v["m"], 1, 10, 18, 0),
                      tzwin(v["m"], 1, 8, 16, 0), v["m"] != 15])

add("sched_p15", "hard", 3, 2, False, True,
    "Ana, Ben and Cy must schedule two 1-hour meetings on the same day. Meeting 1 is Ana and Ben. Meeting 2 is Ben and Cy. Ana is free 9:00-12:00, Ben is free 9:00-14:00 and Cy is free 11:00-15:00. Ben needs at least a 1-hour break between his two meetings (one must end at least an hour before the other starts).",
    ["M1", "M2"], lambda v: [within(v["M1"], 1, 9, 12), within(v["M1"], 1, 9, 14),
                             within(v["M2"], 1, 9, 14), within(v["M2"], 1, 11, 15),
                             Or(v["M2"] >= v["M1"] + 2, v["M1"] >= v["M2"] + 2)])

# ===== VERY HARD: 5 people + tz + chains, multiple meetings, tricky unsat =====
def p16_17(ben_cap_berlin):
    def build(v):
        m = v["m"]
        return [tzwin(m, 2, 9, 17, 0),    # Ana, London
                tzwin(m, 2, 9, 17, 1),    # Ben, Berlin
                tzwin(m, 2, 9, 17, 2),    # Chloe, Cairo
                tzwin(m, 2, 9, 17, 4),    # Dan, Dubai
                tzwin(m, 2, 10, 18, 3),   # Eli, Moscow
                avoid(m, 2, 11 - 2, 12 - 2),            # Chloe call 11-12 Cairo
                m + 2 <= ben_cap_berlin - 1]            # Ben cap in Berlin time -> UTC
    return build

_p16_base = ("Ana is in London (UTC+0), Ben in Berlin (UTC+1), Chloe in Cairo (UTC+2), Dan in Dubai (UTC+4) and Eli in Moscow (UTC+3). "
             "Ana, Ben, Chloe and Dan are each available 9:00-17:00 local time; Eli is available 10:00-18:00 local time. "
             "Chloe has a standing call from 11:00 to 12:00 Cairo time. They need a 2-hour meeting. ")

add("sched_p16", "very_hard", 5, 1, True, True,
    _p16_base + "Ben cannot be in a meeting that ends after 13:00 Berlin time.",
    ["m"], p16_17(13))

add("sched_p17", "very_hard", 5, 1, True, True,
    _p16_base + "Ben cannot be in a meeting that ends after 12:00 Berlin time.",
    ["m"], p16_17(12))

add("sched_p18", "very_hard", 4, 2, False, True,
    "Ana, Ben, Cy and Dee need to hold two meetings in the same meeting room on the same day. Meeting X (2 hours) needs Ana, Ben and Cy. Meeting Y (1 hour) needs Ben and Dee. "
    "The room is already booked 10:00-11:00 and 13:00-14:00 by other teams. Ana is free 9:00-16:00, Ben is free 9:00-17:00, Cy is free 11:00-17:00, and Dee is free 9:00-12:00 and again 15:00-17:00. "
    "The meetings cannot overlap, and Ben needs at least a 1-hour gap between the end of one meeting and the start of the other.",
    ["X", "Y"], lambda v: [within(v["X"], 2, 9, 16), within(v["X"], 2, 9, 17), within(v["X"], 2, 11, 17),
                           within(v["Y"], 1, 9, 17),
                           Or(within(v["Y"], 1, 9, 12), within(v["Y"], 1, 15, 17)),
                           avoid(v["X"], 2, 10, 11), avoid(v["X"], 2, 13, 14),
                           avoid(v["Y"], 1, 10, 11), avoid(v["Y"], 1, 13, 14),
                           Or(v["Y"] >= v["X"] + 2 + 1, v["X"] >= v["Y"] + 1 + 1)])

def p19(v):
    m, d = v["m"], 3
    cs = []
    for a, b, off in [(9, 19, 0), (9, 19, -5), (9, 19, 1), (9, 19, 2), (9, 19, -3)]:
        cs.append(tzwin(m, d, a, b, off))
        if d >= 2:                                   # rule: not past 18:00 local unless < 2h
            cs.append(m + d <= 18 - off)
    return cs

add("sched_p19", "very_hard", 5, 1, True, True,
    "Five colleagues must meet for a 3-hour workshop. Ana is in London (UTC+0), Ben in New York (UTC-5), Cam in Berlin (UTC+1), Dev in Cape Town (UTC+2) and Eve in Sao Paulo (UTC-3). "
    "Everyone is available 9:00-19:00 in their own local time. Company rule: nobody may be in a meeting past 18:00 local time unless the meeting is shorter than 2 hours.",
    ["m"], p19)

add("sched_p20", "very_hard", 4, 3, False, True,
    "Four colleagues schedule three 1-hour meetings in one day. Every meeting starts on the hour between 9:00 and 13:00 (so the last may end at 14:00). "
    "Meeting M1 is Ana and Ben, M2 is Ben and Cy, and M3 is Cy and Dee. M1 must come before M2, and M2 before M3. "
    "Ben is busy 10:00-11:00. Cy cannot attend anything that starts before 11:00. Dee is only free from 12:00 onward. Ana cannot attend M1 unless it starts before 11:00.",
    ["M1", "M2", "M3"], lambda v: [v["M1"] < v["M2"], v["M2"] < v["M3"],
                                   avoid(v["M1"], 1, 10, 11), avoid(v["M2"], 1, 10, 11),
                                   v["M2"] >= 11, v["M3"] >= 11, v["M3"] >= 12,
                                   v["M1"] < 11],
    lo=9, hi=13)

# ---------- answer checker (used by the LLM runner later) ---------------------

def parse_answer(text, names):
    """Return None (= 'none'), a dict {name: hour}, or 'UNPARSEABLE'."""
    lines = [l for l in text.splitlines() if "ANSWER" in l.upper()]
    if not lines:
        return "UNPARSEABLE"
    ans = lines[-1].split(":", 1)[-1] if ":" in lines[-1] else lines[-1]
    low = ans.lower()
    if "none" in low or "no valid" in low:
        return None
    if len(names) == 1:
        nums = re.findall(r"\d{1,2}", re.sub(r":\d{2}", "", ans))
        return {names[0]: int(nums[0])} if nums else "UNPARSEABLE"
    vals = re.findall(r"=\s*(\d{1,2})", re.sub(r":\d{2}", "", ans))
    if len(vals) != len(names):
        return "UNPARSEABLE"
    return {n: int(x) for n, x in zip(names, vals)}

def is_correct(problem, llm_text):
    gt = problem["ground_truth"]
    pred = parse_answer(llm_text, problem["names"])
    if pred == "UNPARSEABLE":
        return False
    if not gt["feasible"]:
        return pred is None
    return pred is not None and pred in gt["solutions"]

# ---------- build + verify ----------------------------------------------------

def main():
    out = []
    for p in P:
        sols = solve_all(p["names"], p["build"], p["lo"], p["hi"])
        rec = {k: v for k, v in p.items() if k not in ("build", "lo", "hi")}
        rec.update(domain="scheduling",
                   ground_truth={"feasible": bool(sols), "n_solutions": len(sols), "solutions": sols})
        out.append(rec)
        print(f'{p["id"]} [{p["tier"]:9}] feasible={bool(sols)!s:5} n_solutions={len(sols):2}  {sols[:3]}')
    os.makedirs("data/pilot", exist_ok=True)
    with open("data/pilot/pilot_problems.json", "w") as f:
        json.dump(out, f, indent=2)
    unsat = sum(not r["ground_truth"]["feasible"] for r in out)
    print(f"\n{len(out)} problems written. unsat: {unsat}, feasible: {len(out) - unsat}")

if __name__ == "__main__":
    main()