# Design (frozen v1)

Project: learning when an LLM should answer directly vs. hand off to a symbolic solver (Z3 / Prolog), and testing whether the router transfers across domains.

Status: DRAFT until the guide review, then frozen.

---

## 1. Label rule (decided once, never changed)

| LLM-direct | Solver-assisted | Label |
|---|---|---|
| correct | any | `LLM` (cheaper, so it wins ties) |
| wrong | correct | `SOLVER` |
| wrong | wrong | `DROP` (flag it, exclude from training) |

- LLM-direct = 3 samples, majority vote (Week 7).
- Solver-assisted = NL to Z3 with up to 3 retries, then fall back to LLM-direct (Week 10).
- A translation failure that ends in a wrong answer counts as solver-assisted wrong.

## 2. Data format

One JSON object per problem:

```json
{
  "id": "sched_p04",
  "domain": "scheduling",
  "text": "Priya and Dev are both free from 9:00 to 17:00 ...",
  "ground_truth": {"feasible": true, "solutions": [{"m": 14}, {"m": 15}, {"m": 16}]},
  "features": {},
  "llm_correct": null,
  "solver_correct": null,
  "label": null
}
```

- `domain`: scheduling (A), rules (B), optimization (C).
- `features`: filled by the extractor in Week 11.
- `label`: LLM, SOLVER or DROP, computed only by the label rule.
- Domain A: 80% train / 20% test, fixed seed. Domains B and C: test only.

## 3. Feature list v1

| Feature | How to count |
|---|---|
| n_people | Distinct named people (not cities, rooms, teams) |
| n_constraints | Each clause that restricts time (a window, a blocked interval, a cannot/unless rule). A window shared by "all/both" counts once |
| n_negation_cues | cannot, can't, not, no, nobody, never, unless, except, unavailable, busy, booked |
| max_negation_depth | Most negation cues in a single sentence |
| n_conditionals | if / unless / only if |
| n_numeric | Clock times plus durations written as numbers |
| n_temporal_words | before, after, until, by, past, later, earlier, during, between |
| n_time_zones | Distinct UTC offsets stated |
| n_meetings | Separate meetings to schedule |
| n_cross_meeting_rules | Rules linking meetings: order, gap, no-overlap |
| output_type | 0 = yes/no, 1 = one value, 2 = several values |
| n_words | Word count |

## 4. Annotation guidelines

1. Read the whole text first, then count one feature at a time.
2. People: each named person once. Not cities, rooms or teams.
3. Constraints: one clause = one constraint. "Ben is free 9-14 and busy 10-11" is 2. "Ana, Ben and Cy are all free 9-17" is 1.
4. Negations: count every cue word from the list. Implied negation ("Ben has a call 11-12") is 0 cue words, but still a constraint.
5. Depth: the most cues in any single sentence.
6. Numbers: each clock time and each duration counts one. "9:00 to 17:00" is 2. Do not count UTC offsets.
7. Time zones: distinct offsets only.
8. When unsure: write the case in docs/annotation_edge_cases.md and decide once for everyone.
9. Do not look at the label or the extractor output while annotating.

## 5. Related work

| Paper | What it does | What it does not do | How this project differs |
|---|---|---|---|
| Logic-LM | LLM translates to symbolic form, solver runs it | Always uses the solver | Learns when to use it |
| LINC | LLM to first-order logic, prover, majority vote | Always uses the prover | Skips solver when LLM is right; tests transfer |
| RouteLLM | Routes between strong and weak LLMs | Never routes to a solver | Routes LLM vs. always-correct solver |
| SymRAG | TO FILL | | |
| Hakim et al. review | TO FILL | | |

## 6. Hypotheses

- H1: router trained on A shows a small drop on B.
- H2: a larger drop on C.
- H3: router beats LLM-only and always-solver, stays below the per-domain upper bound.
