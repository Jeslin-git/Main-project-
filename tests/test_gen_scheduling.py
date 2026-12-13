import unittest

from src.gen_scheduling import generate, is_correct_gen, parse_hours


def _python_solutions(problem):
    settings = problem["gen_settings"]
    duration = settings["duration"]
    offsets = settings["offsets"]
    solutions = []

    for start in range(24):
        valid = True
        for constraint in settings["constraints"]:
            kind = constraint["kind"]
            offset = offsets[constraint["person"]] if "person" in constraint else 0
            local_start = start + offset

            if kind == "window":
                valid = (
                    local_start >= constraint["a"]
                    and local_start + duration <= constraint["b"]
                )
            elif kind == "blocked":
                valid = (
                    local_start + duration <= constraint["a"]
                    or local_start >= constraint["b"]
                )
            elif kind == "start_after":
                valid = local_start >= constraint["h"]
            elif kind == "end_by":
                valid = local_start + duration <= constraint["h"]
            elif kind == "room":
                valid = (
                    (start >= constraint["a"] and start + duration <= constraint["b"])
                    or (
                        start >= constraint["c"]
                        and start + duration <= constraint["e"]
                    )
                )
            elif kind == "rule_unless":
                valid = (
                    start + duration <= constraint["end"]
                    or start >= constraint["start"]
                )
            else:
                raise AssertionError(f"Unknown constraint kind: {kind}")

            if not valid:
                break

        if valid:
            solutions.append({"m": start})
    return solutions


class SchedulingGeneratorTests(unittest.TestCase):
    def test_default_generation_keeps_normal_mode_ranges(self):
        problems = generate(12, seed=0)

        for problem in problems:
            settings = problem["gen_settings"]
            self.assertTrue(2 <= settings["n_people"] <= 8)
            self.assertTrue(1 <= settings["n_extra"] <= 10)
            self.assertEqual(problem["answer_mode"], "one")
            self.assertIn("ANSWER: <start hour>", problem["text"])

    def test_hard_generation_bounds_and_z3_ground_truth(self):
        problems = generate(60, seed=100, hard=True)

        self.assertEqual(len(problems), 60)
        for problem in problems:
            settings = problem["gen_settings"]
            constraints = settings["constraints"]
            truth = problem["ground_truth"]["solutions"]

            self.assertTrue(6 <= settings["n_people"] <= 12)
            self.assertTrue(8 <= settings["n_extra"] <= 20)
            self.assertEqual(settings["n_extra"], len(constraints) - settings["n_people"])
            self.assertEqual(problem["answer_mode"], "all")
            self.assertIn("List EVERY valid start hour in increasing order", problem["text"])
            self.assertEqual(truth, _python_solutions(problem))

            for constraint in constraints:
                for key in ("a", "b", "c", "e", "h", "start", "end"):
                    if key in constraint:
                        self.assertTrue(
                            0 <= constraint[key] <= 24,
                            f"{problem['id']} has out-of-day {key}: {constraint[key]}",
                        )

    def test_hard_answer_requires_the_exact_ordered_solution_set(self):
        problem = {
            "answer_mode": "all",
            "ground_truth": {
                "solutions": [{"m": 9}, {"m": 10}, {"m": 14}],
            },
        }

        self.assertEqual(parse_hours("ANSWER: 9, 10, 14"), [9, 10, 14])
        self.assertTrue(is_correct_gen(problem, "ANSWER: 9, 10, 14"))
        self.assertFalse(is_correct_gen(problem, "ANSWER: 9, 14"))
        self.assertFalse(is_correct_gen(problem, "ANSWER: 9, 10, 14, 15"))
        self.assertFalse(is_correct_gen(problem, "ANSWER: 10, 9, 14"))
        self.assertFalse(is_correct_gen(problem, "ANSWER: 9, 9, 10, 14"))
        self.assertFalse(is_correct_gen(problem, "ANSWER: none"))
        self.assertIsNone(parse_hours("No answer line"))

    def test_one_answer_mode_remains_supported(self):
        problem = {
            "ground_truth": {"solutions": [{"m": 11}, {"m": 12}]},
        }
        unsatisfiable = {"ground_truth": {"solutions": []}}

        self.assertTrue(is_correct_gen(problem, "ANSWER: 12"))
        self.assertFalse(is_correct_gen(problem, "ANSWER: 12, 13"))
        self.assertTrue(is_correct_gen(unsatisfiable, "ANSWER: none"))
        self.assertFalse(is_correct_gen(unsatisfiable, "ANSWER: 12"))


if __name__ == "__main__":
    unittest.main()
