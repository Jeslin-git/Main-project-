import itertools
import unittest

from src.gen_advanced_scheduling import generate_advanced, is_correct_advanced


def _python_multi_solutions(problem):
    settings = problem["gen_settings"]
    meetings = settings["meetings"]
    solutions = []

    for values in itertools.product(range(48), repeat=len(meetings)):
        starts = dict(zip(meetings, values))
        valid = True

        for meeting in meetings:
            duration = settings["durations"][meeting]
            for person in settings["participants"][meeting]:
                local_start = starts[meeting] + settings["offsets"][person]
                window = settings["windows"][person]
                valid &= (
                    local_start >= window["a"]
                    and local_start + duration <= window["b"]
                )

        for previous, following in zip(meetings, meetings[1:]):
            valid &= (
                starts[previous]
                + settings["durations"][previous]
                + settings["gap_slots"]
                <= starts[following]
            )

        for constraint in settings["constraints"]:
            meeting = constraint["meeting"]
            start = starts[meeting]
            duration = settings["durations"][meeting]
            person = constraint.get("person")
            offset = settings["offsets"][person] if person is not None else 0
            local_start = start + offset
            kind = constraint["kind"]

            if kind == "blocked":
                valid &= (
                    local_start + duration <= constraint["a"]
                    or local_start >= constraint["b"]
                )
            elif kind == "start_after":
                valid &= local_start >= constraint["h"]
            elif kind == "end_by":
                valid &= local_start + duration <= constraint["h"]
            elif kind == "room":
                valid &= (
                    start >= constraint["a"]
                    and start + duration <= constraint["b"]
                ) or (
                    start >= constraint["c"]
                    and start + duration <= constraint["e"]
                )
            elif kind == "rule_unless":
                valid &= (
                    start + duration <= constraint["end"]
                    or start >= constraint["start"]
                )
            else:
                raise AssertionError(f"Unknown constraint kind: {kind}")

        if valid:
            solutions.append(starts)
    return solutions


def _answer_time(slot):
    return f"{slot // 2:02d}:{(slot % 2) * 30:02d}"


class AdvancedSchedulingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problems = generate_advanced(12, seed=100)

    def test_mix_and_half_hour_solution_lists(self):
        counts = {}
        for problem in self.problems:
            counts[problem["variant"]] = counts.get(problem["variant"], 0) + 1
            settings = problem["gen_settings"]
            self.assertTrue(8 <= settings["n_people"] <= 12)
            self.assertTrue(12 <= settings["n_extra"] <= 20)
            self.assertEqual(problem["slot_minutes"], 30)

            if problem["answer_mode"] == "all":
                truth = problem["ground_truth"]["solutions"]
                answer = (
                    "ANSWER: "
                    + ", ".join(_answer_time(solution["m"]) for solution in truth)
                    if truth
                    else "ANSWER: none"
                )
                self.assertTrue(is_correct_advanced(problem, answer))

        self.assertEqual(
            counts,
            {"half_hour_all": 6, "two_meetings": 3, "three_meetings": 3},
        )

    def test_multi_meeting_answer_format_lists_all_meetings(self):
        for problem in self.problems:
            if problem["answer_mode"] != "schedule":
                continue
            expected = ", ".join(
                f"{meeting}=09:00"
                for meeting in problem["gen_settings"]["meetings"]
            )
            self.assertIn(f"`ANSWER: {expected}`", problem["text"])
            self.assertIn("including every meeting exactly once", problem["text"])

    def test_multi_meeting_ground_truth_matches_independent_enumeration(self):
        multi_problems = [
            problem for problem in self.problems
            if problem["answer_mode"] == "schedule"
        ]
        for problem in multi_problems:
            expected = _python_multi_solutions(problem)
            self.assertEqual(problem["ground_truth"]["solutions"], expected)

            if expected:
                schedule = expected[0]
                answer = "ANSWER: " + ", ".join(
                    f"{meeting}={_answer_time(start)}"
                    for meeting, start in schedule.items()
                )
                self.assertTrue(is_correct_advanced(problem, answer))
                incomplete = "ANSWER: " + ", ".join(
                    f"{meeting}={_answer_time(start)}"
                    for meeting, start in list(schedule.items())[:-1]
                )
                self.assertFalse(is_correct_advanced(problem, incomplete))
            else:
                self.assertTrue(is_correct_advanced(problem, "ANSWER: none"))
                self.assertFalse(
                    is_correct_advanced(problem, "ANSWER: M1=09:00")
                )

    def test_targeted_mix_emphasizes_three_meeting_cases(self):
        problems = generate_advanced(40, seed=101, mix="targeted")
        counts = {}
        for problem in problems:
            counts[problem["variant"]] = counts.get(problem["variant"], 0) + 1
            self.assertEqual(problem["evaluation_mix"], "targeted")

        self.assertEqual(
            counts,
            {"half_hour_all": 4, "two_meetings": 8, "three_meetings": 28},
        )

    def test_intensive_mix_uses_only_multi_meeting_cases(self):
        problems = generate_advanced(40, seed=102, mix="intensive")
        counts = {}
        for problem in problems:
            counts[problem["variant"]] = counts.get(problem["variant"], 0) + 1
            self.assertEqual(problem["evaluation_mix"], "intensive")

        self.assertEqual(
            counts,
            {"two_meetings": 4, "three_meetings": 36},
        )


if __name__ == "__main__":
    unittest.main()
