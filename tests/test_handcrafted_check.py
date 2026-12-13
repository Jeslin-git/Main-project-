import unittest

from experiments.handcrafted_check import CHALLENGES, _score


class HandcraftedCheckTests(unittest.TestCase):
    def test_timezone_answer_matches_verified_interval(self):
        challenge = CHALLENGES[0]
        self.assertEqual(
            _score(challenge, "ANSWER: 14:30-15:45 UTC"),
            (True, False),
        )
        self.assertEqual(
            _score(challenge, "ANSWER: 13:00-14:15 UTC"),
            (False, False),
        )

    def test_slot_order_requires_every_meeting_in_the_unique_order(self):
        challenge = CHALLENGES[1]
        self.assertEqual(
            _score(challenge, "ANSWER: M1, M5, M2, M4, M3, M6"),
            (True, False),
        )
        self.assertEqual(
            _score(challenge, "ANSWER: M1, M5, M2, M3, M4, M6"),
            (False, False),
        )

    def test_room_answer_checks_additional_room_and_minimum_capacity(self):
        challenge = CHALLENGES[2]
        self.assertEqual(
            _score(
                challenge,
                "ANSWER: extra_rooms=1, minimum_capacity=8",
            ),
            (True, False),
        )
        self.assertEqual(
            _score(
                challenge,
                "ANSWER: extra_rooms=1, minimum_capacity=12, listed_class=Large",
            ),
            (True, False),
        )
        self.assertEqual(
            _score(
                challenge,
                "ANSWER: extra_rooms=1, minimum_capacity=9",
            ),
            (False, False),
        )

    def test_missing_answer_line_is_unparseable(self):
        self.assertEqual(_score(CHALLENGES[0], "No final answer."), (False, True))


if __name__ == "__main__":
    unittest.main()
