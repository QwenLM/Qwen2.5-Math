import unittest

from trajectory import text_to_trajectory


class TrajectoryParsingTest(unittest.TestCase):
    def test_repeated_tool_turns_preserve_content_and_final_newline(self):
        turn = "plan\n```python\nx = 1\n```\n```output\n1\n```\n"
        expected = [
            {"role": "rationale", "content": "plan\n"},
            {"role": "program", "content": "x = 1\n"},
            {"role": "output", "content": "1\n"},
        ]
        for end in ("done", "done\n"):
            with self.subTest(end=end):
                self.assertEqual(
                    text_to_trajectory(turn * 50 + end),
                    expected * 50 + [{"role": "rationale", "content": end}],
                )
