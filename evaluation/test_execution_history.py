import unittest

from trajectory import extract_program, is_execution_success


class ExecutionHistoryTest(unittest.TestCase):
    def test_determinant_output_keeps_the_definition_for_the_next_step(self):
        trajectory = [
            {"role": "program", "content": "det = 2 * 3 - 1\nprint('determinant:', det)"},
            {"role": "output", "content": "determinant: 5"},
            {"role": "program", "content": "print(det ** 2)"},
        ]
        program = extract_program(trajectory=trajectory)
        self.assertIn("det = 2 * 3 - 1", program)
        self.assertIn("print(det ** 2)", program)

    def test_non_finite_values_still_mark_a_failed_step(self):
        for output in ("NaN", "array([1, nan])", "determinant: -NaN", "ValueError: invalid input"):
            with self.subTest(output=output):
                self.assertFalse(is_execution_success(output))
