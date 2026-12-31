import unittest

from grader import math_equal, math_equal_process
from parser import parse_ground_truth, run_execute


class MathEqualParenthesesTest(unittest.TestCase):
    def test_grouping_is_not_stripped(self):
        self.assertFalse(math_equal("2x+1", "2(x+1)"))
        self.assertFalse(math_equal("2\\cdot3+1", "2\\cdot(3+1)"))
        self.assertFalse(math_equal("a-(b+c)", "a-b+c"))
        self.assertFalse(math_equal("(a+b)^2", "a^2+b^2"))
        self.assertFalse(math_equal("2^{1+2}", "2^1+2"))
        self.assertFalse(math_equal("x^{(a+b)}", "x^a+b"))

    def test_equivalent_grouping_forms_still_match(self):
        self.assertTrue(math_equal("2(x+1)", "2x+2"))
        self.assertTrue(math_equal("2\\cdot(3+1)", "8"))
        self.assertTrue(math_equal("(x+1)^2", "x^2+2x+1"))
        self.assertTrue(math_equal("(2x+1)", "2x+1"))
        self.assertTrue(math_equal("(1, 2)", "(1, \\frac{4}{2})"))

    def test_latex_shorthand_still_matches(self):
        self.assertTrue(math_equal("\\frac{1}{2}", "\\frac12"))
        self.assertTrue(math_equal("x^{2}", "x^2"))
        self.assertTrue(math_equal("\\sqrt{2}", "\\sqrt2"))
        self.assertTrue(math_equal("\\frac{\\pi}{2}", "\\frac\\pi2"))

    def test_boxed_evaluation_path(self):
        gt_cot, gt_ans = parse_ground_truth(
            {"solution": r"The answer is \boxed{2(x+1)}."}, "math"
        )
        pred, _ = run_execute(
            None, r"The answer is \boxed{2x+1}.", "cot", "math", execute=False
        )
        self.assertFalse(math_equal_process((0, pred, gt_ans)))

        pred, _ = run_execute(
            None, r"The answer is \boxed{2x+2}.", "cot", "math", execute=False
        )
        self.assertTrue(math_equal_process((0, pred, gt_ans)))


if __name__ == "__main__":
    unittest.main()
