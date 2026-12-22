import unittest

from evaluate import evaluate


class EvaluationSummaryTest(unittest.TestCase):
    def test_summary_uses_first_generation_for_each_sample(self):
        samples = [
            {"type": "A", "answer": "#### 4", "pred": ["4", "5"]},
            {"type": "B", "answer": "#### 7", "pred": ["", "7"]},
        ]
        graded, summary = evaluate("gsm8k", "cot", samples=samples)
        self.assertEqual(summary["acc"], 50.0)
        self.assertEqual(summary["type_acc"], {"A": 100.0, "B": 0.0})
        self.assertEqual(summary["empty_samples"], 1)
        self.assertEqual([s["score"] for s in graded], [[True, False], [False, True]])
