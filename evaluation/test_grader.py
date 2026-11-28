"""Regression coverage for grouped numbers in math answer comparison."""

import unittest

from grader import math_equal, parse_digits


class GroupedNumberTests(unittest.TestCase):
    def test_comma_separated_answers_are_not_scalar_numbers(self):
        for prediction, reference in (("12", "1,2"), ("12", "1, 2"), ("1,2", "12")):
            with self.subTest(prediction=prediction, reference=reference):
                self.assertFalse(math_equal(prediction, reference))

    def test_well_formed_grouping_still_parses(self):
        for value, expected in (
            ("1,000", 1000.0),
            (" -12,345,678.5 ", -12345678.5),
            ("+1,234.5e2", 123450.0),
            ("1,200%", 12.0),
            (r"1,200\%", 12.0),
        ):
            with self.subTest(value=value):
                self.assertEqual(parse_digits(value), expected)
        self.assertTrue(math_equal("1000", "1,000"))

    def test_numbers_without_separators_are_unchanged(self):
        self.assertEqual(parse_digits("-12345.5"), -12345.5)
        self.assertEqual(parse_digits("25%"), 0.25)
        self.assertIsNone(parse_digits("one"))
