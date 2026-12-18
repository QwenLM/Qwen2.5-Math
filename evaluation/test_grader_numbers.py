from grader import math_equal


def test_numeric_operands_reach_the_numeric_grader():
    assert math_equal(0, "0")
    assert math_equal(" 2.5 ", 2.5)
    assert math_equal(0.25, "25%")
    assert not math_equal(2.5, 3.5)
    assert not math_equal(None, "None")
