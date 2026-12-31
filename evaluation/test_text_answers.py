from grader import math_equal, math_equal_process
from parser import parse_ground_truth, run_execute, strip_string


def test_boxed_direction_is_the_answer():
    example = {"solution": r"She is facing $\boxed{\text{east}}$."}
    _, reference = parse_ground_truth(example, "math")
    assert reference == "east"

    for response, expected in [
        ("I do not know.", False),
        ("NaN", False),
        (r"The answer is \boxed{east}", True),
        (r"The answer is \boxed{\text{east}}", True),
        (r"The answer is \boxed{west}", False),
    ]:
        prediction, _ = run_execute(None, response, "cot", "math")
        assert math_equal_process((0, prediction, reference)) is expected


def test_blank_answers_do_not_match():
    assert not math_equal("", "")
    assert not math_equal(" ", "\t")
    assert not math_equal("", "5")
    assert not math_equal("5", "")
    assert math_equal("0", "0")


def test_text_units_after_values_are_still_removed():
    assert strip_string(r"5\text{ miles}") == "5"
    assert strip_string(r"5 \text{east}") == "5"
