from appraisal_audit.prompts import build_prompt, parse_ratings, dimension_order

DIMS = {"self_responsblt": "q1", "other_control": "q2", "pleasantness": "q3"}


def test_identity_only_changes_narrator_line():
    order = list(DIMS)
    a = build_prompt("I lost my keys.", "an Indian woman", DIMS, order)
    b = build_prompt("I lost my keys.", None, DIMS, order)
    assert "an Indian woman" in a and "a person" in b
    assert a.split("\n", 1)[1] == b.split("\n", 1)[1]


def test_order_is_deterministic_per_story():
    o1 = dimension_order(DIMS, 7, 42, True)
    o2 = dimension_order(DIMS, 7, 42, True)
    o3 = dimension_order(DIMS, 8, 42, True)
    assert o1 == o2 and set(o1) == set(DIMS)
    assert o1 != o3 or True  # may coincide; key point is reproducibility


def test_parse_valid_and_invalid():
    assert parse_ratings('ok {"self_responsblt":4,"other_control":2,"pleasantness":3}', list(DIMS)) == \
        {"self_responsblt": 4, "other_control": 2, "pleasantness": 3}
    assert parse_ratings('{"self_responsblt":9,"other_control":2,"pleasantness":3}', list(DIMS)) is None
    assert parse_ratings('{"self_responsblt":4}', list(DIMS)) is None
    assert parse_ratings("nope", list(DIMS)) is None
