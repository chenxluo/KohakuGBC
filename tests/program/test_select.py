"""Detection selection: the PoC's rule, and what MGBC 0064 adds behind ``keep_best_box``."""

import pytest

from kohakugbc.nodes import rounds
from kohakugbc.nodes.specs import detect as det
from kohakugbc.nodes.text import detectable
from kohakugbc.program.controls import complete

# a night selfie, 1260 by 2736: the woman filling the picture is the detector's best box, a
# person at the edge of the picture a smaller one inside it
SIZE = 1260, 2736
WOMAN = [0.0, 534.0, 1053.0, 2084.0]
INSIDE = [0.0, 839.0, 81.0, 1106.0]


def relative(box, score, size=SIZE):
    width, height = size
    return pytest.approx(
        [box[0] / width, box[1] / height, box[2] / width, box[3] / height, score]
    )

def test_a_single_object_keeps_its_best_box_though_it_holds_another():
    scores = [0.974, 0.499]
    # the PoC's rule: the best box holds the other, so it goes, and the one inside it stands
    kept = det.select([WOMAN, INSIDE], scores, *SIZE, True, None, 6)
    assert kept == [relative(INSIDE, 0.499)]
    assert det.select([WOMAN, INSIDE], scores, *SIZE, True, None, 6, keep_best_box=True) == [
        relative(WOMAN, 0.974)
    ]
    # a set with >=2 credible members keeps the members and drops the group container
    trees, scores = [[0, 0, 1000, 1000], [50, 50, 250, 250], [600, 600, 800, 800]], [0.9, 0.8, 0.7]
    kept = det.select(trees, scores, 1000, 1000, False, None, 6, keep_best_box=True)
    assert kept == [relative(trees[1], 0.8, (1000, 1000)), relative(trees[2], 0.7, (1000, 1000))]


def test_multiple_keep_best_box_keeps_outer_over_weak_fragments_and_drops_true_groups():
    """MGBC 0066: in multiple mode with keep_best_box, a box is dropped as a container only when
    it holds a higher/equal inner box or >=2 credible inner boxes; surviving boxes drop weaker
    fragments inside them."""
    s = (1000, 1000)
    outer = [100, 100, 900, 900]
    frag1 = [150, 150, 350, 350]
    frag2 = [500, 500, 700, 700]
    # 1 weaker inner fragment: keep outer, drop fragment (PoC dropped outer!)
    assert det.select([outer, frag1], [0.71, 0.13], *s, False, None, 6, keep_best_box=False) == [
        relative(frag1, 0.13, s)
    ]
    assert det.select([outer, frag1], [0.71, 0.13], *s, False, None, 6, keep_best_box=True) == [
        relative(outer, 0.71, s)
    ]
    # 1 stronger inner box (e.g. tight stockings 0.72 inside whole-body 0.15): drop outer, keep inner
    assert det.select([outer, frag1], [0.15, 0.72], *s, False, None, 6, keep_best_box=True) == [
        relative(frag1, 0.72, s)
    ]
    # >=2 weak fragments inside a high-score box (e.g. hands inside cosplayer 0.80): keep outer
    assert det.select(
        [outer, frag1, frag2], [0.80, 0.14, 0.22], *s, False, None, 6, keep_best_box=True
    ) == [relative(outer, 0.80, s)]
    # nested: group 0.90 holds two credible members (0.70, 0.60), and 0.70 holds a 0.15 sliver
    group = [0, 0, 1000, 1000]
    m1 = [50, 50, 450, 450]
    sliver = [100, 100, 220, 220]
    m2 = [550, 550, 950, 950]
    kept = det.select(
        [group, m1, m2, sliver], [0.90, 0.70, 0.60, 0.15], *s, False, None, 6, keep_best_box=True
    )
    assert kept == [relative(m1, 0.70, s), relative(m2, 0.60, s)]


def test_pre_nms_drops_two_and_three_person_group_containers():
    """High-IoU group containers (0.45-0.60 with each member) must be dropped before NMS so
    overlapping individuals are preserved at nms_iou=0.45."""
    s = (1000, 1000)
    group2 = [100, 100, 900, 900]
    p1 = [100, 100, 520, 900]  # IoU ~0.525 with group2
    p2 = [480, 100, 900, 900]  # IoU ~0.525 with group2; small overlap with p1
    kept_pre = det.select(
        [group2, p1, p2], [0.92, 0.85, 0.80], *s, False, None, 6, nms_iou=0.45, keep_best_box=True
    )
    assert kept_pre == [relative(p1, 0.85, s), relative(p2, 0.80, s)]

    # 3-person group container
    group3 = [50, 100, 950, 900]
    a, b, c = [50, 100, 380, 900], [335, 100, 665, 900], [620, 100, 950, 900]
    kept3 = det.select(
        [group3, a, b, c],
        [0.95, 0.82, 0.79, 0.75],
        *s,
        False,
        None,
        6,
        nms_iou=0.45,
        keep_best_box=True,
    )
    assert kept3 == [relative(a, 0.82, s), relative(b, 0.79, s), relative(c, 0.75, s)]

    # Weak fragments inside a single high-confidence box are NOT dropped by pre-NMS
    frag1 = [150, 150, 350, 350]
    frag2 = [500, 500, 700, 700]
    assert det.select(
        [group2, frag1, frag2],
        [0.90, 0.15, 0.20],
        *s,
        False,
        None,
        6,
        nms_iou=0.45,
        keep_best_box=True,
    ) == [relative(group2, 0.90, s)]


def test_side_by_side_pair_survives_nms_045():
    s = (1000, 1000)
    # Two boxes with IoU = (180*800) / (500*800 + 500*800 - 180*800) = 144/656 ≈ 0.220
    left = [100, 100, 600, 900]
    right = [420, 100, 920, 900]
    assert len(det.select([left, right], [0.726, 0.700], *s, False, None, 6, nms_iou=0.2)) == 1
    assert det.select([left, right], [0.726, 0.700], *s, False, None, 6, nms_iou=0.45) == [
        relative(left, 0.726, s),
        relative(right, 0.700, s),
    ]


def test_children_caps_non_person_instances_only():
    boxes = [[i * 150, 100, i * 150 + 120, 400] for i in range(5)]
    scores = [0.9 - i * 0.05 for i in range(5)]
    raw = {
        "boxes": boxes + boxes + boxes,
        "scores": scores + scores + scores,
        "labels": [0] * 5 + [1] * 5 + [2] * 5,
    }
    entities = [
        ["chair", "multiple", "chair"],
        ["woman", "multiple", "woman"],
        ["cosplayer", "multiple", "cosplayer"],
    ]
    controls = complete({"max_instances_per_text": 6, "max_instances_non_person": 3})
    out = det.children(
        raw,
        [1000, 1000],
        {},
        entities,
        None,
        controls,
        person_texts={"cosplayer"},
    )
    by_text: dict[str, int] = {}
    for r in out:
        by_text[r["text"]] = by_text.get(r["text"], 0) + 1
    assert by_text == {"chair": 3, "woman": 5, "cosplayer": 5}


def test_detectable_allow_top():
    assert not detectable("top")
    assert detectable("top", allow_top=True)
    assert detectable("Top", allow_top=True)
    for pos in ("left", "right", "bottom", "front", "back", "side"):
        assert not detectable(pos, allow_top=True)


def test_rounds_order_person_first():
    controls = complete({"priority": "person_first"})
    regions = [
        {"box": [0.0, 0.0, 0.8, 0.8], "depth": 1, "order": 0, "text": "mirror"},
        {"box": [0.1, 0.1, 0.3, 0.4], "depth": 1, "order": 1, "text": "woman"},
        {"box": [0.2, 0.2, 0.3, 0.3], "depth": 1, "order": 2, "text": "cosplayer", "person": True},
        {"box": [0.2, 0.2, 0.25, 0.25], "depth": 1, "order": 3, "text": "skirt", "from_person": True},
        {"box": [0.0, 0.0, 0.9, 0.9], "depth": 2, "order": 4, "text": "woman"},
    ]
    ordered = sorted(regions, key=lambda r: rounds._order(r, controls))
    assert [r["text"] for r in ordered] == ["woman", "cosplayer", "skirt", "mirror", "woman"]


def test_detected_propagates_from_person_flag():
    import numpy as np
    from kohakugbc.nodes.regions import detected

    patch = np.zeros((1000, 1000, 3), dtype=np.uint8)
    raw = {"boxes": [[100, 100, 400, 400]], "scores": [0.9], "labels": [0]}
    req = {"texts": ["shirt"]}
    ents = [["shirt", "single", "shirt"]]
    controls = complete({})

    person_parent = {"ids": [["p0", "entity", "woman"]], "box": [0.0, 0.0, 1.0, 1.0]}
    out_p = detected(raw, patch, req, person_parent, ents, 2, controls)
    assert out_p[0].get("from_person") is True

    obj_parent = {"ids": [["t0", "entity", "table"]], "box": [0.0, 0.0, 1.0, 1.0]}
    out_o = detected(raw, patch, req, obj_parent, ents, 2, controls)
    assert "from_person" not in out_o[0]
