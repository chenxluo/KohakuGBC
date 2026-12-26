"""Detection selection: the PoC's rule, and what MGBC 0064 adds behind ``keep_best_box``."""

import pytest

from kohakugbc.nodes.specs import detect as det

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
    # a set is the PoC's rule still: a region holding its members is not one of them
    trees, scores = [[0, 0, 1000, 1000], [50, 50, 250, 250], [600, 600, 800, 800]], [0.9, 0.8, 0.7]
    kept = det.select(trees, scores, 1000, 1000, False, None, 6, keep_best_box=True)
    assert kept == [relative(trees[1], 0.8, (1000, 1000)), relative(trees[2], 0.7, (1000, 1000))]
