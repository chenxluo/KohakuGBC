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
