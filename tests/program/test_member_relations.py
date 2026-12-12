"""A composition's members are asked about each other (MGBC 0023), behind a control that is off by
default: the per-vertex pass asks a vertex's children, and a member's children are its own parts."""

from kohakugbc.nodes import relations
from kohakugbc.program.controls import DEFAULTS, complete


def composition(names, parts, boxes):
    return {"kind": "composition", "names": names, "parts": parts, "boxes": boxes}


def test_a_pair_of_members_gets_a_relation_question():
    q = composition([["two women", "composition", "two women"]],
                    [["two women_0", "entity", "woman 1"], ["two women_1", "entity", "woman 2"]],
                    [[0, 0, .5, 1, .9], [.5, 0, 1, 1, .9]])
    assert relations.member_relations([q]) == [
        {"kind": "relation", "vertex": "two women", "box": [0, 0, 1, 1, None],
         "entities": [["two women_0", "woman 1"], ["two women_1", "woman 2"]]}]


def test_one_member_is_not_a_pair():
    q = composition([["hat", "composition", "hat"]], [["hat_0", "entity", "hat 1"]],
                    [[0, 0, 1, 1, .9]])
    assert relations.member_relations([q]) == []


def test_the_question_is_off_unless_the_control_is_on():
    assert DEFAULTS["member_relations"] is False
    assert complete({"member_relations": True})["member_relations"] is True


def test_the_queries_a_set_of_members_pose_carry_the_pair(monkeypatch):
    def box(left, top, right, bottom):
        return {"left": left, "top": top, "right": right, "bottom": bottom, "confidence": 0.9}

    def graph():  # the node converts the boxes in place: one graph a call
        return {"vertices": [
            {"vertex_id": "", "label": "image", "bbox": box(0, 0, 1, 1),
             "out_edges": [{"source": "", "text": "girl", "target": "girl_0"},
                           {"source": "", "text": "girl", "target": "girl_1"}]},
            {"vertex_id": "girl_0", "label": "entity", "bbox": box(0, 0, .5, 1), "out_edges": []},
            {"vertex_id": "girl_1", "label": "entity", "bbox": box(.5, 0, 1, 1), "out_edges": []}]}

    monkeypatch.setattr(relations, "resolve", lambda *a, **k: graph())
    image = {"key": "pic", "path": "pic.png", "size": [100, 100]}

    plain = relations.relational_queries(image, [], complete({"relational": "relation"}))
    assert plain == []  # one text group: nothing to relate at the root
    pair = relations.relational_queries(
        image, [], complete({"relational": "relation", "member_relations": True}))
    assert pair == [{"kind": "relation", "vertex": "girl", "box": [0, 0, 1, 1, None],
                     "entities": [["girl_0", "girl 1"], ["girl_1", "girl 2"]]}]
