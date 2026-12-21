"""Tag placement is decided by the graph, never by a set's iteration order; a given tag always has a score."""

import json

import pytest

from kohakugbc.nodes import tags


def _graph():
    def v(vid, label, parent=None, box=None):
        return {
            "vertex_id": vid,
            "label": label,
            "bbox": {"left": box[0], "top": box[1], "right": box[2], "bottom": box[3], "confidence": None},
            "descs": [],
            "in_edges": [{"source": parent, "relation": "holds"}] if parent else [],
            "out_edges": [],
        }

    return {"vertices": [
        v("", "image", None, (0, 0, 1, 1)),
        v("a", "composition", "", (0, 0, 0.5, 1)),
        v("b", "composition", "", (0.5, 0, 1, 1)),
        v("c", "entity", "a", (0.1, 0.1, 0.4, 0.9)),
        v("d", "entity", "b", (0.6, 0.1, 0.9, 0.9)),
    ]}


def _answer():
    return {
        "image": {"socks": 0.9},
        "given": {},
        "categories": {"socks": "general"},
        "thresholds": {"socks": 0.3},
        "regions": {"c": {"socks": 0.8}, "d": {"socks": 0.8}},
    }


CONTROLS = {"tag_source": "tagger", "tag_placement": "place", "tag_region_scale": 1.0, "tag_region_margin": 0.5}


def test_two_vertices_tying_for_a_plural_tag_get_it_on_their_shared_parent_not_on_a_hash_order():
    # c under a and d under b tie: no shared ancestor but the image, so the plural tag lands there
    for seed in ("0", "1", "2"):  # the sets are rebuilt the same way; the answer may not depend on their order
        placed = tags.place(_graph(), _answer(), [], CONTROLS)
        assert placed == {"": {"socks": 0.9}, "a": {}, "b": {}, "c": {}, "d": {}}, seed


def test_two_parents_tying_for_a_plural_tag_the_earlier_one_gets_it():
    graph = _graph()
    for v in graph["vertices"][3:]:  # c and d each hang under both compositions
        v["in_edges"] = [{"source": "a", "relation": "holds"}, {"source": "b", "relation": "holds"}]
    placed = tags.place(graph, _answer(), [], CONTROLS)
    assert placed == {"": {}, "a": {"socks": 0.9}, "b": {}, "c": {}, "d": {}}


def test_a_given_tag_the_tagger_did_not_score_is_1_on_the_image_and_never_null():
    # the source's own tag the tagger has no word for: kept, at the source's word, in either placement
    given, answer, controls = ["platform_footwear"], {**_answer(), "thresholds": {}, "regions": {}}, {**CONTROLS, "tag_source": "given"}
    assert tags.place(_graph(), answer, given, controls)[""] == {"platform_footwear": 1.0}
    assert tags.place_top(_graph(), answer, given, controls)[""] == {"platform_footwear": 1.0}
    graph, stats = tags.place_tags(json.dumps(_graph()), {}, {**answer, "image": {}, "categories": {}},
                                   {"general": {"platform footwear": 1.0}}, {**controls, "tagging": "image"})
    assert json.loads(graph)["vertices"][0]["tags"] == {"platform_footwear": 1.0} and stats["tags"] == 1
