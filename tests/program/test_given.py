"""Elements given with their boxes before the graph is built: vertices of their own, never
detected, described or composed, not counted in the rounds' budget, related like the rest; and
the tags about writing land on the vertices that carry it."""

import json

import numpy as np
import pytest
from PIL import Image

from kohakugbc.nodes import boxes as bx
from kohakugbc.nodes import root, tags
from kohakugbc.program.reference import run

REPLIES = {
    "seed_elements.json": (
        '{"elements": [{"name": "girl", "multiplicity": "single"},'
        ' {"name": "boy", "multiplicity": "single"},'
        ' {"name": "speech bubbles", "multiplicity": "multiple"}]}'
    ),
    "entity.json": '{"present": true, "detailed_caption": "A person.", "features": []}',
    "relation.json": '{"relations": ["The [girl] is speaking in the [speech bubble]."]}',
}


class Models:
    """Fixed words for every request; one box of its own for each object the detector is
    asked for."""

    def __init__(self):
        self.asked, self.detected = [], []

    def chat(self, request):
        self.asked.append(request)
        return REPLIES.get(request["schema"], "Nothing else is visible.")

    def detector(self, patch, request):
        self.detected.append(list(request["texts"]))
        w, h = patch.shape[1], patch.shape[0]
        boxes = {
            "girl": [2, 2, w // 2 - 2, h // 2 - 2],
            "boy": [w // 2 + 2, 2, w - 2, h // 2 - 2],
            "speech bubbles": [2, h // 2 + 2, w - 2, h - 2],
        }
        found = [boxes[t] for t in request["texts"]]
        return {"boxes": found, "scores": [0.9] * len(found), "labels": list(range(len(found)))}

    def embedder(self, text):
        return np.zeros(4, dtype=np.float32)


def bubble(k, box):
    return {"text": "speech bubble", "box": box, "descs": [[f"bubble {k}", "detail", []]]}


def job(tmp_path, elements, **controls):
    png = tmp_path / "pic.png"
    Image.new("RGB", (400, 400), "white").save(png)
    return {
        "image": {"path": str(png), "key": "pic"},
        "captions": {"detail": "A girl and a boy speak in speech bubbles."},
        "controls": {"root": "text", "min_nodes": 8, **controls},
        "elements": elements,
    }


def sides(v):
    return [v["bbox"][s] for s in ("left", "top", "right", "bottom")]


def test_given_elements_are_vertices_of_their_own(tmp_path):
    models = Models()
    boxes = ([0.1, 0.1, 0.2, 0.2], [0.3, 0.1, 0.4, 0.2])
    out = run(job(tmp_path, [bubble(0, boxes[0]), bubble(1, boxes[1])]), models)
    by = {v["vertex_id"]: v for v in json.loads(out["graph"])["vertices"]}
    assert set(by) == {
        "",
        "girl",
        "boy",
        "speech bubble_0",
        "speech bubble_1",
        "[girl|speech bubble]",
    }
    for k, box in enumerate(boxes):
        v = by[f"speech bubble_{k}"]
        assert v["label"] == "entity" and sides(v) == box and v["out_edges"] == []
        assert [d["text"] for d in v["descs"]] == [f"bubble {k}"]
        # a child of the image, and of the relation that names it
        assert [(e["source"], e["text"]) for e in v["in_edges"]] == [
            ("", "speech bubble"),
            ("[girl|speech bubble]", "speech bubble"),
        ]
    named = [e["text"] for e in by[""]["out_edges"] if by[e["target"]]["label"] != "relation"]
    assert named == ["girl", "boy", "speech bubble", "speech bubble"]  # the relation's edges follow
    # never detected, described or composed
    assert models.detected == [["girl", "boy"]]
    assert not any(r["schema"] == "composition.json" for r in models.asked)
    assert sum(r["schema"] == "entity.json" for r in models.asked) == 2
    # not counted towards the minimum: the coverage round still runs below it
    assert any(r["schema"] is None for r in models.asked)
    # related like any other child of the image: one relation vertex, over both bubbles
    rel = by["[girl|speech bubble]"]
    assert [d["text"] for d in rel["descs"]] == ["The girl is speaking in the speech bubble."]
    assert sorted(e["target"] for e in rel["out_edges"]) == [
        "girl",
        "speech bubble_0",
        "speech bubble_1",
    ]


def test_given_elements_stand_for_the_roots_own_of_that_name(tmp_path):
    plain, given = Models(), Models()
    run(job(tmp_path, None), plain)
    run(job(tmp_path, [bubble(0, [0.1, 0.1, 0.2, 0.2])]), given)
    assert plain.detected == [["girl", "boy", "speech bubbles"]]
    assert given.detected == [["girl", "boy"]]


def test_given_records():
    sign = {"text": "sign", "box": [0, 0, 0.5, 0.1], "descs": [["a sign", "detail", []]]}
    one = root.given_records([bubble(0, [0.5, 0.5, 0.6, 0.9]), sign])
    assert [r["ids"] for r in one] == [
        [["speech bubble", "entity", "speech bubble"]],
        [["sign", "entity", "sign"]],
    ]
    assert one[0]["box"] == [0.5, 0.5, 0.6, 0.9, None] and all(r["given"] for r in one)
    assert root.given_records(None) == []
    for bad in (
        [bubble(0, [0.3, 0, 0.1, 1])],  # right of left
        [{"text": "sign", "box": [0, 0, 1, 1], "descs": []}],  # nothing said of it
        [  # no such label
            {"text": "sign", "box": [0, 0, 1, 1], "descs": [["a sign", "transcript", []]]}
        ],
    ):
        with pytest.raises(ValueError):
            root.given_records(bad)


def test_tags_about_writing_are_attributes_of_what_carries_it():
    writing = ("english_text", "speech_bubble", "signature", "watermark")
    assert [tags.scope(t, "general") for t in writing] == ["attribute"] * 4
    assert tags.scope("text_focus", "general") == "image"
    assert tags.scope("1girl", "general") == "image"
    edge = {"source": "", "text": "speech bubble", "target": "speech bubble_0"}
    full = (0.0, 0.0, 1.0, 1.0, None)
    names = ("left", "top", "right", "bottom", "confidence")
    graph = {
        "vertices": [
            {
                "vertex_id": "",
                "label": "image",
                "bbox": dict(zip(names, full)),
                "descs": [],
                "in_edges": [],
                "out_edges": [edge],
            },
            {
                "vertex_id": "speech bubble_0",
                "label": "entity",
                "bbox": dict(zip(names, (0.1, 0.1, 0.3, 0.2, None))),
                "descs": [{"text": "bubble", "label": "detail"}],
                "in_edges": [edge],
                "out_edges": [],
            },
        ]
    }
    image = {"speech_bubble": 0.8, "english_text": 0.7, "solo": 0.9}
    crop = {"speech_bubble": 0.95, "english_text": 0.9, "solo": 0.6}
    controls = {"tag_source": "tagger", "tag_placement": "top", "tag_region_scale": 1.0}
    top = {
        "image": image,
        "categories": {},
        "thresholds": {},
        "regions": {},
        "crops": {"speech bubble_0": crop},
    }
    assert tags.place_top(graph, top, [], controls) == {
        "": image,
        "speech bubble_0": {"speech_bubble": 0.95, "english_text": 0.9},
    }
    moved = {
        "image": {"speech_bubble": 0.8, "solo": 0.9},
        "categories": {},
        "thresholds": {"speech_bubble": 0.3},
        "regions": {"speech bubble_0": {"speech_bubble": 0.9, "solo": 0.9}},
    }
    placed = tags.place(
        graph, moved, [], {**controls, "tag_placement": "place", "tag_region_margin": 1.0}
    )
    assert placed == {"": {"solo": 0.9}, "speech bubble_0": {"speech_bubble": 0.9}}


def test_an_extra_element_stands_only_where_nothing_detected_is_the_same_box(tmp_path):
    """MGBC 0059: interface writing is extra; where an entity already names the box, the entity
    stands and the extra is gone from the graph and from the image's children."""
    same, apart = [0.01, 0.01, 0.49, 0.49], [0.5, 0.0, 0.9, 0.04]
    elements = [{**bubble(0, same), "extra": True}, {**bubble(1, apart), "extra": True}, bubble(2, same)]
    out = run(job(tmp_path, elements), Models())
    by = {v["vertex_id"]: v for v in json.loads(out["graph"])["vertices"]}
    assert "speech bubble_0" not in by and "speech bubble_1" in by and "speech bubble_2" in by
    named = [e["text"] for e in by[""]["out_edges"] if by[e["target"]]["label"] != "relation"]
    assert named == ["girl", "boy", "speech bubble", "speech bubble"]
    assert bx.same_box([0, 0, 1, 1], [0.1, 0.1, 1.0, 1.0]) and not bx.same_box(
        [0, 0, 1, 0.1], [0, 0, 1, 1]
    )


def test_a_dropped_extra_takes_no_text_vertex_of_the_same_name_with_it():
    """A picture's text ``logo`` and an interface element the model also called ``logo``: the
    element goes where an entity has its box, the text stays, so does the image's edge to it."""
    entity = {"ids": [["sign", "entity", "sign"]], "box": [0.5, 0.5, 0.9, 0.6, None]}
    text = {"ids": [["logo", "text", "logo"]], "box": [0.55, 0.52, 0.6, 0.58, None]}
    extra = {"ids": [["logo", "entity", "logo"]], "box": [0.5, 0.5, 0.9, 0.6, None], "given": True, "extra": True}
    out = root.prune_extras([{"ids": [["", "image", ""]], "children": [("sign", "entity"), ("logo", "text")]}, text, entity, extra])
    assert [r["ids"][0][0] for r in out[1:]] == ["logo", "sign"] and out[0]["children"] == [("sign", "entity"), ("logo", "text")]


def test_extra_is_pruned_against_non_extra_text_vertex_on_same_box():
    """MGBC 0066: a UI extra element sharing same_box with a non-extra given text vertex is
    dropped so the text vertex (with exact transcript) stands alone."""
    text = {"ids": [["interface text_0", "entity", "interface text"]], "box": [0.1, 0.01, 0.2, 0.05, None], "given": True}
    ui = {"ids": [["interface element: time", "entity", "interface element: time"]],
          "box": [0.1, 0.01, 0.2, 0.05, None], "given": True, "extra": True}
    root_rec = {"ids": [["", "image", ""]], "children": [
        ["interface text_0", "entity", "interface text"],
        ["interface element: time", "entity", "interface element: time"],
    ]}
    out = root.prune_extras([root_rec, text, ui], {"same_box_merge": True})
    assert [r["ids"][0][0] for r in out[1:]] == ["interface text_0"]
    assert out[0]["children"] == [["interface text_0", "entity", "interface text"]]
    # off (v1 frozen): extra is not pruned against another given record
    out_v1 = root.prune_extras([root_rec, text, ui], {"same_box_merge": False})
    assert [r["ids"][0][0] for r in out_v1[1:]] == ["interface text_0", "interface element: time"]


def test_skip_extra_relations_excludes_ui_from_scene_relations(tmp_path):
    """MGBC 0066: with skip_extra_relations, extra UI vertices stay in the graph but do not
    participate in scene relation queries; off keeps PoC behavior."""
    ui_a = {"text": "icon button: Pause", "box": [0.8, 0.85, 0.88, 0.92],
            "descs": [["An on-screen icon button: Pause.", "detail", []]], "extra": True}
    ui_b = {"text": "icon button: Close", "box": [0.9, 0.02, 0.98, 0.08],
            "descs": [["An on-screen icon button: Close.", "detail", []]], "extra": True}

    rel_asked = []

    class RelSpy(Models):
        def chat(self, request):
            if request["schema"] == "relation.json":
                rel_asked.append(json.loads(request["key"])["entities"])
            return super().chat(request)

    out_skip = run(job(tmp_path, [ui_a, ui_b], skip_extra_relations=True), RelSpy())
    by_skip = {v["vertex_id"]: v for v in json.loads(out_skip["graph"])["vertices"]}
    assert "icon button: Pause" in by_skip and "icon button: Close" in by_skip
    assert all("icon button: Pause" not in [e[0] for e in ents] for ents in rel_asked)

    rel_asked.clear()
    run(job(tmp_path, [ui_a, ui_b], skip_extra_relations=False), RelSpy())
    assert any("icon button: Pause" in [e[0] for e in ents] for ents in rel_asked)


def test_same_box_merge_dedups_cross_depth_clones_given_and_state_adjectives():
    """MGBC 0066: same_box_merge merges equal-singular cross-depth regions on same_box without
    embeddings, seeds non-extra given into seen, and filters state-adjective sub-features."""
    from kohakugbc.nodes import regions
    from kohakugbc.program.controls import complete

    on, off = complete({"same_box_merge": True}), complete({"same_box_merge": False})
    # Cross-depth same-noun clone at IoU ~0.68 (below 0.85 overlap_threshold)
    first = {"vertex": "christmas trees_0", "box": [0.1, 0.1, 0.5, 0.6, 0.9],
             "texts": ["christmas trees"], "vecs": [None]}
    clone = {"id": "storefront_christmas trees_0", "text": "christmas trees",
             "box": [0.12, 0.12, 0.48, 0.52, 0.93]}
    other = {"id": "storefront_door", "text": "door", "box": [0.12, 0.12, 0.48, 0.52, 0.9]}

    assert regions.embed_needs([first], clone, on) == []
    _, is_new, target = regions.register([first], clone, [], [], on)
    assert not is_new and target == "christmas trees_0"
    # Different noun at same IoU 0.68 does NOT merge
    _, is_new_other, target_other = regions.register([first], other, [], [], on)
    assert is_new_other and target_other is None
    # Off: PoC rule does not merge below 0.85
    _, is_new_off, _ = regions.register([first], clone, [], [], off)
    assert is_new_off

    # Non-extra given seeded into seen; extra UI is not
    given = root.given_records([
        {"text": "sign", "box": [0.1, 0.1, 0.4, 0.3], "descs": [["A sign.", "detail", []]]},
        {"text": "icon button: X", "box": [0.8, 0.0, 0.9, 0.1], "descs": [["Close.", "detail", []]], "extra": True},
    ])
    seeded = regions.init_seen(given, on)
    assert [e["vertex"] for e in seeded] == ["sign"]
    assert regions.init_seen(given, off) == []

    # State-adjective leaf features filtered when same_box_merge is on
    rec = {"children": [
        ["woman_nude", "single", "nude"],
        ["woman_shirtless", "single", "shirtless"],
        ["woman_hat", "single", "hat"],
    ]}
    reg = {"depth": 1}
    ents_on, _, _, _ = regions.parts(rec, reg, on)
    ents_off, _, _, _ = regions.parts(rec, reg, off)
    assert [e[2] for e in ents_on] == ["hat"]
    assert [e[2] for e in ents_off] == ["nude", "shirtless", "hat"]
