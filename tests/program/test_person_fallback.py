"""The image's detection asks for persons by words of its own (MGBC 0031), behind a control that
is off by default: a caption names a person by a name the detector does not know (a character's
name, a role noun), and without the words the person was never in the graph."""

import json

import numpy as np
from PIL import Image

from kohakugbc.nodes import persons, regions, root
from kohakugbc.program.controls import DEFAULTS, complete
from kohakugbc.program.reference import run

IMAGE = {"key": "pic"}
ROOT = {"ids": [["", "image", None]], "box": None,
        "descs": [["Yukihana Lamy drinks sake.", "detail", [""]]],
        "children": [["lamy", "single", "lamy"], ["sake cup", "single", "sake cup"]],
        "persons": ["girl", "character"], "headcount": 1}
NAMED = [["lamy", "single", "lamy"], ["sake cup", "single", "sake cup"]]
ON = complete({"person_fallback": True})
OFF = complete({})


def px(left, top, right, bottom):
    return [left * 1000, top * 1000, right * 1000, bottom * 1000]


def raw_of(boxes: dict, texts: list) -> dict:
    """The detector's answer: every box of ``boxes`` under its text's index in ``texts``."""
    found = [(box, texts.index(text)) for text, more in boxes.items() for box in more]
    return {"boxes": [b for b, _ in found], "scores": [0.9] * len(found), "labels": [k for _, k in found]}


def found_of(raw: dict, texts: list, entities: list, controls: dict, root: dict = None) -> list:
    """The regions of one detection at the image, on a 1000 by 1000 picture."""
    request = {"key": "k", "texts": texts, "box": None}
    patch = np.zeros((1000, 1000, 3), dtype=np.uint8)
    return regions.detected(raw, patch, request, root or ROOT, entities, 1, controls)


def test_the_roots_name_the_words_persons_are_asked_by():
    tags = {"general": {"1girl": 1.0, "2boys": 1.0, "1other": 1.0, "solo": 1.0, "blush": 1.0}}
    assert root.persons_of(tags, 0.35, "character") == ["girl", "boy", "person", "character"]
    assert root.persons_of(None, 0.35, "person") == ["person"]
    assert root.persons_of({"general": {"no humans": 1.0, "1girl": 1.0}}, 0.35, "character") == []
    assert root.headcount_of(tags, 0.35) == 4  # a girl, two boys and one other
    assert root.headcount_of({"general": {"solo": 1.0, "6+girls": 0.9}}, 0.35) == 6
    assert root.headcount_of({"general": {"solo": 1.0}}, 0.35) == 1
    assert root.headcount_of({"general": {"multiple girls": 1.0}}, 0.35) is None
    assert root.headcount_of(None, 0.35) is None
    seeded = root.seeded_root({"key": "k"}, {"detail": "Lamy holds a sake cup."}, tags, "",
                              {"root": "text", "tag_threshold": 0.35, "max_top_level": 6,
                               "person_word": "character"})
    assert seeded["persons"] == ["girl", "boy", "person", "character"] and seeded["headcount"] == 4


def test_the_words_are_asked_only_at_the_image_and_only_when_on():
    at_image = regions.detect_request(IMAGE, ROOT, NAMED, 6, ON)
    assert at_image["texts"] == ["lamy", "sake cup", "girl", "character"]
    assert regions.detect_request(IMAGE, ROOT, NAMED, 6, OFF)["texts"] == ["lamy", "sake cup"]
    below = {**ROOT, "box": [0.1, 0.1, 0.9, 0.9]}
    assert regions.detect_request(IMAGE, below, NAMED, 4, ON)["texts"] == ["lamy", "sake cup"]
    named_girl = [*NAMED, ["girl", "single", "girl"]]
    assert regions.detect_request(IMAGE, ROOT, named_girl, 6, ON)["texts"] == [
        "lamy", "sake cup", "girl", "character"]  # a word that is a name already is asked once
    no_words = {k: v for k, v in ROOT.items() if k != "persons"}
    assert regions.detect_request(IMAGE, no_words, NAMED, 6, ON)["texts"] == ["lamy", "sake cup"]
    assert DEFAULTS["person_fallback"] is False and DEFAULTS["person_word"] == "character"


def test_a_later_round_does_not_ask_again_for_a_person_already_adopted():
    """The coverage round detects at the image again. By then a person the fallback found is one
    of the image's children; asked for again, its regions were numbered anew and took the first
    round's ids (MGBC 0041: eleven real photographs failed on ``character`` twice)."""
    tree = [["tree", "single", "tree"]]
    adopted = {**ROOT, "children": [*ROOT["children"], ["character", "entity", "character"]]}
    assert regions.detect_request(IMAGE, ROOT, tree, None, ON)["texts"] == ["tree", "girl", "character"]
    assert regions.detect_request(IMAGE, adopted, tree, None, ON)["texts"] == ["tree", "girl"]


def test_the_words_stand_for_the_persons_no_name_found():
    cup, girl = ["sake cup", "single", "sake cup"], ["girl", "single", "girl"]
    texts = ["sake cup", "girl", "character"]
    two = {**ROOT, "headcount": 2}
    # the tags say one person and no name found them: the word's best box is the one
    raw = raw_of({"sake cup": [px(0.7, 0.7, 0.8, 0.8)],
                  "character": [px(0.0, 0.0, 0.9, 0.9), px(0.92, 0.45, 1.0, 0.65)]}, texts)
    found = found_of(raw, texts, [cup], ON)
    assert [(r["id"], r["text"]) for r in found] == [("sake cup", "sake cup"), ("character", "character")]
    # the tags say two, or do not say: both stand, numbered from zero
    assert [r["id"] for r in found_of(raw, texts, [cup], ON, two)] == [
        "sake cup", "character_0", "character_1"]
    assert [r["id"] for r in found_of(raw, texts, [cup], ON, {**ROOT, "headcount": None})] == [
        "sake cup", "character_0", "character_1"]
    # a girl the detector found by that name is the one the tags said: the word's regions are
    # left out, the one that covers her and the one beside her alike
    raw = raw_of({"sake cup": [px(0.7, 0.7, 0.8, 0.8)], "girl": [px(0.0, 0.0, 0.9, 0.9)],
                  "character": [px(0.02, 0.02, 0.9, 0.88), px(0.92, 0.45, 1.0, 0.65)]}, texts)
    assert [r["id"] for r in found_of(raw, texts, [cup, girl], ON)] == ["sake cup", "girl"]
    # two by the tags: the one that covers her is left out, the one beside her stands
    assert [r["id"] for r in found_of(raw, texts, [cup, girl], ON, two)] == [
        "sake cup", "girl", "character"]
    # so is a region she holds
    raw = raw_of({"sake cup": [px(0.7, 0.7, 0.8, 0.8)], "girl": [px(0.0, 0.0, 0.9, 0.9)],
                  "character": [px(0.3, 0.3, 0.5, 0.5), px(0.92, 0.45, 1.0, 0.65)]}, texts)
    assert [r["id"] for r in found_of(raw, texts, [cup, girl], ON)] == ["sake cup", "girl"]
    # the same with the girl found by the earlier word, not by a name
    assert [r["id"] for r in found_of(raw, texts, [cup], ON)] == ["sake cup", "girl"]
    # a figurine the caption named is not found a second time by the word: its box is already an
    # entity's, person or not (MGBC 0064)
    figurine = ["snowman figurine", "single", "snowman figurine"]
    figurine_texts = ["snowman figurine", "character"]
    figurine_raw = raw_of({"snowman figurine": [px(0.8, 0.5, 0.87, 0.62)],
                           "character": [px(0.8, 0.5, 0.86, 0.62), px(0.92, 0.45, 1.0, 0.65)]},
                          figurine_texts)
    found = found_of(figurine_raw, figurine_texts, [figurine], ON)
    assert [(r["id"], r["text"]) for r in found] == [
        ("snowman figurine", "snowman figurine"), ("character", "character")]
    # off: the words are names like the others, each asked for as one object, nothing left out
    words_as_names = [cup, girl, ["character", "single", "character"]]
    plain = found_of(raw, texts, words_as_names, OFF)
    assert [r["id"] for r in plain] == ["sake cup", "girl", "character_0", "character_1"]


def test_the_found_persons_become_the_images_children():
    def region(text, k=None):
        return {"id": text if k is None else f"{text}_{k}", "text": text, "box": [0, 0, 1, 1, 0.9],
                "depth": 1, "leaf": None}

    two = [region("girl", 0), region("girl", 1), region("character")]
    out = regions.adopt_persons([ROOT], two, ON)
    assert out[0]["children"] == [
        *NAMED, ["girl", "entity", "girl"], ["character", "entity", "character"]]
    assert ROOT["children"] == NAMED  # the image's own record is not touched in place
    assert regions.adopt_persons([ROOT], [region("sake cup")], ON) == [ROOT]  # no word found it
    assert regions.adopt_persons([ROOT], two, OFF) == [ROOT]  # the control off: nothing is adopted
    named = {**ROOT, "children": [*NAMED, ["girl", "single", "girl"]]}
    out = regions.adopt_persons([named], two, ON)
    girls = [c for c in out[0]["children"] if c[0] == "girl"]
    assert girls == [["girl", "single", "girl"]]  # the image already names the girl


class Models:
    """The caption's own words for every request; a box for the cup and for a person the words
    find, none for the name ``lamy``."""

    REPLIES = {
        "seed_elements.json": '{"elements": [{"name": "Lamy", "multiplicity": "single"},'
                              ' {"name": "sake cup", "multiplicity": "single"}]}',
        "entity.json": '{"present": true, "detailed_caption": "A thing.", "features": []}',
        "relation.json": '{"relations": ["The [girl] holds the [sake cup]."]}',
    }
    BOXES = {"sake cup": [250, 250, 350, 350], "girl": [20, 20, 380, 380],
             "character": [20, 20, 380, 380]}

    def __init__(self):
        self.detected = []

    def chat(self, request):
        return self.REPLIES.get(request["schema"], "Nothing else is visible.")

    def detector(self, patch, request):
        self.detected.append(list(request["texts"]))
        asked = [t for t in request["texts"] if t in self.BOXES]
        return {"boxes": [self.BOXES[t] for t in asked], "scores": [0.9] * len(asked),
                "labels": [request["texts"].index(t) for t in asked]}

    def embedder(self, text):
        return np.zeros(4, dtype=np.float32)


def job(tmp_path, **controls):
    png = tmp_path / "pic.png"
    Image.new("RGB", (400, 400), "white").save(png)
    return {"image": {"path": str(png), "key": "pic"},
            "captions": {"detail": "Yukihana Lamy holds a sake cup."},
            "tags": {"general": {"1girl": 1.0}},
            "controls": {"root": "text", "min_nodes": 8, **controls}}


def test_a_person_no_name_found_is_in_the_graph_all_the_same(tmp_path):
    with_word, by_name = Models(), Models()
    out = run(job(tmp_path, person_fallback=True), with_word)
    by = {v["vertex_id"]: v for v in json.loads(out["graph"])["vertices"]}
    assert with_word.detected[0] == ["lamy", "sake cup", "girl", "character"]
    assert by["girl"]["label"] == "entity"
    assert [(e["source"], e["text"]) for e in by["girl"]["in_edges"]] == [
        ("", "girl"), ("[girl|sake cup]", "girl")]
    assert by["girl"]["descs"][0]["text"] == "A thing."
    assert "character" not in by  # the later word's box is the girl's
    plain = json.loads(run(job(tmp_path), by_name)["graph"])
    vertices = {v["vertex_id"] for v in plain["vertices"]}
    assert by_name.detected[0] == ["lamy", "sake cup"]
    assert "sake cup" in vertices and not {"girl", "character"} & vertices


def test_a_figurine_the_word_found_is_asked_and_left_out(tmp_path):
    """MGBC 0065: a region a fallback word found is asked on its crop, with its own description,
    whether a person is there. One that is not, by the reply and by the description alike, is
    out of the graph with its parts; the control off, a reply that says nothing, or a
    description naming a person keeps it."""
    plush, woman = "A plush toy resembling a sheep.", "A woman lying on her back."
    asked = []

    class Figurine(Models):
        REPLIES = {**Models.REPLIES, "person_check.json": '{"person": false}'}
        BOXES = {"sake cup": [250, 250, 350, 350], "character": [20, 20, 120, 120]}

        def __init__(self, caption):
            super().__init__()
            self.caption = caption

        def chat(self, request):
            if request["schema"] == "person_check.json":
                asked.append(json.loads(request["key"])["vertex"])
            if request["schema"] == "entity.json":
                return json.dumps(
                    {"present": True, "detailed_caption": self.caption, "features": []}
                )
            return super().chat(request)

    def vertices(models, **controls):
        out = run(job(tmp_path, person_fallback=True, **controls), models)
        return {v["vertex_id"] for v in json.loads(out["graph"])["vertices"]}

    kept = vertices(Figurine(plush), person_check=True)
    assert "character" not in kept and asked == ["character"]
    assert "character" in vertices(Figurine(plush))  # the control off
    # her description names a person: she stays whatever the reply says
    assert "character" in vertices(Figurine(woman), person_check=True)

    image = {**ROOT, "children": [*NAMED, ["character", "entity", "character"]]}
    toy = {"ids": [["character", "entity", "character"]], "box": [0.1, 0.1, 0.3, 0.4, 0.9],
           "word": True, "descs": [[plush, "detail", []]], "children": []}
    ears = {"ids": [["character_ears", "entity", "ears"]], "box": [0.1, 0.1, 0.15, 0.15, 0.8],
            "descs": [["Two floppy ears.", "detail", []]], "children": []}
    no = [{"vertex": "character", "person": False}]
    assert persons.prune_nonpersons([image, toy, ears], no) == [{**ROOT, "children": NAMED}]
    silent = [{"vertex": "character", "person": None}]
    assert persons.prune_nonpersons([image, toy, ears], silent) == [image, toy, ears]
    assert persons.NAMED.search("A cartoon character with a round head.") is None
    assert persons.NAMED.search("An anime-style girl with bangs.")


def test_inline_person_check_skips_parts_and_reclaims_node_budget(tmp_path):
    """MGBC 0066: person_check runs inside expand right after describing a fallback region, so
    a rejected plush toy never triggers child detection and never consumes max_nodes budget."""
    detected_boxes = []

    class BudgetModels(Models):
        REPLIES = {
            **Models.REPLIES,
            "seed_elements.json": (
                '{"elements": [{"name": "Lamy", "multiplicity": "single"},'
                ' {"name": "sake cup", "multiplicity": "single"}]}'
            ),
            "person_check.json": '{"person": false}',
        }
        # character is larger than sake cup so area_depth expands character FIRST
        BOXES = {"character": [10, 10, 310, 310], "sake cup": [300, 300, 390, 390]}

        def chat(self, request):
            if request["schema"] == "entity.json":
                ent = json.loads(request["key"])["entity"]
                if ent == "character":
                    return json.dumps({
                        "present": True,
                        "detailed_caption": "A plush toy with ears.",
                        "features": [{"name": "ears", "multiplicity": "multiple"}],
                    })
                return json.dumps({"present": True, "detailed_caption": "A white ceramic cup.", "features": []})
            return super().chat(request)

        def detector(self, patch, request):
            detected_boxes.append((request["box"], list(request["texts"])))
            return super().detector(patch, request)

    # max_nodes=2 allows root (1) + only 1 entity: character fails check, so sake cup gets the slot!
    out = run(job(tmp_path, person_fallback=True, person_check=True, max_nodes=2, min_nodes=2), BudgetModels())
    verts = {v["vertex_id"] for v in json.loads(out["graph"])["vertices"]}
    assert "character" not in verts and "sake cup" in verts
    # child detection for plush toy's "ears" never happened
    assert not any("ears" in texts for _, texts in detected_boxes)


def test_names_a_person_excludes_possessive_limbs_and_non_person_artifacts():
    """MGBC 0066: possessive body parts and logos/toys do not override person_check=false."""
    assert persons.names_a_person("A person is partially visible, wearing a dark sweater.")
    assert persons.names_a_person("A woman lying on her back, holding a plush toy.")
    assert persons.names_a_person("A young girl with long dark hair.")
    assert not persons.names_a_person("A person's lower leg is visible, covered in a sock.")
    assert not persons.names_a_person("A close-up view of a person's body, likely the torso.")
    assert not persons.names_a_person("A human hand and forearm are visible.")
    assert not persons.names_a_person("A section of a human limb, likely an arm or leg.")
    assert not persons.names_a_person("A stylized graphic logo featuring a dark silhouetted woman.")
    assert not persons.names_a_person("A plush toy of a girl sitting on a shelf.")


def test_fallback_dedups_against_given_boxes_and_marked_only_people():
    """MGBC 0066: fallback words skip boxes already held by given elements (e.g. text/logo),
    and people(marked_only=True) excludes UI chrome and unmarked substring matches."""
    given_root = {**ROOT, "given_boxes": [[0.1, 0.1, 0.3, 0.3, None]]}
    texts = ["sake cup", "character"]
    raw = raw_of(
        {"sake cup": [px(0.7, 0.7, 0.8, 0.8)],
         "character": [px(0.1, 0.1, 0.3, 0.3), px(0.4, 0.4, 0.6, 0.6)]},
        texts,
    )
    found = found_of(raw, texts, [["sake cup", "single", "sake cup"]], complete({"person_fallback": True, "person_check": True}), given_root)
    assert [(r["id"], r["box"][0]) for r in found] == [("sake cup", 0.7), ("character", 0.4)]
    # with person_check off (v1 frozen), given_boxes are not checked
    found_v1 = found_of(raw, texts, [["sake cup", "single", "sake cup"]], ON, given_root)
    assert [r["id"] for r in found_v1] == ["sake cup", "character"] and found_v1[1]["box"][0] == 0.1

    box = {"left": 0.1, "top": 0.1, "right": 0.3, "bottom": 0.3}
    graph = {
        "vertices": [
            {"vertex_id": "", "label": "image", "bbox": box, "in_edges": [], "out_edges": []},
            {"vertex_id": "woman", "label": "entity", "bbox": box, "person": True,
             "in_edges": [{"source": "", "text": "woman", "target": "woman"}]},
            {"vertex_id": "female torso silhouette", "label": "entity", "bbox": box,
             "in_edges": [{"source": "", "text": "female torso silhouette", "target": "female torso silhouette"}]},
            {"vertex_id": "notification: text box with Chinese characters", "label": "entity", "bbox": box,
             "in_edges": [{"source": "", "text": "notification: text box with Chinese characters",
                           "target": "notification: text box with Chinese characters"}]},
        ]
    }
    # UI element is excluded even without marked_only
    assert [p["vertex_id"] for p in persons.people(graph)] == ["woman", "female torso silhouette"]
    # marked_only trusts person=True and drops unmarked substring matches
    assert [p["vertex_id"] for p in persons.people(graph, marked_only=True)] == ["woman"]
