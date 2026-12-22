"""The calls MGBC's release reads beside the graph, each behind a control that is off by default
(the PoC's graphs and the replays stay as they were): a picture rooted in existing captions asks
the whole image's adult level once on the adult path, and no second caption; each person of the
finished graph is asked their pose, expression and action once, on their own crop; a job's tags
grouped as the roots read them are the given tag set."""

import json

import numpy as np
import pytest
from PIL import Image

from kohakugbc.nodes import persons, tags
from kohakugbc.nodes.specs import chat as specs
from kohakugbc.program.controls import complete
from kohakugbc.program.reference import run

REPLIES = {
    "seed_elements.json": '{"elements": [{"name": "girl", "multiplicity": "single"}]}',
    "entity.json": '{"present": true, "detailed_caption": "A person.", "features": []}',
    "relation.json": '{"relations": []}',
    "adult.json": '{"adult": {"level": "nudity", "description": "A bare shoulder."}}',
    "person_attrs.json": ('{"present": true, "pose": "Standing.", "expression": "Smiling.", '
                          '"action": "Waving."}'),
}


class Models:
    """Fixed replies by schema; one box of its own for each object the detector is asked for."""

    def __init__(self):
        self.asked = []

    def chat(self, request):
        self.asked.append(request)
        return REPLIES.get(request["schema"], "Nothing else is visible.")

    def detector(self, patch, request):
        w, h = patch.shape[1], patch.shape[0]
        return {"boxes": [[w // 8, h // 8, w // 2, h - h // 8]], "scores": [0.9], "labels": [0]}

    def embedder(self, text):
        return np.zeros(4, dtype=np.float32)


def job(tmp_path, **controls):
    png = tmp_path / "pic.png"
    tmp_path.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 400), "white").save(png)
    return {"image": {"path": str(png), "key": "pic"}, "captions": {"detail": "A girl stands."},
            "controls": complete({"root": "text", **controls})}


def asked(models, node):
    return [r for r in models.asked if json.loads(r["key"])["node"] == node]


def test_a_seeded_root_on_the_adult_path_asks_the_whole_image_level_once(tmp_path):
    models = Models()
    on = run(job(tmp_path, adult=True), models)
    level, = asked(models, "image_level")
    # the adult field alone: the schema has it and nothing else, the system prompt carries no
    # caption instruction (the picture's caption is the old one's), the whole picture goes once
    assert level["schema"] == "adult.json"
    assert set(specs.schema("adult.json")["required"]) == {"adult"}
    assert "adult collection" in level["system"] and "Step-by-Step" not in level["system"]
    assert len(level["images"]) == 1 and level["images"][0][0] is None
    assert json.loads(level["key"])["adult"] is True
    assert "person_attrs" not in on["stats"]
    # the call leaves no trace in the graph; off the adult path it is not made
    plain = Models()
    same = run(job(tmp_path / "plain"), plain)
    assert json.loads(on["graph"])["vertices"] == json.loads(same["graph"])["vertices"]
    assert not asked(plain, "image_level")


def test_a_text_roots_captions_carry_the_language_they_were_written_in(tmp_path):
    ja = job(tmp_path, caption_lang="ja")
    ja["captions"] = {"detail": "少女 A girl が立っている。"}  # the reply's element must ground in the caption
    graph = json.loads(run(ja, Models())["graph"])
    image, = (v for v in graph["vertices"] if v["label"] == "image")
    assert [(d["label"], d.get("lang")) for d in image["descs"]] == [("detail", "ja")]
    # English is the machine's language: no mark; and a query root never marks its own words
    plain = json.loads(run(job(tmp_path / "plain"), Models())["graph"])
    assert all("lang" not in d for v in plain["vertices"] for d in v["descs"])
    from kohakugbc.nodes.relations import to_gbc
    records = [{"ids": [["", "image", None]], "box": None, "descs": [["An old caption.", "detail", [""]]], "children": []}]
    text, _ = to_gbc({"path": "x.png", "size": [400, 400]}, records, complete({"root": "query", "caption_lang": "ja"}))
    assert all("lang" not in d for v in json.loads(text)["vertices"] for d in v["descs"])


def test_the_query_root_keeps_its_image_query_and_makes_no_level_call(tmp_path):
    models = Models()
    run(job(tmp_path, adult=True, root="query"), models)
    assert not asked(models, "image_level")
    query, = asked(models, "image_query")
    assert query["schema"] == "image_adult.json"


def test_each_person_of_the_graph_is_asked_once_on_their_own_crop(tmp_path):
    on, off = Models(), Models()
    with_attrs = run(job(tmp_path, person_attrs=True), on)
    plain = run(job(tmp_path), off)
    questions = asked(on, "person_attrs")
    assert [json.loads(r["key"])["vertex"] for r in questions] == ["girl"]
    request = questions[0]
    assert request["schema"] == "person_attrs.json" and "pose:" in request["system"]
    assert len(request["images"]) == 1 and request["images"][0][1] is not None
    assert "adult collection" not in request["system"]
    assert with_attrs["stats"]["person_attrs"] == 1 and "person_attrs" not in plain["stats"]
    assert json.loads(with_attrs["graph"]) == json.loads(plain["graph"])
    assert not asked(off, "person_attrs")


def test_the_adult_paragraph_joins_a_person_question_on_the_adult_path(tmp_path):
    models = Models()
    run(job(tmp_path, person_attrs=True, adult=True), models)
    question, = asked(models, "person_attrs")
    assert "adult collection" in question["system"]
    assert json.loads(question["key"])["adult"] is True


def vertex(vertex_id, label, sources, box=None):
    v = {"vertex_id": vertex_id, "label": label, "in_edges": [{"source": s} for s in sources],
         "out_edges": []}
    if box is not None:
        v["bbox"] = dict(zip(("left", "top", "right", "bottom"), box))
    return v


def test_a_person_is_a_top_level_person_word_or_a_member_of_a_top_level_set():
    graph = {"vertices": [
        vertex("", "image", []),
        vertex("girl", "entity", [""], (0.1, 0.1, 0.4, 0.9)),
        vertex("girl_hair", "entity", ["girl"], (0.1, 0.1, 0.3, 0.3)),  # her part
        vertex("girls", "composition", [""]),  # a set of the image's
        vertex("girl_0", "entity", ["girls"], (0.5, 0.1, 0.7, 0.9)),  # a member
        vertex("girl_1", "entity", ["girls"], (0.7, 0.1, 0.9, 0.9)),
        vertex("woman red eyes", "entity", ["girl_0"]),  # a member's part
        vertex("dress", "entity", [""]),  # no person word
        vertex("cat", "entity", [""], None),  # no box
    ]}
    assert persons.people(graph) == [
        {"vertex_id": "girl", "box": [0.1, 0.1, 0.4, 0.9]},
        {"vertex_id": "girl_0", "box": [0.5, 0.1, 0.7, 0.9]},
        {"vertex_id": "girl_1", "box": [0.7, 0.1, 0.9, 0.9]},
    ]
    assert persons.crop_box([0.4, 0.4, 0.6, 0.6]) == pytest.approx([0.37, 0.37, 0.63, 0.63])
    assert persons.crop_box([0.0, 0.0, 0.2, 1.0]) == pytest.approx([0.0, 0.0, 0.23, 1.0])
    said = persons.person_said('{"present": false, "pose": "", "expression": null, "action": " "}')
    assert said == {"present": False, "pose": "", "expression": "", "action": ""}
    assert persons.person_said("not json") is None


def test_grouped_tags_are_the_given_tag_set():
    grouped = {"general": {"1girl": 1.0, "solo": 1.0}, "character": {"hakurei reimu": 1.0},
               "copyright": {}}
    assert tags.given_tags(grouped) == ["1girl", "solo", "hakurei_reimu"]
    assert tags.given_tags({"1girl": 0.9}) == ["1girl"]
    assert tags.given_tags(["long hair", "Blue Eyes"]) == ["long_hair", "blue_eyes"]
    assert tags.given_tags(None) == [] and tags.given_tags({}) == []


def test_person_mark_dedupes_fallback_and_feeds_person_attrs(tmp_path):
    """``person_mark``: a non-word-list person (``warrior``) carries ``person: true`` onto its
    vertex, suppresses the overlapping ``boy`` fallback box, and gets asked ``person_attrs``."""
    from kohakugbc.nodes import relations

    class WarriorModels(Models):
        def chat(self, request):
            self.asked.append(request)
            node = json.loads(request["key"])["node"]
            if node == "image_query":
                return json.dumps({
                    "detailed_caption": "A warrior holds a sword.",
                    "elements": [
                        {"name": "warrior", "multiplicity": "single", "person": True},
                        {"name": "sword", "multiplicity": "single", "person": False},
                    ],
                    "concise_caption": "A [warrior] holds a [sword].",
                })
            if node == "person_attrs":
                return REPLIES["person_attrs.json"]
            return REPLIES["entity.json"]

        def detector(self, patch, request):
            # Both "warrior" and fallback "boy" / "character" return the exact same person box;
            # "sword" gets a separate box.
            boxes, scores, labels = [], [], []
            for k, t in enumerate(request["texts"]):
                if t in ("warrior", "boy", "character"):
                    boxes.append([10.0, 10.0, 150.0, 290.0])
                else:
                    boxes.append([200.0, 40.0, 290.0, 260.0])
                scores.append(0.95)
                labels.append(k)
            return {"boxes": boxes, "scores": scores, "labels": labels}

    models = WarriorModels()
    j = job(tmp_path, root="query", person_mark=True, person_fallback=True, person_attrs=True)
    j["tags"] = {"general": {"1boy": 1.0, "solo": 1.0}}
    out = run(j, models)
    graph = json.loads(out["graph"])
    by_id = {v["vertex_id"]: v for v in graph["vertices"]}
    assert "warrior" in by_id and by_id["warrior"].get("person") is True
    assert "boy" not in by_id and "character" not in by_id
    assert "sword" in by_id and "person" not in by_id["sword"]
    assert [p["vertex_id"] for p in persons.people(graph)] == ["warrior"]
    assert [json.loads(r["key"])["vertex"] for r in asked(models, "person_attrs")] == ["warrior"]
    # member_relations also sees marked person compositions
    comp = [{
        "names": [["warriors", "composition", "warriors"]],
        "parts": [["warriors_0", "entity", "warrior 1"], ["warriors_1", "entity", "warrior 2"]],
        "boxes": [[0.0, 0.0, 0.4, 1.0, 0.9], [0.5, 0.0, 0.9, 1.0, 0.9]],
    }]
    by_id_m = {"warriors_0": {"person": True}, "warriors_1": {"person": True}}
    assert len(relations.member_relations(comp, by_id_m)) == 1


def test_seeded_root_skips_proper_character_name_when_fallback_is_on(tmp_path):
    """In ``text`` root with ``person_mark`` + ``person_fallback``, proper character names from
    ``tags['character']`` (like ``dantsu flame`` or ``rio``) are not sent to SAM 3 so it cannot
    misbox them as literal objects; with fallback off they stay and carry ``person: True``."""
    from kohakugbc.nodes import root as root_mod

    reply = json.dumps({"elements": [
        {"name": "Dantsu Flame", "multiplicity": "single", "person": True},
        {"name": "warrior", "multiplicity": "single", "person": True},
        {"name": "jeans", "multiplicity": "single", "person": False},
    ]})
    caps = {"detail": "Dantsu Flame and a warrior wear jeans."}
    tags_in = {"general": {"1girl": 1.0}, "character": {"dantsu flame (umamusume)": 1.0}}
    ctrl_on = complete({"root": "text", "person_mark": True, "person_fallback": True})
    on = root_mod.seeded_root({"key": "k"}, caps, tags_in, reply, ctrl_on)
    assert [c[2] for c in on["children"]] == ["warrior", "jeans"]
    assert "warrior" in on["person_elements"]
    ctrl_off = complete({"root": "text", "person_mark": True, "person_fallback": False})
    off = root_mod.seeded_root({"key": "k"}, caps, tags_in, reply, ctrl_off)
    assert [c[2] for c in off["children"]] == ["dantsu flame", "warrior", "jeans"]
    assert "dantsu flame" in off["person_elements"]


def test_inline_dict_schema_accepted_by_protocols_and_reply_ok():
    from kohakugbc.engines.vlm import protocols
    from kohakugbc.nodes.specs import chat as specs
    from kohakugbc.nodes.specs import parse

    inline = {"type": "object", "additionalProperties": False, "required": ["ok"],
              "properties": {"ok": {"type": "boolean"}}}
    req = specs.request('{"node":"custom","image":"i"}', "sys", "q", [], inline, 64)
    body = protocols.openai_body(req, "m", "openai", {}, grammar=True)
    assert body["response_format"]["json_schema"]["schema"] == inline
    assert parse.reply_ok('{"ok": true}', inline, inline) is True
    assert parse.reply_ok('{}', inline, inline) is False
