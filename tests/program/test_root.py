"""The roots: what the tags root takes for the image's elements; the tags a query root is given."""
import json


from kohakugbc.nodes import root
from kohakugbc.program.controls import complete


def test_the_tags_root_finds_the_people_a_count_tag_names():
    """``1girl`` grounds ``girl``: booru tags spell a people count as one word, and without this
    the tags root never had a person for a top-level entity."""
    detail = "1girl, 2boys, 6+girls, 1other, 3others, blush, brown hair, cat ears, solo"
    names = ("girl", "boys", "girls", "person", "persons")
    tags = {"general": {"1girl": 1.0, "blush": 1.0, "brown hair": 1.0, "cat ears": 1.0}}
    tags["general"]["solo"] = 1.0
    out = root.seeded_root({"key": "k"}, {"detail": detail}, tags, "", complete({"root": "tags"}))
    assert out["children"] == [["girl", "single", "girl"], ["blush", "single", "blush"]]


def test_the_query_root_is_given_the_tags_as_a_reference():
    """``tag_hint`` on with the query root: the picture's tags close the image prompt, as they do
    a seeded root's; off, the prompt and its key are GBC's own."""
    tags = {"general": {"1girl": 1.0, "cat ears": 1.0}}
    controls = complete({"root": "query", "tag_hint": True})
    hinted = root.image_query_request({"key": "k"}, None, tags, None, controls)
    plain = root.image_query_request({"key": "k"}, None, tags, None, {**controls, "tag_hint": False})
    assert hinted["query"].endswith("\nTags: 1girl, cat ears\n")
    assert "Tags" not in plain["query"] and hinted["key"] != plain["key"]


def test_the_query_root_is_given_the_captions_as_a_reference():
    """``caption_hint`` on with the query root: the picture's existing captions close the image query
    as its reference and the request key says so; off, nothing of them is in the prompt (MGBC 0048)."""
    captions = {"detail": "Foreground subject: 一位穿红裙的年轻女性"}
    controls = complete({"root": "query", "caption_hint": True})
    hinted = root.image_query_request({"key": "k"}, None, None, captions, controls)
    plain = root.image_query_request({"key": "k"}, None, None, captions, {**controls, "caption_hint": False})
    assert hinted["query"].endswith(captions["detail"] + "\n") and hinted["key"] != plain["key"]
    assert "红裙" not in plain["query"]


def test_the_adult_control_adds_the_paragraph_and_the_field():
    """``adult``: the paragraph closes the system prompt, the image query's schema requires the
    ``adult`` field, and the request key says so (an explicit picture's caption cannot leave the
    adult content out; MGBC 0024)."""
    from kohakugbc.nodes.specs import chat as specs
    controls = complete({"root": "query", "adult": True})
    req = specs.image_query("k", [], None, controls)
    assert req["schema"] == "image_adult.json"
    assert "adult" in specs.schema("image_adult.json")["required"]
    assert "adult collection" in req["system"]
    plain = specs.image_query("k", [], None, complete({"root": "query"}))
    assert plain["schema"] == "image.json" and req["key"] != plain["key"]


def test_the_photo_axes_control_adds_the_block_to_the_image_query():
    """``photo_axes``: the paragraph closes the system prompt, the image query's schema requires a
    ``photography`` object whose every value the paragraph spells, the request key says so, and
    the reply has room for the block (MGBC 0053: a real picture's photography is read from the
    root's reply, no call of its own)."""
    from kohakugbc.nodes.specs import chat as specs
    controls = complete({"root": "query", "photo_axes": True})
    req = specs.image_query("k", [], None, controls)
    photo = req["schema"]["properties"]["photography"]
    assert "photography" in req["schema"]["required"] and photo == specs.schema("photo_axes.json")
    assert req["system"].endswith(specs.prompt("json", "photo_axes"))
    assert json.loads(req["key"])["photo_axes"] is True
    assert req["max_tokens"] == specs.PHOTO_MAX_TOKENS
    for name, field in photo["properties"].items():
        for value in field.get("enum") or field.get("items", {}).get("enum") or []:
            assert f'"{value}"' in req["system"], (name, value)
    plain = specs.image_query("k", [], None, complete({"root": "query"}))
    assert plain["schema"] == "image.json" and "photography" not in plain["system"]
    assert plain["key"] != req["key"]
    marks = complete({"root": "query", "photo_axes": True, "person_mark": True, "adult": True})
    both = specs.image_query("k", [], None, marks)
    assert "photography" in both["schema"]["required"] and "adult" in both["schema"]["required"]
    assert both["schema"]["properties"]["elements"]["items"]["required"].count("person") == 1
    # the base file is left as it is
    assert specs.schema("image_adult.json")["properties"].get("photography") is None


def test_an_entity_caption_describes_the_object_not_the_crop():
    """``no_frame``: the region prompt no longer calls the crop a cropped image, and says the
    framing words are not features of the object (they were in 52% of the part captions). The
    PoC's own prompts stay the default, so the replay tests still compare."""
    from kohakugbc.nodes.specs import chat as specs
    plain = specs.entity("k", {"id": "girl_hair", "text": "hair", "box": [0.1, 0.1, 0.5, 0.5]}, None,
                         complete({"root": "query"}))
    fixed = specs.entity("k", {"id": "girl_hair", "text": "hair", "box": [0.1, 0.1, 0.5, 0.5]}, None,
                         complete({"root": "query", "no_frame": True}))
    assert "cropped image" in plain["system"] and "never the picture" not in plain["system"]
    assert "cropped image" not in fixed["system"] and "never the picture" in fixed["system"]
    assert "Look at 'hair'" in fixed["query"] and "Please assess the image" in plain["query"]
    assert fixed["key"] != plain["key"]


def test_a_caption_in_a_script_without_word_bounds_grounds_its_elements():
    """``\\b`` never matched inside Chinese or Japanese text, so a caption in those scripts lost
    every element it named and the root fell back to persons and coverage (MGBC 0041)."""
    detail = "画面中有六位年轻人并排坐在户外的混凝土矮墙上。彼女はスマートフォンを見ている."
    reply = json.dumps({"elements": [
        {"name": "年轻人", "multiplicity": "multiple", "person": True},
        {"name": "混凝土矮墙", "multiplicity": "single"},
        {"name": "スマートフォン", "multiplicity": "single"},
        {"name": "女性", "multiplicity": "single", "person": True},  # not in the caption
    ]})
    out = root.seeded_root({"key": "k"}, {"detail": detail}, None, reply, complete({"root": "text"}))
    assert [c[0] for c in out["children"]] == ["年轻人", "混凝土矮墙", "スマートフォン"]
    assert root.grounded("woman", ["A woman."]) == "woman" and root.grounded("oman", ["A woman."]) is None


def test_english_names_ask_the_detector_by_the_element_s_english_name():
    """``english_names``: the element query also asks for each element's English name, and the
    detector is asked by it; SAM 3 finds nothing asked in Chinese or Japanese, so a root named
    in those scripts had nothing to detect (MGBC 0041). Off, the reply's English names are ignored."""
    detail = "画面中有六位年轻人并排坐在户外的混凝土矮墙上。"
    reply = json.dumps({"elements": [
        {"name": "年轻人", "name_en": "young people", "multiplicity": "multiple", "person": True},
        {"name": "混凝土矮墙", "name_en": "concrete wall", "multiplicity": "single"},
    ]})
    on = complete({"root": "text", "english_names": True, "person_mark": True})
    out = root.seeded_root({"key": "k"}, {"detail": detail}, None, reply, on)
    assert out["children"] == [["young people", "multiple", "young people"], ["concrete wall", "single", "concrete wall"]]
    assert out["person_elements"] == ["young people", "young person"]  # the name asked and its singular
    off = complete({"root": "text"})
    assert root.seeded_root({"key": "k"}, {"detail": detail}, None, reply, off)["children"] == [
        ["年轻人", "multiple", "年轻人"], ["混凝土矮墙", "single", "混凝土矮墙"]]
    asked = root.elements_request({"key": "k"}, {"detail": detail}, None, None, on)
    plain = root.elements_request({"key": "k"}, {"detail": detail}, None, None, off)
    assert "name_en" in asked["system"] and "name_en" not in plain["system"]
    assert asked["schema"]["properties"]["elements"]["items"]["required"] == ["name", "multiplicity", "person", "name_en"]
    assert asked["key"] != plain["key"]
