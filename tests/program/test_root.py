"""The seeded roots: what the tags root takes for the image's elements."""

from kohakugbc.nodes import root


def test_the_tags_root_finds_the_people_a_count_tag_names():
    """``1girl`` grounds ``girl``: booru tags spell a people count as one word, and without this
    the tags root never had a person for a top-level entity."""
    detail = "1girl, 2boys, 6+girls, 1other, 3others, blush, brown hair, cat ears, solo"
    names = ("girl", "boys", "girls", "person", "persons")
    tags = {"general": {"1girl": 1.0, "blush": 1.0, "brown hair": 1.0, "cat ears": 1.0}}
    tags["general"]["solo"] = 1.0
    out = root.seeded_root({"key": "k"}, {"detail": detail}, tags, "",
                           {"root": "tags", "tag_threshold": 0.35, "max_top_level": 6})
    assert out["children"] == [["girl", "single", "girl"], ["blush", "single", "blush"]]
