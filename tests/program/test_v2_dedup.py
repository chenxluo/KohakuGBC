"""Opt-in T2I v2 detection, prominence ranking, fallback filtering, photo person_check, and dedup."""

import json

import numpy as np
import pytest

from kohakugbc.nodes import persons
from kohakugbc.nodes import regions as reg
from kohakugbc.nodes.specs import detect as det
from kohakugbc.nodes.text import same_head
from kohakugbc.program.controls import complete


def test_defaults_keep_v1_and_poc_behavior_unchanged():
    c = complete({})
    assert c["max_instances_person"] is None
    assert c["person_extra_score_ratio"] is None
    assert c["single_area_rank"] is False
    assert c["geom_merge_iou"] is None
    assert c["fallback_min_area"] is None
    assert c["person_check_photo"] is False


def test_person_extra_instances_keep_high_score_7th_and_drop_low_scores():
    # galgame_002658_out: 6 boxes at 0.915..0.893, 7th character at 0.844, 8th noise at 0.288
    boxes = [[i * 120, 100, i * 120 + 100, 400] for i in range(8)]
    scores = [0.915, 0.907, 0.902, 0.902, 0.894, 0.893, 0.844, 0.288]
    raw = {"boxes": boxes, "scores": scores, "labels": [0] * 8}
    entities = [["characters", "multiple", "characters"]]

    # Default v1 caps at 6
    out_v1 = det.children(raw, [1000, 1000], {}, entities, None, complete({}))
    assert len(out_v1) == 6

    # v2 keeps 7th (0.844 >= max(0.5, 0.915 * 0.7 = 0.6405)) and drops 8th (0.288)
    controls = complete({"max_instances_person": 10, "person_extra_score_ratio": 0.7})
    out_v2 = det.children(raw, [1000, 1000], {}, entities, None, controls)
    assert len(out_v2) == 7

    # Low-score 7th+ tail (0.31, 0.29) is dropped
    low_scores = [0.91, 0.88, 0.87, 0.85, 0.65, 0.55, 0.31, 0.29]
    raw_low = {"boxes": boxes, "scores": low_scores, "labels": [0] * 8}
    out_low = det.children(raw_low, [1000, 1000], {}, entities, None, controls)
    assert len(out_low) == 6


def test_single_area_rank_prefers_prominent_person_only():
    # douyin_7319411294438821139_in_0: tiny bystander (0.813) vs main cosplayer (0.691)
    boxes = [
        [30, 400, 140, 640],    # area 0.0264, score 0.813
        [80, 350, 320, 880],    # area 0.1272, score 0.808
        [290, 240, 1000, 880],  # area 0.4544, score 0.691
    ]
    scores = [0.813, 0.808, 0.691]
    raw = {"boxes": boxes, "scores": scores, "labels": [0] * 3}
    controls = complete({"single_area_rank": True})

    # Person text picks the prominent foreground cosplayer
    out_p = det.children(
        raw, [1000, 1000], {}, [["cosplayer", "single", "cosplayer"]], None, controls,
        person_texts={"cosplayer"},
    )
    assert len(out_p) == 1
    assert out_p[0]["box"][:4] == pytest.approx([0.29, 0.24, 1.0, 0.88])

    # Non-person text keeps default score-only HIGH_CONF_TOLERANCE behavior
    out_obj = det.children(
        raw, [1000, 1000], {}, [["watch", "single", "watch"]], None, controls
    )
    assert len(out_obj) == 1
    assert out_obj[0]["box"][:4] == pytest.approx([0.03, 0.40, 0.14, 0.64])


def test_fallback_min_area_drops_tiny_stickers_and_frames():
    found = [
        {"id": "character_0", "text": "character", "box": [0.68, 0.06, 0.74, 0.126, 0.8]},  # area ~0.004
        {"id": "character_1", "text": "character", "box": [0.00, 0.18, 0.11, 0.27, 0.8]},   # area ~0.010
        {"id": "character_2", "text": "character", "box": [0.22, 0.30, 0.56, 0.93, 0.8]},   # area ~0.214
    ]
    kept = reg._without_doubles(found, {"character"}, 0.85, None, min_area=0.015)
    assert [r["id"] for r in kept] == ["character"]
    assert kept[0]["box"][:4] == pytest.approx([0.22, 0.30, 0.56, 0.93])


def test_person_check_photo_and_flat_print_exclusions():
    image = {"key": "img-1", "path": "dummy", "width": 100, "height": 100}
    rec = {
        "ids": [["character_0", "entity", "character"]],
        "box": [0.2, 0.2, 0.6, 0.8, 0.8],
        "descs": [["A person standing.", "detail", [""]]],
        "word": True,
    }
    import kohakugbc.nodes.images as images_mod

    orig_pic = images_mod.picture
    images_mod.picture = lambda *a, **kw: {"jpeg": b"", "size": [10, 10]}
    try:
        req_default = persons._check_request(image, rec, complete({}))
        req_photo = persons._check_request(image, rec, complete({"person_check_photo": True}))
    finally:
        images_mod.picture = orig_pic

    assert req_default["system"] == persons.CHECK_SYSTEM
    assert "photo" not in json.loads(req_default["key"])
    assert req_photo["system"] == persons.CHECK_SYSTEM_PHOTO
    assert json.loads(req_photo["key"])["photo"] is True

    assert persons.names_a_person("a cardboard standee of a woman") is False
    assert persons.names_a_person("a framed picture of a girl") is False
    assert persons.names_a_person("a poster featuring a man") is False
    assert persons.names_a_person("a young woman standing in a hall") is True


def test_same_head_person_merge_and_geom_merge_guards():
    assert same_head("leggings", "dark grey leggings") is True
    assert same_head("jerseys", "blue athletic jersey") is True
    assert same_head("crop top", "beige lace crop top") is True
    assert same_head("fabric", "lace fabric") is False
    assert same_head("trim", "gold trim") is False

    controls = complete({"same_box_merge": True, "geom_merge_iou": 0.90})
    # 1. woman + person at IoU 0.998 -> direct merge without embeddings
    seen = []
    seen, is_new, target = reg.register(
        seen, {"id": "woman", "text": "woman", "box": [0.11, 0.0, 1.0, 0.99, 0.9]}, [], [], controls
    )
    assert is_new is True and target is None
    r_person = {"id": "person", "text": "person", "box": [0.11, 0.0, 0.998, 0.99, 0.9]}
    assert reg.embed_needs(seen, r_person, controls) == []
    seen, is_new, target = reg.register(seen, r_person, [], [], controls)
    assert is_new is False and target == "woman"

    # 2. leggings + dark grey leggings across depth (same_box) -> direct merge
    seen_l, _, _ = reg.register(
        [], {"id": "leggings", "text": "leggings", "box": [0.2, 0.4, 0.5, 0.9, 0.8]}, [], [], controls
    )
    r_sub = {"id": "woman_dark grey leggings", "text": "dark grey leggings", "box": [0.21, 0.42, 0.49, 0.89, 0.8]}
    assert reg.embed_needs(seen_l, r_sub, controls) == []
    _, is_new, target = reg.register(seen_l, r_sub, [], [], controls)
    assert is_new is False and target == "leggings"

    # 3. plates + bowls at IoU 1.00 -> geom_merge_iou direct merge
    seen_p, _, _ = reg.register(
        [], {"id": "plates_2", "text": "plates", "box": [0.1, 0.1, 0.3, 0.3, 0.8]}, [], [], controls
    )
    r_bowl = {"id": "bowls_0", "text": "bowls", "box": [0.1, 0.1, 0.3, 0.3, 0.8]}
    assert reg.embed_needs(seen_p, r_bowl, controls) == []
    _, is_new, target = reg.register(seen_p, r_bowl, [], [], controls)
    assert is_new is False and target == "plates_2"

    # 4. Adjacent people at IoU ~0.55 must NOT merge
    seen_adj, _, _ = reg.register(
        [], {"id": "woman", "text": "woman", "box": [0.1, 0.1, 0.5, 0.9, 0.9]}, [], [], controls
    )
    r_adj = {"id": "man", "text": "man", "box": [0.21, 0.1, 0.61, 0.9, 0.9]}
    seen_adj, is_new, target = reg.register(
        seen_adj, r_adj, ["woman", "man"], [np.array([1.0, 0.0]), np.array([0.0, 1.0])], controls
    )
    assert is_new is True and target is None

    # 5. Full-frame white backdrop (area >= 0.85) must NOT merge with person
    seen_bg, _, _ = reg.register(
        [], {"id": "white backdrop", "text": "white backdrop", "box": [0.0, 0.0, 1.0, 1.0, 0.9]}, [], [], controls
    )
    r_woman = {"id": "woman", "text": "woman", "box": [0.02, 0.01, 0.98, 0.99, 0.9]}
    assert reg._direct_merge(r_woman, seen_bg[0], controls) is False
