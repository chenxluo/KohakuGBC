"""Controls: one job input holding every choice about what the graph contains.

Defaults are the PoC's (``GbcControls`` and its run arguments) plus ``relate = "end"``.
"""

DEFAULTS = {
    # How the root is made: GBC's image query, or from existing captions (and tags)
    "root": "query",
    # Node budget on image + entity vertices: rounds stop at the maximum, breadth rounds run below
    # the minimum
    "min_nodes": 8,
    "max_nodes": 20,
    "max_rounds": 4,
    # Entity queries per round (None: as many as the budget allows)
    "round_size": None,
    "priority": "area_depth",
    "max_breadth_rounds": 1,
    "coverage_max_new": 4,
    # Fan-out caps and depth: the image is depth 0; regions deeper than max_depth are not
    # expanded
    "max_top_level": 6,
    "max_features_per_entity": 4,
    "max_instances_per_text": 6,
    "max_instances_non_person": None,
    # person texts may expand past max_instances_per_text up to max_instances_person when extra
    # boxes meet max(0.5, best_score * person_extra_score_ratio)
    "max_instances_person": None,
    "person_extra_score_ratio": None,
    # single person texts pick the prominent credible candidate (score * area^0.15) instead of
    # cutting solely by HIGH_CONF_TOLERANCE
    "single_area_rank": False,
    "max_depth": 3,
    # Detection selection, the PoC's (tuned for OWLv2, whose near-duplicate boxes need a tight
    # NMS): kept above box_score, NMS at nms_iou (nms_iou_single for a single object), a box
    # containing another dropped
    "box_score": 0.1,
    "nms_iou": 0.2,
    "nms_iou_single": 0.05,
    "drop_containers": True,
    # a single object keeps its best-scoring box though it holds other boxes, which go instead;
    # a set drops a box as a container only when it holds a higher/equal box or >=2 credible boxes
    # (MGBC 0064, 0066)
    "keep_best_box": False,
    # cross-depth same-noun merge on same_box, non-extra given seeded into seen, and state-adjective
    # leaf feature filtering (MGBC 0066)
    "same_box_merge": False,
    # merge near-identical non-given boxes at IoU >= geom_merge_iou without embedding similarity
    # (guarded against whole-frame backdrop vs person merges)
    "geom_merge_iou": None,
    # allow the garment word "top" through detectable() instead of dropping it with positions
    "allow_garment_top": False,
    # Regions per VLM request; leaves captioned by the parent's reply
    "entity_batch": 1,
    "leaf_caption": "query",
    # Which relational questions, and where they are asked
    "relational": "both",
    "relate": "end",
    # exclude extra given elements (UI overlays) from scene relation queries (MGBC 0066)
    "skip_extra_relations": False,
    # Pictures the VLM is sent: the longer side scaled down to this many pixels
    "max_side": 1568,
    # Same-object check: embedding similarity at least this
    "same_threshold": 0.725,
    "overlap_threshold": 0.85,
    # Seeded roots: tags at least this confident name elements; tags in the element prompt
    "tag_threshold": 0.35,
    "tag_hint": False,
    # the image query also takes the picture's existing captions for its reference (MGBC 0048): a
    # real picture's root is the reply, and the old description only grounds it
    "caption_hint": False,
    # a text root's captions were written in this language (MGBC 0057): the descs on the image
    # vertex that are their text carry ``lang``; the machine writes every other desc in English
    "caption_lang": "",
    # the image query also answers the picture's making as a ``content_kind`` field (MGBC 0054):
    # a real picture's photography pass asks the photographic attributes in a call of its own
    # only of a camera picture, so a mixed source's renders and drawings cost no such call
    "content_kind": False,
    # the adult path: the paragraph and the required field of an explicit picture (MGBC 0024)
    "adult": False,
    # the region captions describe the object, never the crop or the framing (MGBC 0025)
    "no_frame": False,
    # a composition's members are asked about each other when the set is people (MGBC 0029/0030):
    # the per-vertex pass asks a vertex's children, and a member's children are its own parts, so
    # members never pair
    "member_relations": False,
    # the PoC asks a relation at every vertex with two children or more; a non-root vertex's
    # children are its own parts, and their places are the boxes (MGBC 0030: off in our jobs)
    "part_relations": True,
    # a VLM request that fails fails the job instead of answering an empty reply, as the graph
    # reads one (MGBC 0033: strict ask)
    "strict_ask": False,
    # the image's own detection also asks for persons by the root's words (the count tags' nouns,
    # then person_word; MGBC 0031): a person the caption names by a name the detector does not
    # know is found by those instead, as many as the count tags say
    "person_fallback": False,
    "person_word": "character",
    # a region the fallback words found is asked on its crop, with its own description, whether
    # a person is there (MGBC 0065): one that is not, by the reply and by its description
    # alike, is out of the graph with its parts
    "person_check": False,
    # drop fallback-word regions whose relative image area is below fallback_min_area
    "fallback_min_area": None,
    # use CHECK_SYSTEM_PHOTO in person_check to exclude flat prints, standees, frames, and stickers
    "person_check_photo": False,
    # root element queries mark each element with a ``person`` boolean (MGBC 0035): non-generic
    # person names (``warrior``, ``mermaid``, proper names) are known to be people for fallback
    # deduplication, person attributes and character tag placement
    "person_mark": False,
    # each person of the finished graph is asked their pose, expression and action, once, on
    # their own crop (MGBC 0023 item 7): replies for MGBC's Overlay, no vertices
    "person_attrs": False,
    # the root element query also asks for each element's English name, and the detector is asked
    # by it (MGBC 0041): a caption in another script names its objects in that script, and the
    # detector finds nothing when asked in it
    "english_names": False,
    # Tags on the finished graph (kohakugbc.nodes.tags): where, from which set, and a region's
    # threshold as a multiple of the tag's category threshold, how far (logits) below the best
    # region a region still holds the tag; tag_placement "top": the image and the vertices whose
    # only parent is the image, nothing moved; tag_regions: crops tagged alone or pooled boxes
    "tagging": "none",
    "tag_source": "tagger",
    "tag_placement": "top",
    "tag_regions": "crop",
    "tag_region_scale": 1.0,
    "tag_region_margin": 1.0,
}

CHOICES = {
    "root": ("query", "text", "image_text", "tags"),
    "priority": ("area_depth", "area", "deep", "person_first"),
    "leaf_caption": ("query", "parent"),
    "relational": ("both", "relation", "composition", "none"),
    "relate": ("end", "every_round"),
    "tagging": ("none", "image", "regions"),
    "tag_source": ("tagger", "given", "both"),
    "tag_placement": ("top", "place"),
    "tag_regions": ("crop", "pool"),
}


def complete(controls: dict | None) -> dict:
    """The defaults updated by ``controls``; an unknown name or value is an error."""
    out = dict(DEFAULTS)
    for name, value in (controls or {}).items():
        if name not in DEFAULTS:
            raise ValueError(f"unknown control {name!r}")
        if name in CHOICES and value not in CHOICES[name]:
            raise ValueError(f"control {name}={value!r}: one of {CHOICES[name]}")
        out[name] = value
    if out["min_nodes"] > out["max_nodes"]:
        raise ValueError("control min_nodes is above max_nodes")
    if out["entity_batch"] < 1:
        raise ValueError("control entity_batch is at least 1")
    return out
