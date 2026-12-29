"""Region nodes: detect regions, join a region to a vertex seen before, describe it.

A region is ``{"id", "text", "box", "depth", "leaf"}``: an entity detection found, its box in
image coordinates, its depth (the image is 0), and the caption its parent's reply wrote for it
(``leaf_caption = "parent"``, regions at the maximum depth only).

Ports of ml-gbc's ``DetectionAction`` and ``BaseEntityQuery`` merge, and the PoC's
``RoundEngine`` (``_run_detection``, ``_merge_existing``, ``_prefill_batch``).
"""

import json

from kohakugbc.graph.records import record
from kohakugbc.nodes import boxes as bx
from kohakugbc.nodes.registry import node
from kohakugbc.nodes.specs import chat as specs
from kohakugbc.nodes.specs import detect as det
from kohakugbc.nodes.specs import parse
from kohakugbc.nodes.text import detectable, is_person, same_head, same_object, singular

# ---- detection ---------------------------------------------------------------------------------


@node(outputs=["entities", "depth", "cap"])
def root_entities(root: dict, controls: dict, given: list) -> tuple[list, int, int]:
    """The root's elements to detect, capped (``max_top_level``), one level down. The given
    elements are among the root's children and are not detected."""
    named = {g["ids"][0][2] for g in given}
    return [e for e in root["children"] if e[2] not in named], 1, controls["max_top_level"]


@node(outputs=["request"])
def detect_request(image: dict, parent: dict, entities: list, cap, controls: dict) -> dict:
    """The detector request for the detectable entities (at most ``cap``) in the parent's box;
    at the image, with ``person_fallback``, the root's words for persons come last (MGBC 0031) —
    a word a person was already adopted under is one of the image's children now, and a later
    round at the image (coverage) does not ask for it again: asked again, its regions would be
    numbered anew and take the ids of the first round's (MGBC 0041)."""
    allow_top = bool(controls.get("allow_garment_top"))
    texts = [e[2] for e in entities if detectable(e[2], allow_top=allow_top)]
    if cap is not None:
        texts = texts[:cap]
    if controls["person_fallback"] and parent["box"] is None:
        adopted = {c[2] for c in parent.get("children") or ()}
        texts += [w for w in parent.get("persons") or [] if w not in texts and w not in adopted]
    return det.request(image["key"], parent["box"], texts)


@node(outputs=["go"])
def has_texts(request: dict) -> bool:
    return bool(request["texts"])


STATE_ADJECTIVES = frozenset({
    "nude", "naked", "shirtless", "topless", "bare",
    "matte finish", "glossy finish", "blurry", "blurred",
})


def _is_person(region: dict) -> bool:
    return bool(region.get("person")) or is_person(region["text"])


def _a_person_found(region: dict, kept: list, threshold: float, extra_boxes=()) -> bool:
    """A person already kept (found by a name of theirs, or by an earlier word): that region and
    this one cover each other, or it holds this one; or any entity already kept (or given / from
    an earlier round, MGBC 0065/0066) that has this one's box."""
    box = region["box"]
    if any(bx.same_box(box, ob) for ob in extra_boxes):
        return True
    return any(
        bx.same_box(box, o["box"])
        or (
            _is_person(o)
            and (
                bx.overlapped(box, o["box"], threshold)
                or bx.overlap_area(box, o["box"]) >= threshold * bx.area(box)
            )
        )
        for o in kept
    )


def _over_headcount(kept: list, headcount) -> bool:
    """The count tags said how many people there are, and as many are kept already."""
    return headcount is not None and sum(_is_person(o) for o in kept) >= headcount

def _iou(a, b) -> float:
    inter = bx.overlap_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = bx.area(a) + bx.area(b) - inter
    return inter / union if union > 0.0 else 0.0


def _without_doubles(
    found: list,
    words: set,
    threshold: float,
    headcount,
    extra_boxes=(),
    min_area: float | None = None,
) -> list:
    """``found`` without the fallback words' regions that are below ``min_area``, stand for a
    person already kept, or exceed the count tags' number; each word's own regions numbered anew
    (``girl``, or ``character_0``, ``character_1``)."""
    kept = []
    for r in found:
        if r["text"] in words and (
            (min_area is not None and bx.area(r["box"]) < min_area)
            or _a_person_found(r, kept, threshold, extra_boxes)
            or _over_headcount(kept, headcount)
        ):
            continue
        kept.append(r)
    out = []
    for r in kept:
        mine = [o for o in kept if o["text"] == r["text"]]
        out.append(r if r["text"] not in words else
                   {**r, "id": r["text"] if len(mine) == 1 else f"{r['text']}_{mine.index(r)}"})
    return out


@node(outputs=["found"])
def detected(raw: dict, patch, request: dict, parent: dict, entities: list, depth, controls):
    """The regions the detector found, one level below the parent; at the maximum depth with
    ``leaf_caption = "parent"``, each takes the caption the parent's reply wrote for it.

    The fallback words are asked for as sets, and their regions are the persons no name found:
    one that a person already kept stands for is left out (MGBC 0031)."""
    named = {e[2]: e for e in entities}
    words = {t for t in request["texts"] if t not in named} if parent["box"] is None else set()
    asked = [named.get(t) or [t, "multiple", t] for t in request["texts"]]
    size = [int(patch.shape[1]), int(patch.shape[0])]
    marked = set(parent.get("person_elements") or ()) if parent["box"] is None else set()
    person_texts = (
        {m.lower() for m in marked} | {w.lower() for w in words}
        if parent["box"] is None
        else None
    )
    found = det.children(raw, size, request, asked, parent["box"], controls, person_texts=person_texts)
    if parent["box"] is None and marked:
        found = [
            {**r, "person": True}
            if (r["text"].lower() in marked or singular(r["text"]) in marked)
            else r
            for r in found
        ]
    parent_text = (parent.get("ids") or [[None, None, ""]])[0][2] or ""
    parent_is_person = parent["box"] is not None and (
        bool(parent.get("person"))
        or bool(parent.get("from_person"))
        or is_person(parent_text)
    )
    if words:
        extra_boxes = (
            list(parent.get("given_boxes") or ()) + list(parent.get("existing_boxes") or ())
            if controls.get("person_check")
            else ()
        )
        found = _without_doubles(
            found,
            words,
            controls["overlap_threshold"],
            parent.get("headcount"),
            extra_boxes,
            min_area=controls.get("fallback_min_area"),
        )
    captions = {}
    leaf = controls["leaf_caption"] == "parent" and depth >= controls["max_depth"]
    if leaf and parent["box"] is not None:
        captions = parse.feature_captions(parent.get("raw"))
    out = []
    for r in found:
        found_by = {"word": True} if r["text"] in words else {}  # a region a fallback word found
        from_p = {"from_person": True} if parent_is_person else {}
        out.append({**r, "depth": depth, "leaf": captions.get(r["text"]), **found_by, **from_p})
    return out


@node(outputs=["records"])
def adopt_persons(records: list, found: list, controls: dict) -> list:
    """The persons the fallback words found are the image's own children, named like the elements
    its caption listed (MGBC 0031); the records as they are when the control is off, or every
    word is among the image's children already or found none."""
    named = {c[2] for c in records[0]["children"]}
    found_words = {r["text"] for r in found}
    new = [w for w in records[0].get("persons") or []
           if controls["person_fallback"] and w in found_words and w not in named]
    if not new:
        return records
    return [{**records[0], "children": [*records[0]["children"], *[[w, "entity", w] for w in new]]},
            *records[1:]]


# ---- joining a vertex seen before (BaseEntityQuery.query) ----------------------------------------


@node(outputs=["seen"])
def empty_seen() -> list:
    return []


@node(outputs=["seen"])
def init_seen(given: list, controls: dict) -> list:
    """Initial ``seen`` list: empty under PoC rules; with ``same_box_merge`` (MGBC 0066),
    non-extra given vertices (text, censor parts, mosaic) are seeded so detection does not
    duplicate their boxes."""
    if not controls.get("same_box_merge"):
        return []
    return [
        {
            "vertex": g["ids"][0][0],
            "box": g["box"],
            "texts": [g["ids"][0][2]],
            "vecs": [None],
            "given": True,
            "person": False,
        }
        for g in given or ()
        if g.get("box") and not g.get("extra")
    ]


def _direct_merge(region: dict, entry: dict, controls: dict) -> bool:
    """Opt-in merge rules that require no embedding comparison:
    1. ``same_box_merge`` + matching specific head phrase on overlapping/``same_box`` boxes;
    2. ``same_box_merge`` + both sides are people with strict mutual overlap (>= ``overlap_threshold``);
    3. ``geom_merge_iou`` for near-identical non-given boxes (guarded against whole-frame backdrop
       vs person merges).
    """
    rbox, ebox = region["box"], entry["box"]
    threshold = controls["overlap_threshold"]
    same_box_merge = bool(controls.get("same_box_merge"))
    if same_box_merge:
        if any(same_head(region["text"], t) for t in entry["texts"]) and (
            bx.overlapped(rbox, ebox, threshold) or bx.same_box(rbox, ebox)
        ):
            return True
        if _is_person(region) and bool(entry.get("person")) and bx.overlapped(rbox, ebox, threshold):
            return True
    geom_iou = controls.get("geom_merge_iou")
    if geom_iou is not None and not entry.get("given") and _iou(rbox, ebox) >= geom_iou:
        if max(bx.area(rbox), bx.area(ebox)) >= 0.85 and _is_person(region) != bool(entry.get("person")):
            return False
        return True
    return False


def _candidates(seen: list, region: dict, threshold: float, same_box_merge: bool = False, controls: dict | None = None):
    """``(k, entry)`` of every vertex seen before whose box overlaps the region's both ways, or
    (with ``same_box_merge``) shares ``same_box`` with an equal singular/head name, or triggers
    ``_direct_merge``."""
    reg_s = singular(region["text"]) if same_box_merge else ""
    for k, entry in enumerate(seen):
        if bx.overlapped(region["box"], entry["box"], threshold):
            yield k, entry
        elif (
            same_box_merge
            and any(singular(t) == reg_s or same_head(region["text"], t) for t in entry["texts"])
            and bx.same_box(region["box"], entry["box"])
        ):
            yield k, entry
        elif controls is not None and _direct_merge(region, entry, controls):
            yield k, entry


@node(outputs=["texts"])
def embed_needs(seen: list, region: dict, controls: dict) -> list[str]:
    """The names whose embeddings ``register`` reads for this region and does not hold yet: the
    region's own and the overlapping vertices' names it compares by embedding (a different
    singular form), up to the first direct-merge hit or equal singular form. No overlap, no
    embedding."""
    need = []
    for _, entry in _candidates(
        seen, region, controls["overlap_threshold"], bool(controls.get("same_box_merge")), controls
    ):
        if _direct_merge(region, entry, controls):
            return need
        for text, vec in zip(entry["texts"], entry["vecs"]):
            if singular(text) == singular(region["text"]):
                return need
            for name in (region["text"], text) if vec is None else (region["text"],):
                if name not in need:
                    need.append(name)
    return need


@node(outputs=["seen", "is_new", "target"])
def register(
    seen: list, region: dict, texts: list, vecs: list, controls: dict
) -> tuple[list, bool, str | None]:
    """A region joins the first vertex seen before whose box overlaps its own both ways and one of
    whose names is the same object (or matches an enabled direct-merge rule); the vertex's box
    widens to cover it. Otherwise the region is a new vertex. ``texts`` / ``vecs``: the embeddings
    ``embed_needs`` asked for, kept on the vertices they belong to (a name never compared keeps
    None)."""
    known = dict(zip(texts, vecs))
    seen = [
        {**e, "vecs": [v if v is not None else known.get(t) for t, v in zip(e["texts"], e["vecs"])]}
        for e in seen
    ]
    vec = known.get(region["text"])
    reg_person = _is_person(region)
    for k, entry in _candidates(
        seen, region, controls["overlap_threshold"], bool(controls.get("same_box_merge")), controls
    ):
        matched = _direct_merge(region, entry, controls)
        if not matched:
            for text, other in zip(entry["texts"], entry["vecs"]):
                if singular(region["text"]) == singular(text) or (
                    vec is not None
                    and other is not None
                    and same_object(region["text"], text, vec, other, controls["same_threshold"])
                ):
                    matched = True
                    break
        if matched:
            joined = {
                **entry,
                "box": bx.union([entry["box"], region["box"]]),
                "texts": [*entry["texts"], region["text"]],
                "vecs": [*entry["vecs"], vec],
                "person": bool(entry.get("person")) or reg_person,
            }
            return [*seen[:k], joined, *seen[k + 1 :]], False, entry["vertex"]
    entry = {
        "vertex": region["id"],
        "box": region["box"],
        "texts": [region["text"]],
        "vecs": [vec],
        "person": reg_person,
        "given": False,
    }
    return [*seen, entry], True, None


# ---- describing a region -------------------------------------------------------------------------


@node(outputs=["how"])
def answer_from(region: dict, replies) -> str:
    """Where the region's reply comes from: its parent's reply, a batched reply, or its own."""
    if region.get("leaf"):
        return "parent"
    if replies and region["id"] in replies:
        return "batch"
    return "own"


@node(outputs=["reply"])
def parent_reply(region: dict) -> str:
    return json.dumps({"present": True, "detailed_caption": region["leaf"], "features": []})


@node(outputs=["reply"])
def batch_reply(region: dict, replies: dict) -> str:
    return replies[region["id"]]


@node(outputs=["request"])
def entity_request(image: dict, region: dict, patch, controls: dict) -> dict:
    return specs.entity(image["key"], region, patch, controls)


@node(outputs=["reply"])
def model_reply(answer: str) -> str:
    """A model's reply as GBC parses it: markdown bold removed."""
    return answer.replace("**", "")


@node(outputs=["record"])
def entity_record(region: dict, reply: str) -> dict:
    """The region's record: its captions and the features they name; no descriptions when the
    reply says the entity is absent or cannot be read."""
    out = parse.entity(reply, region["id"], region["text"])
    ids = [[region["id"], "entity", region["text"]]]
    return {
        **record(ids, region["box"], out["descs"], out["entities"]),
        "raw": reply,
        **({"person": True} if region.get("person") else {}),
        **({"from_person": True} if region.get("from_person") else {}),
        **({"word": True} if region.get("word") else {}),
    }


@node(outputs=["entities", "depth", "cap", "look"])
def parts(record, region: dict, controls: dict) -> tuple[list, int, int, bool]:
    """The features to detect below the region, if it is not at the maximum depth."""
    if record is None:
        return [], 0, 0, False
    depth = region["depth"] + 1
    filter_adj = bool(controls.get("same_box_merge"))
    allow_top = bool(controls.get("allow_garment_top"))
    entities = [
        e for e in record["children"]
        if detectable(e[2], allow_top=allow_top) and not (filter_adj and e[2].strip().lower() in STATE_ADJECTIVES)
    ]
    return (
        entities,
        depth,
        controls["max_features_per_entity"],
        bool(entities and depth <= controls["max_depth"]),
    )


@node(outputs=["records"])
def add_result(records: list, region: dict, record, target) -> list:
    """The region's new record, or its join into ``target``: the target's ids gain the region,
    its box widens to cover it. A named (non-fallback) region joining a fallback record clears
    ``word`` (MGBC 0066)."""
    if record is not None:
        return [*records, record]
    if target is None:
        return records
    out = []
    for rec in records:
        if rec["ids"][0][0] == target and rec["box"] is not None:
            rec = {
                **rec,
                "ids": [*rec["ids"], [region["id"], "entity", region["text"]]],
                "box": bx.union([rec["box"], region["box"]]),
                **({"person": True} if region.get("person") else {}),
            }
            if not region.get("word") and rec.get("word"):
                rec.pop("word", None)
        out.append(rec)
    return out


# ---- several regions in one request (RoundEngine._prefill_batch) ---------------------------------


@node(outputs=["regions", "several"])
def batch_regions(picked: list, controls: dict) -> tuple[list, bool]:
    """The regions one batched request asks about: those without a parent's caption, when
    ``entity_batch`` is above 1 and at least two remain."""
    if controls["entity_batch"] <= 1:
        return [], False
    regions = [r for r in picked if not r.get("leaf")]
    return regions, len(regions) >= 2


@node(outputs=["request"])
def entity_batch_request(image: dict, regions: list, patches: list) -> dict:
    return specs.entity_batch(image["key"], regions, patches)


@node(outputs=["replies"])
def batch_replies(regions: list, reply: str) -> dict:
    """Each region's own reply, cut from the batched one; regions the reply leaves out get none."""
    numbered = {}
    for i, item in enumerate((parse.load_json(reply) or {}).get("regions") or []):
        if isinstance(item, dict):
            number = item.get("region")
            numbered[number if isinstance(number, int) else i + 1] = item
    replies = {}
    for k, region in enumerate(regions, start=1):
        item = numbered.get(k)
        if item is None:
            continue
        single = {
            "present": bool(item.get("present")),
            "detailed_caption": item.get("detailed_caption") or "",
            "features": item.get("features") or [],
        }
        replies[region["id"]] = json.dumps(single, ensure_ascii=False)
    return replies
