"""Persons and their attributes (MGBC 0023 items 6-7, 0031, 0032).

The entity prompt makes a vertex describe only itself, so a person vertex carries their
appearance and nothing about pose, expression or action. Behind ``person_attrs`` each person of
the finished graph is asked once, on the crop of their own box: whether a person is there, their
pose, expression and action. The replies are no vertices and change nothing in the graph: MGBC
reads them from the job's recorded replies (node ``person_attrs``, one a person) and hangs them
on the person's vertex as an Overlay.

A person is a top-level entity vertex named by a person word (``girl_1``, ``female character``)
or a member of a top-level composition of people; a vertex that extends a person's own id
(``woman red eyes``) is that person's part. The prompt is this pass's own (the upstream entity
prompt is not changed), with the explicit path's adult paragraph when the job runs with it.
"""

import json
import re

from kohakugbc.nodes import images
from kohakugbc.nodes.registry import node
from kohakugbc.nodes.specs import chat as specs
from kohakugbc.nodes.specs import parse, trace
from kohakugbc.nodes.text import is_person

MARGIN = 0.15  # of the person box's own side: the crop keeps a little around them (MGBC 0027's rule, smaller)
SYSTEM = """You read one person in an animated picture. Answer about that person alone, in plain
standard English words (never another language, whatever language the picture is lettered in):
- pose: the person's visual body posture and stance (how their body, head, and limbs are
positioned).
- expression: their facial expression.
- action: the behavioral act and what they are doing (sitting, riding, kissing, holding,
reaching, speaking).
Write the sentences about the person, not about the region or the picture: no words about the
crop, the framing, the camera or the composition. Another person may be the object of what this
person does; nobody else is described. If the region holds no person, answer present false and
leave the three fields empty."""
QUERY = """This region is one person. Answer with that person's pose, expression, and action."""
FIELDS = ("pose", "expression", "action")

CHECK_SYSTEM = """You read one region of a picture and the description another model wrote of it.
Say whether the region shows a person: a human being (a face, a figure, a person seen from
behind or in part), or a human-like character, such as an illustrated, anime, game or cartoon
character with a human face or body. Not a person: an animal, a plush toy, a doll, a figurine, a
statue, a mannequin, an object, a garment, a body part on its own (a hand, a foot, a limb), or a
written character (a letter, a kanji, a glyph), whatever the description calls it."""
CHECK_QUERY = """Description of the region: {description}

Is the region a person as defined? Answer as JSON: {{"person": true}} or {{"person": false}}."""
# the words by which a description itself says the region is a person: such a region stays
# whatever the check says, as dropping one takes the reply and the description to agree
NAMED = re.compile(
    r"\b(person|people|man|woman|men|women|boy|girl|boys|girls|child|children|kid|kids"
    r"|baby|babies|human|humans)\b",
    re.I,
)


def crop_box(box: list, margin: float = MARGIN) -> list:
    """The person's box widened by a margin of its own size, inside the picture."""
    left, top, right, bottom = box[:4]
    dx, dy = (right - left) * margin, (bottom - top) * margin
    return [max(0.0, left - dx), max(0.0, top - dy), min(1.0, right + dx), min(1.0, bottom + dy)]


def people(graph: dict) -> list[dict]:
    """The picture's person vertices: id and box, in the graph's order. A person is an entity
    named by a person word that hangs from the image or from a composition of the image's; a
    vertex whose id extends a person's own with a feature (``girl_hair``, ``woman red eyes``)
    is that person's part and is left out, while a numbered instance (``girl_0``) is another
    person."""
    vertices = graph.get("vertices") or []
    top = {""} | {v["vertex_id"] for v in vertices if v.get("label") == "composition"
                  and any(e.get("source") == "" for e in v.get("in_edges") or [])}
    words = [v for v in vertices
             if v.get("label") == "entity" and (v.get("bbox") or {}).get("left") is not None
             and (v.get("person") or is_person(v.get("vertex_id") or ""))
             and any(e.get("source") in top for e in v.get("in_edges") or [])]
    ids = [v["vertex_id"] for v in words]
    out = []
    for v in words:
        if any(v["vertex_id"].startswith(other + "_") and not v["vertex_id"][len(other) + 1:].isdigit()
               for other in ids if other != v["vertex_id"]):
            continue
        b = v["bbox"]
        out.append({"vertex_id": v["vertex_id"], "box": [b["left"], b["top"], b["right"], b["bottom"]]})
    return out


@node(outputs=["people"])
def persons(graph: str, controls: dict) -> list[dict]:
    """Whom to ask about: nobody while the control is off."""
    return people(json.loads(graph)) if controls["person_attrs"] else []


@node(outputs=["request"])
def person_request(image: dict, person: dict, controls: dict) -> dict:
    """The person's own crop under this pass's prompt and schema; the adult paragraph when the
    job runs with it (a person's pose and action must be named then too)."""
    box = person["box"]
    patch = images.picture(image, crop_box(box), controls)
    adult = bool(controls.get("adult"))
    spec = specs.prompt_set(controls)
    return specs.request(
        trace.vlm_key("person_attrs", "person", image["key"], vertex=person["vertex_id"],
                      box=trace.box_key(box), **({"adult": True} if adult else {})),
        SYSTEM + ("\n\n" + specs.prompt(spec, "adult") if adult else ""),
        QUERY, [[None, patch]], "person_attrs.json", 384,
    )


@node(outputs=["said"])
def person_said(reply: str) -> dict | None:
    """What the call said, as the Overlay reads it; None when the reply is not that JSON."""
    try:
        said = json.loads(reply or "")
    except ValueError:
        return None
    if not isinstance(said, dict):
        return None
    return {"present": bool(said.get("present")),
            **{k: str(said.get(k) or "").strip() for k in FIELDS}}


@node(outputs=["stats"])
def count_persons(stats: dict, said: list, controls: dict) -> dict:
    """The job's counts, with how many person questions were answered when the control is on
    (the counts as they were otherwise)."""
    return {**stats, "person_attrs": len(said)} if controls["person_attrs"] else stats


def detail_of(rec: dict) -> str:
    """The record's detail description, or nothing."""
    return next((d[0] for d in rec.get("descs") or [] if d[1] == "detail"), "")


@node(outputs=["requests"])
def person_checks(image: dict, records: list, controls: dict) -> list:
    """A crop request for every region a fallback word found and described (MGBC 0065): the
    crop with the region's own description under the check's prompt; none while the control is
    off."""
    if not controls["person_check"]:
        return []

    out = []
    for rec in records[1:]:
        if rec.get("word") and rec.get("box") and rec.get("descs"):
            patch = images.picture(image, crop_box(rec["box"]), controls)
            out.append(
                specs.request(
                    trace.vlm_key(
                        "person_check", "person", image["key"], vertex=rec["ids"][0][0],
                        box=trace.box_key(rec["box"]),
                    ),
                    CHECK_SYSTEM,
                    CHECK_QUERY.format(description=detail_of(rec)),
                    [[None, patch]],
                    "person_check.json",
                    32,
                )
            )
    return out


@node(outputs=["said"])
def person_checked(request: dict, reply: str) -> dict:
    """What the check said of one region: its vertex and whether a person is there; a reply
    that is not that JSON says nothing."""
    said = parse.load_json(reply or "")
    person = said.get("person") if isinstance(said, dict) else None
    return {
        "vertex": json.loads(request["key"])["vertex"],
        "person": person if isinstance(person, bool) else None,
    }


@node(outputs=["records"])
def prune_nonpersons(records: list, said: list) -> list:
    """The records without the regions a fallback word found that are no person by the check
    and by their own description alike; their parts go with them, and the word leaves the
    image's children where no record of it is left (MGBC 0065)."""
    described = {r["ids"][0][0]: r for r in records[1:]}
    gone = {
        s["vertex"]
        for s in said
        if s["person"] is False
        and s["vertex"] in described
        and not NAMED.search(detail_of(described[s["vertex"]]))
    }
    if not gone:
        return records

    def dropped(vid: str) -> bool:  # the region or one of its parts
        return any(vid == g or vid.startswith(g + "_") for g in gone)

    kept = [r for r in records[1:] if not dropped(r["ids"][0][0])]
    still = {r["ids"][0][0] for r in kept}
    words = {described[g]["ids"][0][2] for g in gone}

    def stays(child) -> bool:  # the image keeps a word while a record of it is left
        if child[0] not in words:
            return True
        return any(k == child[0] or k.startswith(child[0] + "_") for k in still)

    return [
        {**records[0], "children": [c for c in records[0].get("children") or [] if stays(c)]},
        *kept,
    ]


__all__ = ["CHECK_QUERY", "CHECK_SYSTEM", "FIELDS", "NAMED", "QUERY", "SYSTEM", "count_persons",
           "crop_box", "detail_of", "people", "person_checked", "person_checks", "person_request",
           "person_said", "persons", "prune_nonpersons"]
