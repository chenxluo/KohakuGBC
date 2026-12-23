"""Root nodes: the image vertex, from GBC's image query or from existing captions and tags, and
the elements given with their boxes before the graph is built.

Ports of ml-gbc's image query (``ImageQuery`` with the PoC's JSON prompts) and the PoC's seeded
root (``gbcpoc.seeded``).
"""

import re

from kohakugbc.graph.records import DESC_LABELS, record
from kohakugbc.nodes.registry import node
from kohakugbc.nodes.specs import chat as specs
from kohakugbc.nodes.specs import parse
from kohakugbc.nodes.text import detectable, is_person, ref_count, singular
from kohakugbc.program.controls import complete

COUNT_TAG = re.compile(r"^(\d+)\+?(girl|boy|other)s?$")
COUNT_SPELLING = re.compile(r"(?<!\w)(\d+)\+?(girls?|boys?|others?)(?!\w)")
# Tags that name no object (scene, framing, meta), and head nouns of part tags
NON_OBJECT_TAGS = {
    "solo",
    "night",
    "day",
    "outdoors",
    "indoors",
    "scenery",
    "realistic",
    "comic",
    "monochrome",
    "greyscale",
    "border",
    "cover",
    "text",
    "english text",
    "watermark",
    "signature",
    "artist name",
    "character name",
    "multiple views",
    "close-up",
    "full body",
    "upper body",
    "cowboy shot",
    "portrait",
    "no humans",
    "animal focus",
    "male focus",
    "female focus",
    "sky",
    "cloud",
    "blurry",
    "depth of field",
    "pun",
}
PART_HEADS = {
    "hair",
    "eyes",
    "ears",
    "bangs",
    "mouth",
    "skin",
    "ponytail",
    "twintails",
    "braid",
    "sidelocks",
    "ahoge",
    "background",
    "lips",
    "teeth",
    "fangs",
    "eyebrows",
    "eyelashes",
    "pupils",
    "nails",
    "hairband",
    "shadows",
    "shadow",
}


@node(outputs=["controls"])
def with_defaults(controls) -> dict:
    return complete(controls)


@node(outputs=["mode"])
def root_mode(controls: dict, captions, tags) -> str:
    """The root mode; a seeded mode without its inputs fails the job with the reason."""
    mode = controls["root"]
    if mode != "query" and not (captions and captions.get("detail")):
        raise ValueError(f"root={mode!r} needs captions with a 'detail' caption")
    if mode == "tags" and not tags:
        raise ValueError("root='tags' needs tags")
    return mode


# ---- image query --------------------------------------------------------------------------------


@node(outputs=["request"])
def image_query_request(image: dict, patch, tags, captions, controls: dict) -> dict:
    """The image query; with ``tag_hint``, the tags are its reference, as in a seeded root; with
    ``caption_hint``, the picture's existing captions are (MGBC 0048)."""
    hint = general_tags(tags, controls["tag_threshold"]) if controls["tag_hint"] else []
    reference = (captions or {}).get("detail") if controls.get("caption_hint") else None
    return specs.image_query(image["key"], hint, patch, controls, reference)


@node(outputs=["root"])
def image_root(image: dict, reply: str, tags, controls: dict) -> dict:
    """The image vertex from GBC's image query: detailed and concise captions, their elements."""
    out = parse.image(reply.replace("**", ""))
    marked = parse.person_names(reply) if controls.get("person_mark") else []
    return {**record([["", "image", None]], None, out["descs"], out["entities"]), "raw": reply,
            "persons": persons_of(tags, 0.0, controls["person_word"]),
            "headcount": headcount_of(tags, 0.0),
            **({"person_elements": marked} if marked else {})}

# ---- seeded root -------------------------------------------------------------------------------


def general_tags(tags, threshold: float) -> list[str]:
    general = (tags or {}).get("general") or {}
    return [t for t, conf in sorted(general.items(), key=lambda kv: -kv[1]) if conf >= threshold]


def persons_of(tags, threshold: float, word: str) -> list[str]:
    """The words the image's detection asks for persons by (MGBC 0031): the nouns the count tags
    name (``1girl``: girl, ``2boys``: boy), then ``word``; none when the picture is tagged
    ``no humans``."""
    general = general_tags(tags, threshold)
    if "no humans" in general:
        return []
    nouns = []
    for tag in general:
        match = COUNT_TAG.match(tag)
        if match:
            noun = "person" if match[2] == "other" else match[2]
            if noun not in nouns:
                nouns.append(noun)
    return [*nouns, word]


def headcount_of(tags, threshold: float) -> int | None:
    """How many people the count tags claim (``1girl``, ``2boys``, ``6+girls``; ``solo`` is one);
    None when the tags do not say (MGBC 0031)."""
    general = general_tags(tags, threshold)
    counts = [int(match.group(1)) for match in map(COUNT_TAG.match, general) if match]
    return sum(counts) if counts else (1 if "solo" in general else None)


def tag_element(tag: str) -> tuple[str, str] | None:
    """A whole-object tag as an element name and multiplicity; None for other tags."""
    match = COUNT_TAG.match(tag)
    if match:
        count, noun = int(match.group(1)), match.group(2)
        noun = "person" if noun == "other" else noun
        return (noun + "s", "multiple") if count > 1 else (noun, "single")
    text = re.sub(r"\s*\(.*?\)", "", tag.replace("_", " ")).strip()
    head = text.split()[-1] if text else ""
    if not text or text in NON_OBJECT_TAGS or head.endswith("ing") or head in PART_HEADS:
        return None
    return text, "multiple" if singular(text) != text else "single"


def seed_descs(captions: dict) -> list:
    descs = [[captions["detail"].strip(), "detail", [""]]]
    if captions.get("short"):
        descs.append([captions["short"].strip(), "short", [""]])
    return descs


def grounded(name: str, texts: list[str]) -> str | None:
    """The name as the captions spell it: exact, else its singular or plural. A count tag
    (``1girl``, ``2boys``, ``6+girls``: booru tags spell a people count as one word) spells the
    noun it counts (``other`` is a person), so the tags root finds its people too."""
    name = name.strip().lower()

    def spelled(match: re.Match) -> str:
        noun = "person" if match[2].rstrip("s") == "other" else match[2].rstrip("s")
        return noun + ("" if match[1] == "1" else "s")

    texts = [COUNT_SPELLING.sub(spelled, t) for t in texts]
    for candidate in (name, singular(name), name + "s"):
        if candidate and ref_count(texts, candidate) > 0:
            return candidate
    return None


@node(outputs=["request"])
def elements_request(image: dict, captions: dict, tags, patch, controls: dict) -> dict:
    """The element query over existing captions; with a patch, only objects visible in it."""
    hint = general_tags(tags, controls["tag_threshold"]) if controls["tag_hint"] else []
    return specs.seed_elements(image["key"], captions, hint, patch, controls)


def _char_names(tags) -> set[str]:
    """Proper-name forms from the picture's character tags (``rio (blue archive)`` -> ``rio``,
    ``hakurei reimu`` -> ``hakurei reimu``, ``hakurei``, ``reimu``; MGBC 0035)."""
    out: set[str] = set()
    for tag in (tags or {}).get("character") or ():
        base = re.sub(r"\s*\(.*?\)", "", str(tag).replace("_", " ")).strip().lower()
        if not base:
            continue
        out.add(base)
        for tok in base.split():
            if len(tok) >= 3:
                out.add(tok)
    return out


def _proposed(reply: str) -> list[tuple[str, str, str, bool]]:
    """Each proposed element: the name as the captions spell it, its English name where the reply
    gives one, its multiplicity, and whether it is a person."""
    items = []
    for item in (parse.load_json(reply) or {}).get("elements") or []:
        if isinstance(item, dict) and str(item.get("name", "")).strip():
            mult = str(item.get("multiplicity", "single")).lower()
            items.append((
                str(item["name"]),
                str(item.get("name_en") or "").strip().lower(),
                mult if mult in parse.MULTIPLICITIES else "single",
                item.get("person") is True,
            ))
    return items


@node(outputs=["root"])
def seeded_root(image: dict, captions: dict, tags, reply: str, controls: dict) -> dict:
    """The image vertex from existing captions; its elements from the element reply, or from the
    tags (``root = "tags"``), each grounded in the captions. With ``english_names``, an element
    the reply also named in English is asked for by that name (MGBC 0041)."""
    descs = seed_descs(captions)
    texts = [d[0] for d in descs]
    if controls["root"] == "tags":
        proposed = [(e[0], "", e[1], False) for e in map(tag_element, general_tags(tags, controls["tag_threshold"])) if e]
    else:
        proposed = _proposed(reply)

    persons = persons_of(tags, controls["tag_threshold"], controls["person_word"])
    pmark = bool(controls.get("person_mark"))
    skip_proper = _char_names(tags) if (pmark and controls["person_fallback"] and persons) else set()
    english = bool(controls.get("english_names"))
    children, seen, person_elems = [], set(), []
    for name, name_en, mult, is_p in proposed:
        text = grounded(name, texts)
        if text is None or not detectable(text):
            continue
        if is_p and pmark and not is_person(text) and text in skip_proper:
            # proper character names miss or misbox in SAM 3 (dantsu flame -> flame, rio -> hair):
            # let person_fallback detect the person by generic word; canonical name comes from tags
            continue
        # the detector is asked in English: a caption in another script names its objects in it
        asked = name_en if english and name_en else text
        if not detectable(asked) or singular(asked) in seen:
            continue
        seen.add(singular(asked))
        children.append([asked, mult, asked])
        if is_p and pmark:
            for form in (asked, singular(asked)):
                if form and form not in person_elems:
                    person_elems.append(form)
        if len(children) >= controls["max_top_level"]:
            break
    return {**record([["", "image", None]], None, descs, children), "raw": reply,
            "persons": persons,
            "headcount": headcount_of(tags, controls["tag_threshold"]),
            **({"person_elements": person_elems} if person_elems else {})}

@node(outputs=["now"])
def level_wanted(controls: dict) -> bool:
    """Whether the whole image's adult level is asked for: the adult path on a root made of
    existing captions, where no image query carries the field (MGBC 0034)."""
    return bool(controls.get("adult")) and controls["root"] == "text"


@node(outputs=["request"])
def image_level_request(image: dict, patch, controls: dict) -> dict:
    return specs.image_level_request(image["key"], patch, controls)


@node(outputs=["root"])
def with_level(root: dict, level: str) -> dict:
    """The root with the level call's reply beside it: the image query's ``raw`` carries the
    field on the query root; here MGBC reads the reply from the job's recorded calls."""
    return {**root, "level": level}


@node(outputs=["records"])
def first_record(root: dict) -> list:
    return [root]


# ---- given elements ----------------------------------------------------------------------------


def given_records(elements) -> list[dict]:
    """The records of elements given with their boxes before the graph is built (writing found
    by another pass, each with its carrier's box): each a vertex of its own, described as given.
    An element is ``{"text", "box", "descs"}``: its name; ``[left, top, right, bottom]``
    relative to the image; descriptions as a record's (``[text, label, [entity_id, ...]]``), at
    at least one. Ids as detection numbers instances: the name alone when one element has it,
    ``<name>_<k>`` when several do. A given record carries ``given``; one whose element said
    ``"extra": True`` carries that too (MGBC 0059: kept only where no detected box is the same)."""
    items = [
        (
            str(e["text"]).strip(),
            [float(v) for v in e["box"]],
            [[str(d[0]), d[1], list(d[2])] for d in e["descs"]],
        )
        for e in elements or []
    ]
    count: dict[str, int] = {}
    for text, _, _ in items:
        count[text] = count.get(text, 0) + 1
    out, had = [], {}
    for e, (text, box, descs) in zip(elements or [], items):
        if (
            not text
            or len(box) != 4
            or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
            or not descs
            or any(not d[0] or d[1] not in DESC_LABELS for d in descs)
        ):
            raise ValueError(
                "a given element is {'text', 'box': [left, top, right, bottom] in the image, "
                "'descs': [[text, label, []], ...], at least one}: " + repr(e)
            )
        had[text] = had.get(text, 0) + 1
        entity_id = text if count[text] == 1 else f"{text}_{had[text] - 1}"
        out.append(
            {**record([[entity_id, "entity", text]], [*box, None], descs, []), "given": True,
             **({"extra": True} if e.get("extra") else {})}
        )
    return out


@node(outputs=["root", "given"])
def give_elements(root: dict, elements) -> tuple[dict, list]:
    """The root with the given elements as its children in place of any of its own named like
    them (the given ones stand for those, and are not detected), and their records."""
    given = given_records(elements)
    named = {singular(g["ids"][0][2]) for g in given}
    children = [list(c) for c in root["children"] if singular(c[2]) not in named]
    return {**root, "children": [*children, *[g["ids"][0] for g in given]]}, given



def same_box(a: list, b: list) -> bool:
    """Two boxes name one thing: half their union in common, or one all but inside the other and
    no larger than 1.5 times it."""
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    if not union:
        return False
    small, large = min(area_a, area_b), max(area_a, area_b)
    return inter / union >= 0.5 or (inter / small >= 0.8 and large <= 1.5 * small)


@node(outputs=["records"])
def add_given(records: list, given: list) -> list:
    """The given elements' records after the root's."""
    return [*records, *given]


@node(outputs=["records"])
def prune_extras(records: list) -> list:
    """The records without the ``extra`` given ones an entity of any round has the same box as
    (MGBC 0059: interface writing that names what an entity already names is dropped, and gone
    from the root's children too)."""
    found = [r["box"][:4] for r in records if r.get("box") and not r.get("given")]

    def same(r: dict) -> bool:  # an extra given one that names an entity's box
        return bool(r.get("given") and r.get("extra") and any(same_box(r["box"][:4], b) for b in found))

    kept = [r for r in records[1:] if not same(r)]
    gone = [r["ids"][0][0] for r in records[1:] if same(r)]
    still = {r["ids"][0][0] for r in kept}  # a text vertex may share a dropped one's name: it stays
    return records if len(kept) == len(records) - 1 else [
        {**records[0], "children": [c for c in records[0].get("children") or [] if c[0] not in gone or c[0] in still]},
        *kept]
