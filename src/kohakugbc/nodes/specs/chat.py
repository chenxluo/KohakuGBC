"""VLM requests: what each model node asks, as a protocol-neutral request.

A request is ``{"key", "system", "query", "images", "schema", "max_tokens", "temperature"}``:
``images`` is a list of ``[label, picture]`` (a label text before the image, or None; the
picture ``{"jpeg", "size"}`` as ``kohakugbc.nodes.images.encode`` makes it, None for an empty
crop), ``schema`` the name of a JSON schema in ``specs/schemas``. Protocols turn it into a
server's request (``kohakugbc.engines.vlm``). The prompts are the PoC's JSON prompt sets
(``specs/prompts``): ``json``, ``json_leafcap`` (entity replies that caption their features),
``json_batch``, ``coverage``, ``seeded``.
"""

import copy
import json
from functools import cache
from pathlib import Path

from kohakugbc.nodes.specs import trace
from kohakugbc.nodes.text import singular

HERE = Path(__file__).parent
TEMPERATURE = 0.1
MAX_TOKENS = {"image_query": 1024, "entity": 512, "relation": 1024, "composition": 1024}
# the image query under ``photo_axes``: its reply carries the photographic block too (about 130
# tokens; 667 was the most a root replied on 557 probe pictures)
PHOTO_MAX_TOKENS = 1280


@cache
def prompt(spec: str, name: str) -> str:
    return (HERE / "prompts" / spec / f"{name}.txt").read_text(encoding="utf-8")


@cache
def schema(name: str) -> dict:
    return json.loads((HERE / "schemas" / name).read_text(encoding="utf-8"))


PERSON_RULE = (
    'For each element in "elements", set "person" to true when it names a person or humanoid '
    "character (including proper names and roles such as warrior, mermaid, fairy, knight or idol), "
    "and false for everything else (clothing, body parts, objects, animals, background, text). "
    "Never omit an element because of this field."
)


@cache
def _with_person(name: str) -> dict:
    """A root element schema with a required ``person`` boolean on each element (MGBC 0035)."""
    s = copy.deepcopy(schema(name))
    item = s["properties"]["elements"]["items"]
    item["properties"]["person"] = {"type": "boolean"}
    if "person" not in item["required"]:
        item["required"].append("person")
    return s


ENGLISH_RULE = (
    'For each element, also give "name_en": the same object in English, because the detector is '
    "asked in English. A common noun or a short noun phrase of one to four words, in lowercase "
    "and without articles, as many in number as the name (\"woman\", \"concrete wall\", "
    "\"broadleaf trees\"). When the captions are written in English, name_en is the name itself."
)


REFERENCE_RULE = (
    "An earlier description of this picture is given below. It may be in another language and may be "
    "wrong or incomplete: describe what you see, write in English, and take from it only what the "
    "picture shows.\nReference description:\n{description}"
)


def _with_english(name) -> dict:
    """A root element schema with a required ``name_en`` string on each element (MGBC 0041);
    ``name`` is a schema's name or a schema already extended."""
    s = copy.deepcopy(name if isinstance(name, dict) else schema(name))
    item = s["properties"]["elements"]["items"]
    item["properties"]["name_en"] = {"type": "string", "minLength": 1, "maxLength": 60}
    if "name_en" not in item["required"]:
        item["required"].append("name_en")
    return s


def request(key: str, system, query: str, images: list, schema_name, max_tokens: int) -> dict:
    return {
        "key": key,
        "system": system,
        "query": query,
        "images": images,
        "schema": schema_name,
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
    }


def prompt_set(controls: dict) -> str:
    """The prompt set of the four GBC queries: leaf captions from the parent need entity replies
    that caption their features."""
    return "json_leafcap" if controls["leaf_caption"] == "parent" else "json"


# ---- root --------------------------------------------------------------------------------------


def _with_photo(name) -> dict:
    """A root schema with a required ``photography`` object (MGBC 0053): what the picture was made
    as and its camera, optics, light, colour and medium, beside the captions; ``name`` as in
    ``_with_english``."""
    s = copy.deepcopy(name if isinstance(name, dict) else schema(name))
    s["properties"]["photography"] = schema("photo_axes.json")
    if "photography" not in s["required"]:
        s["required"].append("photography")
    return s


def image_query(image_key: str, hint: list[str], patch, controls: dict, reference: str | None = None) -> dict:
    """GBC's image query; with ``hint`` (``tag_hint``), the picture's tags close the prompt, as
    they do a seeded root's element query; with ``reference`` (``caption_hint``), its existing
    captions close it as the query's reference (MGBC 0048). With ``adult`` (MGBC 0024), the adult
    paragraph and the required ``adult`` field: an explicit picture's caption must not leave that
    content out. With ``photo_axes`` (MGBC 0053), the paragraph on the picture's making and
    photographic attributes and a required ``photography`` object beside the captions: one call
    for the captions and for them, where a picture of a mixed source would otherwise spend a
    call of its own to be told it is a render."""
    spec = prompt_set(controls)
    tag_line = f"\nTags: {', '.join(t.replace('_', ' ') for t in hint)}\n" if hint else ""
    ref_line = f"\n{REFERENCE_RULE.format(description=reference.strip())}\n" if reference else ""
    adult = bool(controls.get("adult"))
    pmark = bool(controls.get("person_mark"))
    photo = bool(controls.get("photo_axes"))
    system = prompt(spec, "system_image")
    if pmark:
        system += "\n\n" + PERSON_RULE
    if adult:
        system += "\n\n" + prompt(spec, "adult") + "\n\n" + prompt(spec, "adult_image")
    if photo:  # of no prompt set in particular: the paragraph never goes to an entity
        system += "\n\n" + prompt("json", "photo_axes")
    base_schema = "image_adult.json" if adult else "image.json"
    if pmark:
        base_schema = _with_person(base_schema)
    if photo:
        base_schema = _with_photo(base_schema)
    return request(
        trace.vlm_key("image_query", spec, image_key, **({"tag_hint": True} if hint else {}),
                      **({"caption_hint": True} if reference else {}),
                      **({"adult": True} if adult else {}),
                      **({"person_mark": True} if pmark else {}),
                      **({"photo_axes": True} if photo else {})),
        system,
        prompt(spec, "query_image") + tag_line + ref_line,
        [[None, patch]],
        base_schema,
        PHOTO_MAX_TOKENS if photo else MAX_TOKENS["image_query"],
    )


def image_level_request(image_key: str, patch, controls: dict) -> dict:
    """One short call for a picture rooted in existing captions on the adult path: the whole
    image's ``adult`` field and nothing else. Its caption is the old one's and is not written
    again; the image query that carries the field on the query root is never made (MGBC 0034)."""
    spec = prompt_set(controls)
    return request(
        trace.vlm_key("image_level", spec, image_key, adult=True),
        prompt(spec, "adult") + "\n\n" + prompt(spec, "adult_level"),
        prompt(spec, "query_level"),
        [[None, patch]],
        "adult.json",
        256,
    )


def seed_elements(image_key: str, captions: dict, tags: list[str], patch, controls: dict) -> dict:
    """The objects named by existing captions; with ``patch``, only those visible in it."""
    source = "text" if patch is None else "image"
    tag_line = f"\nTags: {', '.join(t.replace('_', ' ') for t in tags)}\n" if tags else ""
    image_line = (
        "\nOnly list objects that are visible in the attached image.\n" if patch is not None else ""
    )
    query = (
        prompt("seeded", "query_elements")
        .replace("{description}", (captions.get("detail") or "").strip())
        .replace("{brief}", (captions.get("short") or "").strip())
        .replace("{tag_line}", tag_line)
        .replace("{image_line}", image_line)
    )
    pmark = bool(controls.get("person_mark"))
    english = bool(controls.get("english_names"))
    system = prompt("seeded", "system_elements").replace(
        "{max_elements}", str(controls["max_top_level"])
    )
    if pmark:
        system += "\n\n" + PERSON_RULE
    if english:
        system += "\n\n" + ENGLISH_RULE
    key = trace.vlm_key(
        "seed_elements", "seeded", image_key, source=source, tag_hint=controls["tag_hint"],
        **({"person_mark": True} if pmark else {}),
        **({"english_names": True} if english else {}),
    )
    images = [] if patch is None else [[None, patch]]
    schema_ = _with_person("seed_elements.json") if pmark else "seed_elements.json"
    return request(
        key, system, query, images,
        _with_english(schema_) if english else schema_, 400,
    )


def coverage(image_key: str, labels: list[str], patch, controls: dict) -> dict:
    query = prompt("coverage", "query_coverage").format(
        ", ".join(f"[{t}]" for t in labels), controls["coverage_max_new"]
    )
    return request(
        trace.vlm_key("coverage", "coverage", image_key, labels=list(labels)),
        prompt("coverage", "system_coverage"),
        query,
        [[None, patch]],
        None,
        400,
    )


# ---- regions -----------------------------------------------------------------------------------


def entity(image_key: str, region: dict, patch, controls: dict) -> dict:
    spec = prompt_set(controls)
    text = singular(region["text"])
    adult = bool(controls.get("adult"))
    frame = "" if not controls.get("no_frame") else "_object"
    system = prompt(spec, f"system_entity{frame}")
    if adult:
        system += "\n\n" + prompt(spec, "adult")
    return request(
        trace.vlm_key(
            "entity", spec, image_key, entity=region["id"], box=trace.box_key(region["box"]),
            **({"adult": True} if adult else {}), **({"no_frame": True} if frame else {}),
        ),
        system,
        prompt(spec, f"query_entity{frame}").format(text, text),
        [[None, patch]],
        "entity_leafcap.json" if spec == "json_leafcap" else "entity.json",
        MAX_TOKENS["entity"],
    )


def entity_batch(image_key: str, regions: list[dict], patches: list) -> dict:
    """Several regions in one request, each image after its label."""
    images = [
        [f"Region {k}: '{singular(r['text'])}'", patch]
        for k, (r, patch) in enumerate(zip(regions, patches), start=1)
    ]
    key = trace.vlm_key(
        "entity_batch",
        "json_batch",
        image_key,
        regions=[[r["id"], trace.box_key(r["box"])] for r in regions],
    )
    return request(
        key,
        prompt("json_batch", "system_entity_batch"),
        f"Analyze each of the {len(regions)} regions.",
        images,
        "entity_batch.json",
        400 * len(regions),
    )


# ---- relations ---------------------------------------------------------------------------------


def relation(
    image_key: str, vertex_id: str, box, entities: list, count: int, patch, controls: dict
) -> dict:
    """Relations among ``[[id, text], ...]`` asked on the crop of the vertex's box (boxes widen
    as regions join, so the box is part of what is asked)."""
    spec = prompt_set(controls)
    to_relate = ", ".join(f"[{text}]" for _, text in entities)
    adult = bool(controls.get("adult"))
    system = prompt(spec, "system_relation")
    if adult:
        system += "\n\n" + prompt(spec, "adult")
    key = trace.vlm_key(
        "relation", spec, image_key, vertex=vertex_id, box=trace.box_key(box), entities=entities,
        **({"adult": True} if adult else {}),
    )
    return request(
        key,
        system,
        prompt(spec, "query_relation").format(count, to_relate),
        [[None, patch]],
        "relation.json",
        MAX_TOKENS["relation"],
    )


def composition(
    image_key: str,
    names: list,
    text: str,
    parts: list,
    boxes: list,
    node_texts: list,
    hints: list,
    patch,
    controls: dict,
) -> dict:
    """The composition of ``parts`` ``[[id, text], ...]`` with their ``boxes`` on the annotated
    crop of their union; ``names`` are the composition's ids, the asked one first."""
    spec = prompt_set(controls)
    query = prompt(spec, "query_composition").format(
        f"{len(parts)} {text}",
        text,
        ", ".join(node_texts),
        "\n".join("- " + h for h in hints),
    )
    adult = bool(controls.get("adult"))
    system = prompt(spec, "system_composition")
    if adult:
        system += "\n\n" + prompt(spec, "adult")
    return request(
        trace.vlm_key(
            "composition",
            spec,
            image_key,
            entity=names,
            parts=parts,
            boxes=[trace.box_key(b) for b in boxes],
            **({"adult": True} if adult else {}),
        ),
        system,
        query,
        [[None, patch]],
        "composition.json",
        MAX_TOKENS["composition"],
    )
