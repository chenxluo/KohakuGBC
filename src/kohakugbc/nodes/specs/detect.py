"""Detector requests and the selection of their boxes.

A request is ``{"key", "texts", "box"}``: open-vocabulary texts to find in the crop of ``box``
(None: the whole image). The detector answers raw boxes in crop pixels: ``{"boxes": [[l, t, r,
b]], "scores": [s], "labels": [text index]}``. Selection is ml-gbc's ``DetectionTextInput
.select_bboxes`` per text, computed in float32 like torch and torchvision's CPU NMS, so the
boxes it keeps are bit for bit those ml-gbc keeps under the PoC's rule; MGBC 0064's
``keep_best_box`` (off by default) is the fork's own.
"""

import numpy as np

from kohakugbc.nodes import boxes as bx
from kohakugbc.nodes.specs import trace
from kohakugbc.nodes.text import is_person, singular

SCORE_THRESHOLD = 0.1
NMS_SINGLE, NMS_MULTIPLE = 0.05, 0.2
HIGH_CONF_TOLERANCE = 0.05
MIN_ABS_AREA = 5000
MAX_REL_AREA_ENTITY = 0.8


def _iou(a, b) -> float:
    inter = bx.overlap_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = bx.area(a) + bx.area(b) - inter
    return inter / union if union > 0.0 else 0.0


def request(image_key: str, box, texts: list[str]) -> dict:
    return {"key": trace.detect_key(image_key, box, texts), "texts": list(texts), "box": box}


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """torchvision's CPU ``nms``: indices kept, highest score first, IoU in float32."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(-scores, kind="stable")
    suppressed = np.zeros(len(boxes), dtype=bool)
    keep = []
    for n, i in enumerate(order):
        if suppressed[i]:
            continue
        keep.append(int(i))
        for j in order[n + 1 :]:
            if suppressed[j]:
                continue
            w = max(np.float32(0), min(x2[i], x2[j]) - max(x1[i], x1[j]))
            h = max(np.float32(0), min(y2[i], y2[j]) - max(y1[i], y1[j]))
            inter = w * h
            if float(inter / (areas[i] + areas[j] - inter)) > threshold:
                suppressed[j] = True
    return keep


def select(
    raw_boxes: list,
    raw_scores: list,
    width: int,
    height: int,
    single: bool,
    max_rel_area: float | None,
    topk: int,
    score: float = SCORE_THRESHOLD,
    nms_iou: float = NMS_MULTIPLE,
    nms_iou_single: float = NMS_SINGLE,
    drop_containers: bool = True,
    keep_best_box: bool = False,
    extra_topk: int | None = None,
    extra_score_ratio: float | None = None,
    single_area_rank: bool = False,
) -> list[list]:
    """The boxes one text keeps, relative to the crop, as ``[l, t, r, b, confidence]``: scores
    above ``score``, NMS at ``nms_iou`` (``nms_iou_single`` for a single object), a box that
    contains another dropped (``drop_containers``); the PoC's selection by default. With
    ``keep_best_box`` a single object keeps its best-scoring box though it holds other boxes,
    and those go instead (MGBC 0064)."""
    boxes = np.asarray(raw_boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(raw_scores, dtype=np.float32)

    # Score, then area thresholds (float32 against float32 thresholds, as torch compares)
    keep = scores > np.float32(score)
    boxes, scores = boxes[keep], scores[keep]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = area > np.float32(MIN_ABS_AREA)
    boxes, scores, area = boxes[keep], scores[keep], area[keep]
    if max_rel_area is not None:
        rel = area / np.float32(width * height)
        keep = rel < np.float32(max_rel_area)
        boxes, scores = boxes[keep], scores[keep]

    if drop_containers and keep_best_box and not single and len(boxes) >= 3:
        raw_order = np.argsort(-scores, kind="stable")
        rel = [
            [
                float(boxes[i, 0]) / width,
                float(boxes[i, 1]) / height,
                float(boxes[i, 2]) / width,
                float(boxes[i, 3]) / height,
                float(scores[i]),
            ]
            for i in raw_order
        ]
        pre_containers = set()
        for k, b in enumerate(rel):
            ba = bx.area(b)
            credible_cut = max(0.25, b[4] * 0.4)
            insiders = [
                o
                for m, o in enumerate(rel)
                if m != k
                and o[4] >= credible_cut
                and ba > 1.15 * bx.area(o)
                and bx.overlap_area(o, b) >= 0.85 * bx.area(o)
            ]
            if len(insiders) < 2:
                continue
            distinct: list[list] = []
            for o in insiders:
                if all(_iou(o, d) <= nms_iou for d in distinct):
                    distinct.append(o)
            if len(distinct) >= 2:
                pre_containers.add(k)
        if pre_containers:
            keep_idx = [int(raw_order[k]) for k in range(len(rel)) if k not in pre_containers]
            boxes, scores = boxes[keep_idx], scores[keep_idx]

    order = nms(boxes, scores, nms_iou_single if single else nms_iou)
    kept = [
        [
            float(boxes[i, 0]) / width,
            float(boxes[i, 1]) / height,
            float(boxes[i, 2]) / width,
            float(boxes[i, 3]) / height,
            float(scores[i]),
        ]
        for i in order
    ]

    # Drop boxes that contain another box (remove_inside=False). With keep_best_box (MGBC 0064,
    # 0066): a single object keeps its best box and drops the ones inside it; a set drops a box
    # as a container only when it holds a stronger/equal box or at least two credible boxes
    # (a true group container), and surviving boxes drop weaker boxes inside them.
    if drop_containers:
        if not keep_best_box:
            kept = [
                b
                for k, b in enumerate(kept)
                if not any(bx.inside(o, b) for m, o in enumerate(kept) if m != k)
            ]
        elif single:
            best = kept[0] if kept else None
            kept = [
                b
                for k, b in enumerate(kept)
                if b is best
                or not (
                    (best is not None and bx.inside(b, best))
                    or any(bx.inside(o, b) for m, o in enumerate(kept) if m != k)
                )
            ]
        else:
            containers = set()
            for k, b in enumerate(kept):
                insiders = [o for m, o in enumerate(kept) if m != k and bx.inside(o, b)]
                if not insiders:
                    continue
                credible_cut = max(0.25, b[4] * 0.4)
                if (
                    any(o[4] >= b[4] for o in insiders)
                    or sum(1 for o in insiders if o[4] >= credible_cut) >= 2
                ):
                    containers.add(k)
            surviving = [b for k, b in enumerate(kept) if k not in containers]
            kept = [
                b
                for k, b in enumerate(kept)
                if k not in containers
                and not any(s is not b and bx.inside(b, s) for s in surviving)
            ]

    # A single object keeps the boxes close to the best score; with single_area_rank (person
    # texts only), rank multiple credible candidates with a mild foreground-area preference so
    # tiny background bystanders do not beat the main subject.
    if single and kept:
        best = max(b[4] for b in kept)
        if single_area_rank:
            credible = [b for b in kept if b[4] >= max(0.45, best * 0.8)]
            if len(credible) >= 2:
                smaller = [b for b in credible if bx.area(b) < 0.85]
                pool = smaller or credible
                winner = max(
                    pool,
                    key=lambda b: b[4] * (min(max(bx.area(b), 1e-4), 0.60) ** 0.15),
                )
                kept = [winner]
            else:
                kept = [b for b in kept if best - b[4] < HIGH_CONF_TOLERANCE]
        else:
            kept = [b for b in kept if best - b[4] < HIGH_CONF_TOLERANCE]
    kept = sorted(kept, key=lambda b: b[4], reverse=True)
    if extra_topk is not None and extra_topk > topk and len(kept) > topk:
        extra_cut = max(0.5, kept[0][4] * (extra_score_ratio if extra_score_ratio is not None else 0.7))
        kept = kept[:topk] + [b for b in kept[topk:extra_topk] if b[4] >= extra_cut]
    elif len(kept) > topk:
        kept = kept[:topk]
    return kept


def children(
    raw: dict,
    size: list,
    request: dict,
    entities: list,
    parent_box,
    controls: dict,
    *,
    person_texts: set[str] | None = None,
):
    """The regions detection found: per entity ``[id, label, text]`` in order, its kept boxes
    as regions (``id`` numbered ``_0``, ``_1``, ... when there are several) in image
    coordinates."""
    width, height = size
    max_rel_area = None if parent_box is None else MAX_REL_AREA_ENTITY
    per_text: dict[int, tuple[list, list]] = {}
    for box, score, label in zip(raw["boxes"], raw["scores"], raw["labels"]):
        per_text.setdefault(label, ([], []))
        per_text[label][0].append(box)
        per_text[label][1].append(score)

    non_person_cap = controls.get("max_instances_non_person")
    found = {}
    for label, (raw_boxes, raw_scores) in per_text.items():
        entity_id, entity_label, text = entities[label]
        is_p = is_person(text) or (
            person_texts is not None
            and (text.lower() in person_texts or singular(text) in person_texts)
        )
        topk = (
            min(controls["max_instances_per_text"], non_person_cap)
            if non_person_cap is not None and not is_p
            else controls["max_instances_per_text"]
        )
        kept = select(
            raw_boxes,
            raw_scores,
            width,
            height,
            entity_label == "single",
            max_rel_area,
            topk,
            controls["box_score"],
            controls["nms_iou"],
            controls["nms_iou_single"],
            controls["drop_containers"],
            controls["keep_best_box"],
            extra_topk=controls.get("max_instances_person") if is_p else None,
            extra_score_ratio=controls.get("person_extra_score_ratio") if is_p else None,
            single_area_rank=bool(controls.get("single_area_rank")) if is_p else False,
        )
        if kept:
            found[text] = kept

    out = []
    for entity_id, _, text in entities:
        kept = found.get(text, [])
        for i, box in enumerate(kept):
            out.append(
                {
                    "id": entity_id if len(kept) == 1 else f"{entity_id}_{i}",
                    "text": text,
                    "box": bx.to_global(parent_box, box),
                }
            )
    return out
