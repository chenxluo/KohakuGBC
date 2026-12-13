"""``strict_ask``: a VLM request that fails fails the job instead of answering an empty reply the
graph reads (a silent degradation: fewer vertices, the job still done); off, as before. And the
machine builder's ``wrap`` hook, where a layer goes around a slot's units or its adapter before the
lanes are made (MGBC's reply recording and replay; MGBC 0033)."""

from pathlib import Path

import pytest
from kohakunode.errors import NodeFailure
from PIL import Image

from kohakugbc.machine import build_parts
from kohakugbc.nodes.rounds import AskFailed
from kohakugbc.program import reference
from kohakugbc.program.controls import complete

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "traces"


class Failing:
    """A VLM that fails every request."""

    def chat(self, request):
        raise ConnectionError("the endpoint is down")


def job(tmp_path, **controls):
    png = tmp_path / "pic.png"
    Image.new("RGB", (256, 256), "white").save(png)
    return {"image": {"path": str(png), "key": "pic"}, "controls": {"root": "query", **controls}}


def test_a_failed_request_fails_a_strict_job_and_empties_a_plain_one(tmp_path):
    with pytest.raises(NodeFailure) as failed:
        reference.run(job(tmp_path, strict_ask=True), Failing())
    assert isinstance(failed.value.__cause__, AskFailed)
    assert "chat: ConnectionError: the endpoint is down" in str(failed.value)
    assert reference.run(job(tmp_path), Failing())["graph"] is None  # as before: nothing described
    assert complete({})["strict_ask"] is False
    with pytest.raises(ValueError, match="unknown control"):
        complete({"strict": True})


class Tagged:
    """A unit around the engine's own, as a recording layer is: the engine's name and all."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)


def test_build_parts_shows_its_slots_to_wrap_before_the_lanes_are_made():
    def wrap(slots):
        slots["vlm"].units = [Tagged(u) for u in slots["vlm"].units]

    replay = {"entry": "replay", "trace": str(FIXTURES / "text")}
    parts = build_parts({"engines": {"vlm": replay, "detect": replay, "embed": replay}}, wrap=wrap)
    assert all(isinstance(u, Tagged) for u in parts.lanes["vlm"].units)
    assert not any(isinstance(u, Tagged) for u in parts.lanes["detect"].units)
