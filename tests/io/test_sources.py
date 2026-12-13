"""The ``trace`` source reads the controls a job was given as the job wrote them: the PoC's digit
strings as numbers, a machine's own numbers and words as they are (an MGBC bundle; MGBC 0033)."""

import json

from kohakugbc.io.sources import TraceJobs


def test_a_trace_jobs_controls_keep_their_types(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({}), encoding="utf-8")
    controls = {"root": "query", "max_nodes": 20, "strict_ask": True}
    job = {"key": "a", "image": "pic.png", "inputs": {"controls": controls}}
    (tmp_path / "jobs.jsonl").write_text(json.dumps(job) + "\n", encoding="utf-8")
    item = next(iter(TraceJobs(str(tmp_path))))
    assert item.inputs["controls"] == controls
    assert item.inputs["image"] == {"path": str(tmp_path / "pic.png"), "key": "a"}
