"""The ``api`` entry of the ``vlm`` slot: Togeari's web-call engine per endpoint, speaking a
chat protocol.

Settings: ``protocol`` (``"openai"`` or ``"anthropic"``), ``flavour`` (OpenAI-compatible
servers: ``vllm``, ``sglang``, ``llama.cpp``, ``openai``, ``openrouter``), ``model``,
``sampling`` (extra body fields), ``structured`` (``grammar``: the request's JSON schema goes to
the server; ``kohaku``: to a vLLM server's KohakuvLLM grammar logits processor, served with
``--logits-processors kohakuvllm.grammar:JsonSchemaLogits``; ``prompt``: the prompt alone asks
for the JSON), ``endpoints``: a list of
``{"base_url", "max_inflight" (32), "rate" (requests per second, or ``[rate, burst]``),
"api_key_env", "headers"}``; ``timeout_s`` (600), ``connect_timeout_s`` (10), ``health_path``,
``metrics`` (``"vllm"``: the server's running and waiting counts in the unit's load report).
``pin_slots`` (False): a llama.cpp server decodes several times slower when its busy slots
are not next to each other, so every request names the slot it uses (``id_slot``, 0 to the
endpoint's ``max_inflight`` minus one; one request in flight on each). One pinned endpoint a
server: two would name the same slots.
"""

import asyncio
import os
import re

import httpx
from togeari.adapters.http import HttpRequest
from togeari.engines.web import WebCallEngine

from kohakugbc.engines.registry import Slot, entry
from kohakugbc.engines.vlm import protocols


class ChatAdapter:
    """The ``chat`` node's request as an HTTP request of the protocol; the reply as text."""

    protocols = {"http"}
    light = True

    def __init__(
        self,
        protocol: str,
        model: str,
        flavour: str = "vllm",
        sampling=None,
        structured: str = "grammar",
        slots=None,
    ):
        if structured not in STRUCTURED:
            raise ValueError(f"structured {structured!r}: one of {STRUCTURED}")
        self.path, self.build, self.read = protocols.PROTOCOLS[protocol]
        self.model, self.flavour = model, flavour
        self.sampling = dict(sampling or {})
        self.grammar = structured != "prompt"
        self.kohaku = structured == "kohaku"
        self.slots = list(slots or [])  # the SlotEngines whose slot a request names; none: plain

    def check(self, signature) -> list[str]:
        return []

    def prepare(self, inputs: dict, protocol: str) -> HttpRequest:
        request = inputs["request"]
        body = self.build(
            request, self.model, self.flavour, self.sampling, self.grammar, self.kohaku
        )
        request = HttpRequest(
            "POST", self.path, json=body, headers={"X-GBC-Request": protocols.request_id(request)}
        )
        return Slotted(request, self.slots) if self.slots else request

    def decode(self, raw, protocol: str) -> str:
        return self.read(raw.json())


class SlotEngine(WebCallEngine):
    """A web-call engine for a llama.cpp server, which decodes several times slower when its
    busy slots are not next to each other: a connection is a pool (``pool_size`` 1), and while
    a request is in flight the pool holding it is found by its task, so that the request can
    name the server slot it uses (``Slotted``)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **{**kwargs, "pool_size": 1})
        self.held: dict[asyncio.Task, int] = {}

    def _acquire(self):
        pool = super()._acquire()
        self.held[asyncio.current_task()] = self.pools.index(pool)
        return pool

    def _release(self, pool) -> None:
        super()._release(pool)
        self.held.pop(asyncio.current_task(), None)


class Slotted:
    """An ``HttpRequest`` as the web engine reads it (``method``, ``path``, ``json``, ``body``,
    ``headers``), the body's ``id_slot`` read when the request is sent: the slot of the engine
    holding the sending task; none outside an engine."""

    def __init__(self, request: HttpRequest, engines: list[SlotEngine]):
        self.method, self.path = request.method, request.path
        self.body, self.headers = request.body, request.headers
        self.plain, self.engines = request.json, engines

    @property
    def json(self) -> dict:
        task = asyncio.current_task()
        slot = next((engine.held[task] for engine in self.engines if task in engine.held), None)
        return {**self.plain, "id_slot": slot} if slot is not None else self.plain


STRUCTURED = ("grammar", "prompt", "kohaku")
METRIC = re.compile(r"^vllm:num_requests_(running|waiting)\{[^}]*\}\s+([0-9.eE+-]+)", re.M)


def vllm_metrics(base_url: str):
    """A load probe reading vLLM's Prometheus counters of running and waiting requests."""
    root = base_url.rstrip("/").removesuffix("/v1")

    def probe() -> dict:
        text = httpx.get(root + "/metrics", timeout=2.0).text
        out = {"running": 0.0, "waiting": 0.0}
        for name, value in METRIC.findall(text):
            out[name] += float(value)
        return out

    return probe


def _headers(endpoint: dict, protocol: str) -> dict:
    headers = dict(endpoint.get("headers") or {})
    env = endpoint.get("api_key_env")
    if env:
        key = os.environ[env]
        if protocol == "anthropic":
            headers.setdefault("x-api-key", key)
            headers.setdefault("anthropic-version", "2023-06-01")
        else:
            headers.setdefault("Authorization", f"Bearer {key}")
    return headers


@entry("vlm", "api")
def api(settings: dict, shared: dict) -> Slot:
    protocol = settings.get("protocol", "openai")
    if protocol not in protocols.PROTOCOLS:
        raise ValueError(f"protocol {protocol!r}: one of {sorted(protocols.PROTOCOLS)}")
    pin, units = bool(settings.get("pin_slots", False)), []
    for i, endpoint in enumerate(settings["endpoints"]):
        rate = endpoint.get("rate")
        probe = None
        if settings.get("metrics") == "vllm":
            probe = vllm_metrics(endpoint["base_url"])
        units.append(
            (SlotEngine if pin else WebCallEngine)(
                endpoint["base_url"].rstrip("/"),
                max_inflight=int(endpoint.get("max_inflight", 32)),
                rate=tuple(rate) if isinstance(rate, list) else rate,
                headers=_headers(endpoint, protocol),
                timeout_s=float(settings.get("timeout_s", 600)),
                connect_timeout_s=float(settings.get("connect_timeout_s", 10)),
                health_path=settings.get("health_path"),
                load_probe=probe,
                name=endpoint.get("name", f"api-{i}"),
            )
        )
    adapter = ChatAdapter(
        protocol,
        settings["model"],
        settings.get("flavour", "vllm"),
        settings.get("sampling"),
        settings.get("structured", "grammar"),
        slots=units if pin else None,
    )
    return Slot(units=units, adapter=adapter, lane=dict(settings.get("lane") or {}))
