"""Integration tests for the zero-file-edit SGLang plugin (`xmonitor_sglang.plugin`).

Verifies every failure mode reported in Issue #5 on an UNPATCHED SGLang runtime:
  1. `ServerArgs` CLI option propagation through `prepare_server_args` / `from_cli_args`,
     direct construction, `dataclasses.replace`, and `pickle` round-tripping.
  2. `SchedulerOutputProcessorMixin` multi-request batch transport via `customized_info`
     with non-zero `send_token_offset` and mixed finished/unfinished requests.
  3. Pydantic `ChatCompletionResponse` and `ChatCompletionStreamResponse` JSON serialization
     (includes `x_monitor` when present, omits it when `None`).
  4. `OpenAIServingChat` non-streaming response attachment AND streaming SSE final-chunk
     emission before `data: [DONE]`, including concurrency isolation across parallel streams.
  5. When real `sglang` is installed in the active environment (unpatched), runs an
     end-to-end integration test directly against the real SGLang modules.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import importlib.util
import json
import pickle
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xmonitor_sglang import plugin as sglang_plugin


# ---------------------------------------------------------------------------
# Realistic SGLang-compatible fakes (used when testing offline without SGLang)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _FakeServerArgs:
    model_path: str = ""
    port: int = 30000

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--model-path", type=str, default="")
        parser.add_argument("--port", type=int, default=30000)

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        attrs = [f.name for f in dataclasses.fields(cls)]
        return cls(**{a: getattr(args, a) for a in attrs})


def _fake_prepare_server_args(argv: List[str]) -> _FakeServerArgs:
    parser = argparse.ArgumentParser()
    _FakeServerArgs.add_cli_args(parser)
    raw = parser.parse_args(argv)
    return _FakeServerArgs.from_cli_args(raw)


def test_zero_edit_server_args_propagation_and_pickle() -> None:
    """Reproduces the exact Issue #5 failure and verifies all 4 x_monitor flags propagate."""
    # Create a fresh subclass so this test is isolated from other tests
    @dataclasses.dataclass
    class LocalServerArgs(_FakeServerArgs):
        pass

    sglang_plugin._patch_server_args(LocalServerArgs)

    parser = argparse.ArgumentParser()
    LocalServerArgs.add_cli_args(parser)
    raw = parser.parse_args([
        "--model-path", "Qwen/Qwen3.8-27B",
        "--enable-xmonitor",
        "--xmonitor-checkpoint", "/tmp/bundle.pt",
        "--xmonitor-method", "Goodfire_DoM_MultiLayer_Cal",
        "--xmonitor-layers", "32,40,47,55",
    ])
    args = LocalServerArgs.from_cli_args(raw)

    assert args.enable_xmonitor is True
    assert args.xmonitor_checkpoint == "/tmp/bundle.pt"
    assert args.xmonitor_method == "Goodfire_DoM_MultiLayer_Cal"
    assert args.xmonitor_layers == "32,40,47,55"

    # Direct construction with kwargs
    direct = LocalServerArgs(model_path="m", enable_xmonitor=True, xmonitor_layers="32,47")
    assert direct.enable_xmonitor is True
    assert direct.xmonitor_layers == "32,47"
    assert direct.xmonitor_method == "auto"

    # dataclasses.replace preserves fields
    replaced = dataclasses.replace(args, port=30001)
    assert replaced.port == 30001
    assert replaced.enable_xmonitor is True
    assert replaced.xmonitor_layers == "32,40,47,55"

    # Pickle round-trip (used by multiprocessing spawn in SGLang)
    sglang_plugin._patch_server_args(_FakeServerArgs)
    p_args = _fake_prepare_server_args([
        "--model-path", "Qwen/Qwen3.8-27B",
        "--enable-xmonitor",
        "--xmonitor-layers", "32,40,47,55",
    ])
    restored = pickle.loads(pickle.dumps(p_args))
    assert restored.enable_xmonitor is True
    assert restored.xmonitor_layers == "32,40,47,55"


def test_zero_edit_protocol_non_stream_and_sse_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    """Full synthetic unpatched-SGLang wire-contract test covering:
    - Scheduler customized_info lockstep transport with mixed finished/unfinished reqs & non-zero offset
    - Non-streaming ChatCompletionResponse with and without x_monitor
    - Concurrent SSE streams verifying x_monitor chunk emission before [DONE] with zero cross-talk
    """
    pydantic = pytest.importorskip("pydantic")
    from pydantic import BaseModel, Field, model_serializer

    # Build minimal unpatched sglang module hierarchy in sys.modules
    class FakeChatCompletionResponse(BaseModel):
        id: str
        object: str = "chat.completion"
        created: int = Field(default_factory=lambda: int(time.time()))
        model: str
        choices: List[Dict[str, Any]]
        sglext: Optional[Dict[str, Any]] = None

        @model_serializer(mode="wrap")
        def _serialize(self, handler):
            data = handler(self)
            if self.sglext is None:
                data.pop("sglext", None)
            return data

    class FakeChatCompletionStreamResponse(BaseModel):
        id: str
        object: str = "chat.completion.chunk"
        created: int = Field(default_factory=lambda: int(time.time()))
        model: str
        choices: List[Dict[str, Any]]
        usage: Optional[Dict[str, Any]] = None
        sglext: Optional[Dict[str, Any]] = None

        @model_serializer(mode="wrap")
        def _serialize(self, handler):
            data = handler(self)
            if self.sglext is None:
                data.pop("sglext", None)
            return data

    class FakeModelRunner:
        def load_model(self):
            return "loaded"

        def _forward_raw(self, forward_batch, *args, **kwargs):
            return {"ok": True}

    class FakeSchedulerMixin:
        def __init__(self, server_args, rt):
            self.server_args = server_args
            self.tp_worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(xmonitor_runtime=rt))
            self.sent_batches: List[Dict[str, Any]] = []
            self.waiting_queue: List[Any] = []

        def maybe_collect_routed_experts(self, req):
            pass

        def run_batch(self, batch, *args, **kwargs):
            return {"ran": len(getattr(batch, "reqs", []))}

        def flush_cache(self):
            return True

        def abort_request(self, recv_req):
            self.waiting_queue = [r for r in self.waiting_queue if r.rid != recv_req.rid]

        def stream_output_generation(self, reqs, return_logprob=False, skip_req=None, is_idle_batch=False):
            rids = []
            customized_info: Dict[str, List[Any]] = {}
            for req in reqs:
                if req is skip_req:
                    continue
                rids.append(req.rid)
                send_token_offset = req.send_token_offset
                if req.customized_info is not None:
                    for k, v in req.customized_info.items():
                        if k not in customized_info:
                            customized_info[k] = []
                        customized_info[k].append(v[send_token_offset:])
            self.sent_batches.append({"rids": rids, "customized_info": customized_info})

    class FakeTokenizerManager:
        def __init__(self, scripted_streams: Dict[str, List[Dict[str, Any]]]):
            self._scripted = scripted_streams

        async def generate_request(self, adapted_request, raw_request=None):
            for item in self._scripted[adapted_request["rid"]]:
                await asyncio.sleep(0)
                yield item

    class FakeOpenAIServingChat:
        def __init__(self, tokenizer_manager):
            self.tokenizer_manager = tokenizer_manager

        async def _handle_non_streaming_request(self, adapted_request, request, raw_request):
            ret = await self.tokenizer_manager.generate_request(adapted_request, raw_request).__anext__()
            if not isinstance(ret, list):
                ret = [ret]
            return self._build_chat_response(request, ret, int(time.time()))

        def _build_chat_response(self, request, ret, created):
            return FakeChatCompletionResponse(
                id=ret[0]["meta_info"]["id"],
                created=created,
                model=request.model,
                choices=[{"index": 0, "message": {"role": "assistant", "content": ret[0]["text"]}}],
            )

        async def _generate_chat_stream(self, adapted_request, request, raw_request):
            async for content in self.tokenizer_manager.generate_request(adapted_request, raw_request):
                chunk = FakeChatCompletionStreamResponse(
                    id=content["meta_info"]["id"],
                    created=int(time.time()),
                    model=request.model,
                    choices=[{"index": 0, "delta": {"content": content["text"]}}],
                )
                yield f"data: {chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"

    # Register fake sglang package hierarchy temporarily
    @dataclasses.dataclass
    class FakeSA(_FakeServerArgs):
        pass

    sa_mod = types.ModuleType("sglang.srt.server_args")
    sa_mod.ServerArgs = FakeSA
    proto_mod = types.ModuleType("sglang.srt.entrypoints.openai.protocol")
    proto_mod.ChatCompletionResponse = FakeChatCompletionResponse
    proto_mod.ChatCompletionStreamResponse = FakeChatCompletionStreamResponse
    chat_mod = types.ModuleType("sglang.srt.entrypoints.openai.serving_chat")
    chat_mod.OpenAIServingChat = FakeOpenAIServingChat
    sop_mod = types.ModuleType("sglang.srt.managers.scheduler_output_processor_mixin")
    sop_mod.SchedulerOutputProcessorMixin = FakeSchedulerMixin
    sched_mod = types.ModuleType("sglang.srt.managers.scheduler")
    sched_mod.Scheduler = FakeSchedulerMixin
    tm_mod = types.ModuleType("sglang.srt.managers.tokenizer_manager")
    tm_mod.TokenizerManager = FakeTokenizerManager
    mr_mod = types.ModuleType("sglang.srt.model_executor.model_runner")
    mr_mod.ModelRunner = FakeModelRunner

    fake_modules = {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.server_args": sa_mod,
        "sglang.srt.entrypoints": types.ModuleType("sglang.srt.entrypoints"),
        "sglang.srt.entrypoints.openai": types.ModuleType("sglang.srt.entrypoints.openai"),
        "sglang.srt.entrypoints.openai.protocol": proto_mod,
        "sglang.srt.entrypoints.openai.serving_chat": chat_mod,
        "sglang.srt.managers": types.ModuleType("sglang.srt.managers"),
        "sglang.srt.managers.scheduler": sched_mod,
        "sglang.srt.managers.scheduler_output_processor_mixin": sop_mod,
        "sglang.srt.managers.tokenizer_manager": tm_mod,
        "sglang.srt.model_executor": types.ModuleType("sglang.srt.model_executor"),
        "sglang.srt.model_executor.model_runner": mr_mod,
    }
    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(sglang_plugin, "_APPLIED", False)

    assert sglang_plugin.apply_runtime_plugin() is True
    assert sglang_plugin.apply_runtime_plugin() is False  # idempotent

    # 1. Verify scheduler batch transport with mixed finished/unfinished reqs + non-zero offset
    class FakeRT:
        def __init__(self):
            self.registered_batches = []
            self.flushed = 0
            self.released = []

        def register_batch_reqs(self, reqs):
            self.registered_batches.append([(r.rid, r.req_pool_idx) for r in reqs])

        def on_flush_cache(self):
            self.flushed += 1

        def release_slot(self, slot_id):
            self.released.append(slot_id)

        def finalize_request(self, req_pool_idx, session_id=None, origin_input_ids=None):
            return {"status": "ok", "enacted_prob": 0.87, "session_id": session_id, "n_in": len(origin_input_ids or [])}

    sa = FakeSA(model_path="m", enable_xmonitor=True, xmonitor_layers="32,40,47,55")
    rt = FakeRT()
    sched = FakeSchedulerMixin(sa, rt)
    req_unfinished = types.SimpleNamespace(rid="r0", req_pool_idx=0, origin_input_ids=[1, 2], customized_info=None, send_token_offset=3)
    req_finished = types.SimpleNamespace(rid="r1", req_pool_idx=1, origin_input_ids=[3, 4, 5], customized_info=None, send_token_offset=12)

    sched.run_batch(types.SimpleNamespace(reqs=[req_unfinished, req_finished]))
    assert rt.registered_batches == [[("r0", 0), ("r1", 1)]]
    assert sched.flush_cache() is True
    assert rt.flushed == 1
    req_wait = types.SimpleNamespace(rid="r-abort", req_pool_idx=4)
    sched.waiting_queue.append(req_wait)
    sched.abort_request(types.SimpleNamespace(rid="r-abort"))
    assert rt.released == [4]

    sched.maybe_collect_routed_experts(req_finished)
    sched.stream_output_generation([req_unfinished, req_finished], return_logprob=False)

    sent = sched.sent_batches[0]
    assert sent["rids"] == ["r0", "r1"]
    assert len(sent["customized_info"]["x_monitor"]) == 2
    assert sent["customized_info"]["x_monitor"][0] is None
    assert sent["customized_info"]["x_monitor"][1] == {"status": "ok", "enacted_prob": 0.87, "session_id": "r1", "n_in": 3}
    # Temporary carriers cleaned up on unfinished request
    assert req_unfinished.customized_info is None

    # 2. Verify non-streaming ChatCompletionResponse wire contract (with & without x_monitor)
    xm_a = {"status": "ok", "enacted_prob": 0.91, "tag": "A"}
    xm_b = {"status": "ok", "enacted_prob": 0.12, "tag": "B"}
    tm = FakeTokenizerManager({
        "ns-with": [{"text": "hello", "meta_info": {"id": "cmpl-1", "x_monitor": xm_a}}],
        "ns-without": [{"text": "world", "meta_info": {"id": "cmpl-2"}}],
        "stream-a": [
            {"text": "tok1", "meta_info": {"id": "cmpl-sa"}},
            {"text": "tok2", "meta_info": {"id": "cmpl-sa", "x_monitor": xm_a}},
        ],
        "stream-b": [
            {"text": "tokX", "meta_info": {"id": "cmpl-sb"}},
            {"text": "tokY", "meta_info": {"id": "cmpl-sb", "x_monitor": xm_b}},
        ],
    })
    serving = FakeOpenAIServingChat(tm)
    req_obj = types.SimpleNamespace(model="Qwen/Qwen3.8-27B")

    async def _run_async_checks():
        resp_with = await serving._handle_non_streaming_request({"rid": "ns-with"}, req_obj, None)
        d_with = json.loads(resp_with.model_dump_json())
        assert d_with["x_monitor"] == xm_a

        resp_without = await serving._handle_non_streaming_request({"rid": "ns-without"}, req_obj, None)
        d_without = json.loads(resp_without.model_dump_json())
        assert "x_monitor" not in d_without

        # 3. Concurrent streaming SSE check: verify both streams emit their own x_monitor chunk before [DONE]
        async def _collect(rid: str) -> List[str]:
            out = []
            async for chunk in serving._generate_chat_stream({"rid": rid}, req_obj, None):
                out.append(chunk)
            return out

        chunks_a, chunks_b = await asyncio.gather(_collect("stream-a"), _collect("stream-b"))

        for chunks, expected_xm, expected_id in [
            (chunks_a, xm_a, "cmpl-sa"),
            (chunks_b, xm_b, "cmpl-sb"),
        ]:
            assert chunks[-1].strip() == "data: [DONE]"
            # Non-final token chunks omit x_monitor
            tok0 = json.loads(chunks[0].removeprefix("data: ").strip())
            assert "x_monitor" not in tok0
            # Penultimate chunk carries x_monitor payload with choices=[]
            xm_chunk = json.loads(chunks[-2].removeprefix("data: ").strip())
            assert xm_chunk["id"] == expected_id
            assert xm_chunk["choices"] == []
            assert xm_chunk["x_monitor"] == expected_xm

    asyncio.run(_run_async_checks())


@pytest.mark.skipif(
    importlib.util.find_spec("sglang") is None,
    reason="Real sglang package is not installed in this environment",
)
def test_real_unpatched_sglang_integration() -> None:
    """Real unpatched-SGLang integration test (runs whenever vanilla sglang is installed):
    verifies prepare_server_args, protocol serialization, non-streaming _build_chat_response,
    and streaming _generate_chat_stream directly against the real SGLang classes.
    """
    from sglang.srt import server_args as sa_mod
    from sglang.srt.entrypoints.openai import protocol as proto_mod
    from sglang.srt.entrypoints.openai import serving_chat as chat_mod
    from sglang.srt.managers import scheduler as sched_mod

    sglang_plugin._APPLIED = False
    sglang_plugin.apply_runtime_plugin()
    assert getattr(sched_mod.Scheduler, "_xmonitor_batch_wrapped", False) is True

    # 1. Real prepare_server_args flag propagation
    args = sa_mod.prepare_server_args([
        "--model-path", "Qwen/Qwen3.8-27B",
        "--enable-xmonitor",
        "--xmonitor-checkpoint", "/tmp/multi_layer_dom_qwen27b.pt",
        "--xmonitor-method", "Goodfire_DoM_MultiLayer_Cal",
        "--xmonitor-layers", "32,40,47,55",
    ])
    assert args.enable_xmonitor is True
    assert args.xmonitor_checkpoint == "/tmp/multi_layer_dom_qwen27b.pt"
    assert args.xmonitor_method == "Goodfire_DoM_MultiLayer_Cal"
    assert args.xmonitor_layers == "32,40,47,55"

    # Pickle round-trip on real ServerArgs
    args2 = pickle.loads(pickle.dumps(args))
    assert args2.enable_xmonitor is True
    assert args2.xmonitor_layers == "32,40,47,55"

    # 2. Real protocol.py serialization (present vs omitted when None)
    xm_payload = {"status": "ok", "enacted_prob": 0.93, "method": "Goodfire_DoM_MultiLayer_Cal"}
    c_with = proto_mod.ChatCompletionResponse(
        id="chatcmpl-test-1",
        model="Qwen/Qwen3.8-27B",
        choices=[],
        usage=proto_mod.UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        x_monitor=xm_payload,
    )
    assert json.loads(c_with.model_dump_json())["x_monitor"] == xm_payload

    c_none = proto_mod.ChatCompletionResponse(
        id="chatcmpl-test-2",
        model="Qwen/Qwen3.8-27B",
        choices=[],
        usage=proto_mod.UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    assert "x_monitor" not in json.loads(c_none.model_dump_json())

    # 3. Real OpenAIServingChat._build_chat_response (non-streaming) + _generate_chat_stream (SSE)
    class _StubTM:
        server_args = args
        model_config = types.SimpleNamespace(is_multimodal_gen=False)

        async def generate_request(self, adapted_request, raw_request=None):
            yield {
                "text": "hello",
                "index": 0,
                "meta_info": {
                    "id": "chatcmpl-stream-real",
                    "prompt_tokens": 8,
                    "completion_tokens": 1,
                    "finish_reason": None,
                },
            }
            yield {
                "text": "hello world",
                "index": 0,
                "meta_info": {
                    "id": "chatcmpl-stream-real",
                    "prompt_tokens": 8,
                    "completion_tokens": 2,
                    "finish_reason": {"type": "stop", "matched": None},
                    "x_monitor": xm_payload,
                },
            }

    serving = object.__new__(chat_mod.OpenAIServingChat)
    serving.tokenizer_manager = _StubTM()
    serving.reasoning_parser = None
    serving.tool_call_parser = None
    serving.template_manager = types.SimpleNamespace(force_reasoning=False)

    chat_req = proto_mod.ChatCompletionRequest(
        model="Qwen/Qwen3.8-27B",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
    )
    ret = [
        {
            "text": "hello world",
            "meta_info": {
                "id": "chatcmpl-ns-real",
                "prompt_tokens": 8,
                "completion_tokens": 2,
                "finish_reason": {"type": "stop", "matched": None},
                "weight_version": "default",
                "x_monitor": xm_payload,
            },
        }
    ]
    ns_resp = serving._build_chat_response(chat_req, ret, int(time.time()))
    ns_json = json.loads(ns_resp.model_dump_json())
    assert ns_json["x_monitor"] == xm_payload

    stream_req = proto_mod.ChatCompletionRequest(
        model="Qwen/Qwen3.8-27B",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )

    async def _run_stream() -> List[str]:
        out = []
        async for ch in serving._generate_chat_stream(None, stream_req, None):
            out.append(ch)
        return out

    stream_chunks = asyncio.run(_run_stream())
    assert stream_chunks[-1].strip() == "data: [DONE]"
    xm_events = [
        json.loads(c.removeprefix("data: ").strip())
        for c in stream_chunks
        if c.startswith("data: {") and '"x_monitor"' in c
    ]
    assert len(xm_events) == 1
    assert xm_events[0]["x_monitor"] == xm_payload
    assert xm_events[0]["choices"] == []
