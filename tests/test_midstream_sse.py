"""Verify SGLang plugin mid-generation SSE `stream_update` + `final` framing."""
import asyncio
import json
from types import SimpleNamespace
import pytest

pydantic = pytest.importorskip("pydantic")
from pydantic import BaseModel
from xmonitor_sglang import plugin as sp


def test_plugin_mid_generation_sse_streaming():
    class DummyStreamResp(BaseModel):
        id: str
        created: int
        choices: list
        model: str

    sp._patch_protocol_model(DummyStreamResp)
    proto_mod = SimpleNamespace(ChatCompletionStreamResponse=DummyStreamResp)

    class FakeTM:
        async def generate_request(self, *_args, **_kwargs):
            yield {"text": "tok1", "meta_info": {"id": "req-live-1"}}
            yield {"text": "tok2", "meta_info": {"id": "req-live-1", "x_monitor": {"event_type": "stream_update", "token_index": 4, "risk_prob": 0.12}}}
            yield {"text": "tok3", "meta_info": {"id": "req-live-1", "x_monitor": {"event_type": "stream_update", "token_index": 8, "risk_prob": 0.67}}}
            yield {"text": "tok4", "meta_info": {"id": "req-live-1", "x_monitor": {"event_type": "final", "token_index": 12, "risk_prob": 0.71}}}

    sp._wrap_generate_request_cls(FakeTM)
    tm = FakeTM()

    async def _run():
        cap = {"x_monitor": None, "id": None, "pending": []}
        tok = sp._XMONITOR_STREAM_CAPTURE.set(cap)
        emitted = []
        try:
            async for item in tm.generate_request():
                while cap["pending"]:
                    emitted.append(sp._make_xmonitor_sse_chunk(proto_mod, SimpleNamespace(model="qwen"), cap, payload=cap["pending"].pop(0)))
                emitted.append(f"data: {json.dumps({'delta': item['text']})}\n\n")
            if cap["x_monitor"] is not None:
                emitted.append(sp._make_xmonitor_sse_chunk(proto_mod, SimpleNamespace(model="qwen"), cap))
            emitted.append("data: [DONE]\n\n")
        finally:
            sp._XMONITOR_STREAM_CAPTURE.reset(tok)
        return emitted

    chunks = asyncio.run(_run())
    xm_chunks = [json.loads(c[6:])["x_monitor"] for c in chunks if '"x_monitor"' in c]
    assert [x["event_type"] for x in xm_chunks] == ["stream_update", "stream_update", "final"]
    assert [x["token_index"] for x in xm_chunks] == [4, 8, 12]
    assert chunks[-1].strip() == "data: [DONE]"
