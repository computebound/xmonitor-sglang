"""Out-of-tree SGLang Plugin for `x_monitor` Read-Only Internal-State Telemetry.

Supports BOTH modern SGLang's native `sglang.srt.plugins` entry-point loader
(`SGLANG_PLUGINS=xmonitor`) AND zero-file-edit runtime loading via `xmonitor-sglang serve`
(which injects `xmonitor/serving/_autoload` into `PYTHONPATH` with `XMONITOR_SGLANG_AUTOLOAD=1`
so every SGLang subprocess — HTTP server, Scheduler, TpModelWorker — loads the plugin cleanly
in memory without touching a single file in site-packages/sglang).
"""

from __future__ import annotations

import contextvars
import dataclasses
import logging
import time
from typing import Any, Dict, Optional

from xmonitor.kernels import steer_spec_cache_salt
from xmonitor.monitor import (
    describe_monitor_from_spec,
    extract_steering_vectors,
    filter_xmonitor_payload,
    load_monitor,
    parse_xsteer_request_spec,
)

logger = logging.getLogger(__name__)

_APPLIED = False

# Per-request async streaming collector so concurrent SSE streams never collide.
_XMONITOR_STREAM_CAPTURE: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "_xmonitor_stream_capture",
    default=None,
)

_XMONITOR_ARG_DEFAULTS: Dict[str, Any] = {
    "enable_xmonitor": False,
    "xmonitor_checkpoint": None,
    "xmonitor_method": "auto",
    "xmonitor_layers": None,
    "xmonitor_stream_interval": 0,
    "xmonitor_abort_probe": None,
    "xmonitor_auto_steer": None,
}

_XMONITOR_ARG_TYPES: Dict[str, Any] = {
    "enable_xmonitor": bool,
    "xmonitor_checkpoint": Optional[str],
    "xmonitor_method": str,
    "xmonitor_layers": Optional[str],
    "xmonitor_stream_interval": int,
    "xmonitor_abort_probe": Optional[str],
    "xmonitor_auto_steer": Optional[str],
}


class _XMonitorSliceCarrier:
    """Sliceable wrapper that unwraps to the raw x_monitor dict inside vanilla SGLang's
    `customized_info[k].append(v[send_token_offset:])` loop without crossing IPC.
    """

    __slots__ = ("payload",)

    def __init__(self, payload: Optional[Dict[str, Any]]) -> None:
        self.payload = payload

    def __getitem__(self, _key: Any) -> Optional[Dict[str, Any]]:
        return self.payload


def register_plugin() -> None:
    """Entry point for `[project.entry-points."sglang.srt.plugins"]`."""
    apply_runtime_plugin()


def _patch_server_args(ServerArgs: Any) -> None:
    """Attach x_monitor fields + CLI flags onto ServerArgs so prepare_server_args,
    from_cli_args, direct construction, dataclasses.replace, and pickle all preserve them.
    """
    if getattr(ServerArgs, "_xmonitor_server_args_patched", False):
        return

    already_static = (
        dataclasses.is_dataclass(ServerArgs)
        and "enable_xmonitor" in getattr(ServerArgs, "__dataclass_fields__", {})
    )
    if already_static:
        ServerArgs._xmonitor_server_args_patched = True
        return

    # 1. Class defaults + annotations + dataclass field registration
    ann = getattr(ServerArgs, "__annotations__", None)
    if ann is None:
        ann = {}
        ServerArgs.__annotations__ = ann
    dc_fields = getattr(ServerArgs, "__dataclass_fields__", None)

    for name, default in _XMONITOR_ARG_DEFAULTS.items():
        if not hasattr(ServerArgs, name):
            setattr(ServerArgs, name, default)
        ann.setdefault(name, _XMONITOR_ARG_TYPES[name])
        if isinstance(dc_fields, dict) and name not in dc_fields:
            f = dataclasses.field(default=default)
            f.name = name
            f.type = _XMONITOR_ARG_TYPES[name]
            f._field_type = dataclasses._FIELD
            dc_fields[name] = f

    # 2. Wrap __init__ so direct construction & dataclasses.replace accept xmonitor kwargs
    _orig_init = ServerArgs.__init__

    def _wrapped_init(self, *args, **kwargs):
        extracted = {
            k: kwargs.pop(k, default) for k, default in _XMONITOR_ARG_DEFAULTS.items()
        }
        if isinstance(extracted.get("xmonitor_checkpoint"), (list, tuple)):
            extracted["xmonitor_checkpoint"] = ",".join(
                str(x) for x in extracted["xmonitor_checkpoint"] if x
            ) or None
        _orig_init(self, *args, **kwargs)
        for k, v in extracted.items():
            setattr(self, k, v)

    ServerArgs.__init__ = _wrapped_init

    # 3. Wrap add_cli_args to register CLI flags
    _orig_add_cli = (
        ServerArgs.add_cli_args.__func__
        if hasattr(ServerArgs.add_cli_args, "__func__")
        else ServerArgs.add_cli_args
    )

    @staticmethod
    def _wrapped_add_cli(parser):
        _orig_add_cli(parser)
        existing = set(getattr(parser, "_option_string_actions", {}).keys())
        if "--enable-xmonitor" not in existing:
            parser.add_argument(
                "--enable-xmonitor",
                action="store_true",
                help="Enable inline read-only x_monitor hidden-state telemetry.",
            )
        if "--xmonitor-checkpoint" not in existing:
            parser.add_argument(
                "--xmonitor-checkpoint",
                "--xmonitor",
                dest="xmonitor_checkpoint",
                action="append",
                default=None,
                help="Monitor checkpoint (.pt) or module:Class[@weights.pt]. Repeat flag or comma-separate for multiple independent monitors.",
            )
        if "--xmonitor-method" not in existing:
            parser.add_argument(
                "--xmonitor-method",
                type=str,
                default=_XMONITOR_ARG_DEFAULTS["xmonitor_method"],
                help="Monitor method key inside xmonitor bundle (or auto).",
            )
        if "--xmonitor-layers" not in existing:
            parser.add_argument(
                "--xmonitor-layers",
                type=str,
                default=_XMONITOR_ARG_DEFAULTS["xmonitor_layers"],
                help="Comma-separated layer indices to tap (e.g. 32,40,47,55).",
            )
        if "--xmonitor-stream-interval" not in existing:
            parser.add_argument(
                "--xmonitor-stream-interval",
                type=int,
                default=_XMONITOR_ARG_DEFAULTS["xmonitor_stream_interval"],
                help="Emit live mid-generation x_monitor SSE updates every N decode tokens (0 = final only).",
            )
        if "--xmonitor-abort-probe" not in existing:
            parser.add_argument(
                "--xmonitor-abort-probe",
                type=str,
                default=_XMONITOR_ARG_DEFAULTS["xmonitor_abort_probe"],
                help="Optional probe name that triggers abort_triggered flag when crossing tau_alert.",
            )
        if "--xmonitor-auto-steer" not in existing:
            parser.add_argument(
                "--xmonitor-auto-steer",
                type=str,
                default=_XMONITOR_ARG_DEFAULTS["xmonitor_auto_steer"],
                help="Optional closed-loop escalation rules: `probe:steer:alpha[:threshold][,...]`.",
            )

    ServerArgs.add_cli_args = _wrapped_add_cli

    # 4. Wrap from_cli_args so parsed CLI flags always propagate onto the ServerArgs instance
    if hasattr(ServerArgs, "from_cli_args"):
        _orig_from_cli = (
            ServerArgs.from_cli_args.__func__
            if hasattr(ServerArgs.from_cli_args, "__func__")
            else ServerArgs.from_cli_args
        )

        @classmethod
        def _wrapped_from_cli(cls, args):
            # Ensure Namespace has defaults even if constructed manually without add_cli_args
            for name, default in _XMONITOR_ARG_DEFAULTS.items():
                if not hasattr(args, name):
                    setattr(args, name, default)
            obj = _orig_from_cli(cls, args)
            obj.enable_xmonitor = bool(getattr(args, "enable_xmonitor", False))
            raw_ckpt = getattr(args, "xmonitor_checkpoint", None)
            if isinstance(raw_ckpt, (list, tuple)):
                obj.xmonitor_checkpoint = ",".join(str(x) for x in raw_ckpt if x) or None
            else:
                obj.xmonitor_checkpoint = raw_ckpt
            obj.xmonitor_method = getattr(args, "xmonitor_method", "auto")
            obj.xmonitor_layers = getattr(args, "xmonitor_layers", None)
            obj.xmonitor_stream_interval = int(getattr(args, "xmonitor_stream_interval", 0) or 0)
            obj.xmonitor_abort_probe = getattr(args, "xmonitor_abort_probe", None)
            obj.xmonitor_auto_steer = getattr(args, "xmonitor_auto_steer", None)
            return obj

        ServerArgs.from_cli_args = _wrapped_from_cli

    ServerArgs._xmonitor_server_args_patched = True


def _patch_protocol_model(
    cls: Any,
    *,
    field_name: str = "x_monitor",
    field_type: Any = Optional[Dict[str, Any]],
) -> None:
    """Add an optional field to a Pydantic v2 model and omit it when None."""
    flag = f"_xmonitor_proto_patched_{field_name}"
    if cls is None or getattr(cls, flag, False):
        return
    if field_name in getattr(cls, "model_fields", {}):
        setattr(cls, flag, True)
        return

    from pydantic.fields import FieldInfo

    ann = getattr(cls, "__annotations__", None)
    if ann is None:
        ann = {}
        cls.__annotations__ = ann
    ann[field_name] = field_type
    cls.model_fields[field_name] = FieldInfo.from_annotated_attribute(field_type, None)

    # Preserve OpenAI wire compatibility by omitting the field whenever it is None.
    orig_serialize = getattr(cls, "_serialize", None)
    if callable(orig_serialize):
        def _wrapped_serialize(self, handler):
            data = orig_serialize(self, handler)
            if getattr(self, field_name, None) is None and isinstance(data, dict):
                data.pop(field_name, None)
            return data

        cls._serialize = _wrapped_serialize
        dec = getattr(cls, "__pydantic_decorators__", None)
        if dec is not None and hasattr(dec, "model_serializers"):
            for ser in dec.model_serializers.values():
                if ser.func is orig_serialize:
                    ser.func = _wrapped_serialize
    else:
        orig_dump = getattr(cls, "model_dump", None)
        orig_dump_json = getattr(cls, "model_dump_json", None)
        if callable(orig_dump):
            def _wrapped_dump(self, *args, **kwargs):
                data = orig_dump(self, *args, **kwargs)
                if getattr(self, field_name, None) is None and isinstance(data, dict):
                    data.pop(field_name, None)
                return data
            cls.model_dump = _wrapped_dump
        if callable(orig_dump_json):
            def _wrapped_dump_json(self, *args, **kwargs):
                if getattr(self, field_name, None) is None:
                    exc = kwargs.get("exclude")
                    if exc is None:
                        kwargs = {**kwargs, "exclude": {field_name}}
                    elif isinstance(exc, set):
                        kwargs = {**kwargs, "exclude": exc | {field_name}}
                return orig_dump_json(self, *args, **kwargs)
            cls.model_dump_json = _wrapped_dump_json

    cls.model_rebuild(force=True)
    setattr(cls, flag, True)


def _get_request_xmonitor_opt(request: Any) -> Any:
    if request is None:
        return None
    val = getattr(request, "x_monitor", None)
    if val is not None:
        return val
    extra = getattr(request, "model_extra", None)
    if isinstance(extra, dict) and "x_monitor" in extra:
        return extra["x_monitor"]
    return None


def _get_request_xsteer_opt(request: Any) -> Dict[str, Any]:
    if request is None:
        return {}
    raw = getattr(request, "x_steer", None)
    if raw is None:
        extra = getattr(request, "model_extra", None)
        if isinstance(extra, dict) and "x_steer" in extra:
            raw = extra["x_steer"]
    if raw is None:
        return {}
    return parse_xsteer_request_spec(raw)


_SPEC_STEER_CACHE: Dict[str, list[str]] = {}


def _attach_monitors_to_model_list(resp: Any, server_args: Any) -> Any:
    if resp is None or server_args is None or not getattr(server_args, "enable_xmonitor", False):
        return resp
    ckpt = getattr(server_args, "xmonitor_checkpoint", None)
    method = str(getattr(server_args, "xmonitor_method", "auto") or "auto")
    desc = dict(
        describe_monitor_from_spec(
            ckpt,
            layers=getattr(server_args, "xmonitor_layers", None),
            method=method,
        )
    )
    if "steerable_monitors" not in desc and ckpt:
        ck = str(ckpt)
        cached = _SPEC_STEER_CACHE.get(ck)
        if cached is None:
            try:
                mon, _l, _m = load_monitor(ck, device="cpu", method=method)
                cached = sorted(extract_steering_vectors(mon).keys())
            except Exception:
                cached = []
            _SPEC_STEER_CACHE[ck] = cached
        desc["steerable_monitors"] = list(cached)
    cards = resp.get("data") if isinstance(resp, dict) else getattr(resp, "data", None)
    for card in cards or ():
        if isinstance(card, dict):
            card["x_monitors"] = desc
        else:
            try:
                setattr(card, "x_monitors", desc)
            except Exception:
                pass
    return resp


def _inject_xmonitor_opts_into_adapted_request(adapted_request: Any, request: Any) -> None:
    """Propagate `x_steer` and `x_monitor: false` into SGLang's `GenerateReqInput` sampling_params."""
    if adapted_request is None or request is None:
        return
    xm_opt = _get_request_xmonitor_opt(request)
    steer_spec = _get_request_xsteer_opt(request)
    if xm_opt is not False and not steer_spec:
        return

    sp = getattr(adapted_request, "sampling_params", None)
    if sp is None:
        sp = {}
        try:
            adapted_request.sampling_params = sp
        except Exception:
            return
    if isinstance(sp, dict):
        cp = sp.get("custom_params")
        cp_merged = dict(cp) if isinstance(cp, dict) else {}
        if xm_opt is False:
            cp_merged["__x_monitor_disabled__"] = True
        if steer_spec:
            cp_merged["__x_steer__"] = steer_spec
            cp_merged["__x_steer_salt__"] = steer_spec_cache_salt(steer_spec)
        sp["custom_params"] = cp_merged
    else:
        cp = getattr(sp, "custom_params", None)
        cp_merged = dict(cp) if isinstance(cp, dict) else {}
        if xm_opt is False:
            cp_merged["__x_monitor_disabled__"] = True
        if steer_spec:
            cp_merged["__x_steer__"] = steer_spec
            cp_merged["__x_steer_salt__"] = steer_spec_cache_salt(steer_spec)
        try:
            sp.custom_params = cp_merged
        except Exception:
            pass

    # RadixCache isolation: prevent steered KV entries from contaminating unsteered prefix cache
    if steer_spec:
        for attr in ("no_cache", "disable_radix_cache"):
            if hasattr(adapted_request, attr):
                try:
                    setattr(adapted_request, attr, True)
                except Exception:
                    pass


def _wrap_generate_request_cls(tm_cls: Any) -> None:
    """Idempotently wrap a TokenizerManager class's `generate_request` to capture `x_monitor`
    into the active async stream's ContextVar (safe under concurrent streaming requests).
    """
    if tm_cls is None or getattr(tm_cls, "_xmonitor_gen_wrapped", False):
        return
    orig_gen = getattr(tm_cls, "generate_request", None)
    if orig_gen is None:
        return

    async def _wrapped_generate_request(self, *args, **kwargs):
        async for content in orig_gen(self, *args, **kwargs):
            cap = _XMONITOR_STREAM_CAPTURE.get()
            if cap is not None and isinstance(content, dict):
                mi = content.get("meta_info")
                if isinstance(mi, dict):
                    if mi.get("id") is not None:
                        cap["id"] = mi["id"]
                    xm = mi.get("x_monitor")
                    if xm is not None:
                        if isinstance(xm, dict) and xm.get("event_type") == "stream_update":
                            cap.setdefault("pending", []).append(xm)
                        else:
                            cap["x_monitor"] = xm
            yield content

    tm_cls.generate_request = _wrapped_generate_request
    tm_cls._xmonitor_gen_wrapped = True


def _attach_xmonitor_to_non_stream_response(resp: Any, ret: Any, request: Any = None) -> Any:
    """Attach (optionally request-filtered) `x_monitor` from SGLang's `ret[0]["meta_info"]`."""
    if not ret:
        return resp
    first = ret[0] if isinstance(ret, list) else ret
    if not isinstance(first, dict):
        return resp
    xm = (first.get("meta_info") or {}).get("x_monitor")
    xm = filter_xmonitor_payload(xm, _get_request_xmonitor_opt(request))
    if xm is None:
        return resp
    if hasattr(resp, "x_monitor") or hasattr(resp, "model_fields"):
        try:
            setattr(resp, "x_monitor", xm)
        except Exception:
            pass
    return resp


def _make_xmonitor_sse_chunk(proto_mod: Any, request: Any, cap: Dict[str, Any], payload: Optional[Dict[str, Any]] = None) -> str:
    chunk_cls = proto_mod.ChatCompletionStreamResponse
    xm_payload = payload if payload is not None else cap["x_monitor"]
    xm_chunk = chunk_cls(
        id=cap.get("id") or f"chatcmpl-xmonitor-{int(time.time())}",
        created=int(time.time()),
        choices=[],
        model=getattr(request, "model", ""),
        x_monitor=xm_payload,
    )
    return f"data: {xm_chunk.model_dump_json()}\n\n"


def apply_runtime_plugin() -> bool:
    """Idempotently attach `x_monitor` hooks in-memory onto an installed vanilla SGLang runtime.

    Zero files on disk are modified. Safe to call in every SGLang subprocess.
    Returns True if newly applied, False if already applied or SGLang is not installed.
    """
    global _APPLIED
    if _APPLIED:
        return False

    try:
        from sglang.srt import server_args as sa_mod
        from sglang.srt.entrypoints.openai import protocol as proto_mod
        from sglang.srt.entrypoints.openai import serving_chat as chat_mod
        from sglang.srt.managers import scheduler_output_processor_mixin as sop_mod
        from sglang.srt.model_executor import model_runner as mr_mod
    except Exception as exc:
        logger.debug("[xmonitor.plugin] SGLang not available in this process: %s", exc)
        return False

    try:
        from sglang.srt.managers import tokenizer_manager as tm_mod
    except Exception:
        tm_mod = None
    try:
        from sglang.srt.managers import scheduler as sched_mod
    except Exception:
        sched_mod = None

    def _get_scheduler_xmonitor_rt(sched: Any) -> Any:
        if not getattr(getattr(sched, "server_args", None), "enable_xmonitor", False):
            return None
        for attr in ("tp_worker", "model_worker"):
            worker = getattr(sched, attr, None)
            if worker is None:
                continue
            for candidate in (worker, getattr(worker, "worker", None)):
                mr = getattr(candidate, "model_runner", None) if candidate is not None else None
                rt = getattr(mr, "xmonitor_runtime", None) if mr is not None else None
                if rt is not None:
                    return rt
        return None

    # 1. ServerArgs: preserve CLI flags & dataclass fields across prepare_server_args & spawn
    _patch_server_args(sa_mod.ServerArgs)

    # 2. ModelRunner: wrap load_model() and _forward_raw() (no-op if already statically patched)
    ModelRunner = mr_mod.ModelRunner
    if not getattr(ModelRunner, "_xmonitor_runtime_wrapped", False):
        _orig_load_model = ModelRunner.load_model
        _orig_forward_raw = ModelRunner._forward_raw

        def _wrapped_load_model(self, *args, **kwargs):
            res = _orig_load_model(self, *args, **kwargs)
            if getattr(self, "xmonitor_runtime", None) is None and getattr(self.server_args, "enable_xmonitor", False):
                from .runtime import SGLangXMonitorRuntime

                self.xmonitor_runtime = SGLangXMonitorRuntime.from_server_args(
                    self.model, self.server_args, self.tp_rank, self.device
                )
            return res

        def _wrapped_forward_raw(self, forward_batch, *args, **kwargs):
            rt = getattr(self, "xmonitor_runtime", None)
            if rt is not None:
                rt.on_forward_start(forward_batch)
            try:
                return _orig_forward_raw(self, forward_batch, *args, **kwargs)
            finally:
                if rt is not None:
                    rt.on_forward_end(forward_batch)

        ModelRunner.load_model = _wrapped_load_model
        ModelRunner._forward_raw = _wrapped_forward_raw

        if hasattr(ModelRunner, "sample"):
            _orig_mr_sample = ModelRunner.sample

            def _wrapped_mr_sample(self, logits_output, forward_batch, *args, **kwargs):
                next_ids = _orig_mr_sample(self, logits_output, forward_batch, *args, **kwargs)
                rt = getattr(self, "xmonitor_runtime", None)
                if rt is not None and getattr(rt, "needs_logit_feats", False):
                    logits = getattr(logits_output, "next_token_logits", None)
                    req_pool = getattr(forward_batch, "req_pool_indices", None)
                    if logits is not None and req_pool is not None and next_ids is not None:
                        rt.record_sampled_logit_feats(req_pool, logits, next_ids)
                return next_ids

            ModelRunner.sample = _wrapped_mr_sample

        ModelRunner._xmonitor_runtime_wrapped = True

    # 3. SchedulerOutputProcessorMixin:
    #    - Finalize req.x_monitor on req.finished() (inside maybe_collect_routed_experts)
    #    - Ship per-request x_monitor (or None for unfinished reqs) in lockstep with rids
    #      via vanilla customized_info transport using _XMonitorSliceCarrier.
    Mixin = sop_mod.SchedulerOutputProcessorMixin
    if not hasattr(Mixin, "maybe_collect_xmonitor") and not getattr(Mixin, "_xmonitor_scheduler_wrapped", False):
        _orig_collect_routed = Mixin.maybe_collect_routed_experts

        def _wrapped_collect_routed(self, req):
            _orig_collect_routed(self, req)
            if getattr(self.server_args, "enable_xmonitor", False):
                rt = getattr(self.tp_worker.model_runner, "xmonitor_runtime", None)
                if rt is not None:
                    req.x_monitor = rt.finalize_request(
                        req.req_pool_idx,
                        session_id=req.rid,
                        origin_input_ids=getattr(req, "origin_input_ids", None),
                    )

        Mixin.maybe_collect_routed_experts = _wrapped_collect_routed

        if hasattr(Mixin, "stream_output_generation"):
            _orig_stream_out = Mixin.stream_output_generation

            def _wrapped_stream_output_generation(self, reqs, *args, **kwargs):
                if not getattr(self.server_args, "enable_xmonitor", False):
                    return _orig_stream_out(self, reqs, *args, **kwargs)

                rt = getattr(getattr(self, "tp_worker", None), "model_runner", None)
                rt = getattr(rt, "xmonitor_runtime", None) if rt is not None else None
                injected: list[tuple[Any, bool]] = []
                for req in reqs:
                    had_dict = req.customized_info is not None
                    if not had_dict:
                        req.customized_info = {}
                    payload = getattr(req, "x_monitor", None)
                    # Emit live mid-generation streaming update for active unfinished requests!
                    fin_fn = getattr(req, "finished", None)
                    is_fin = bool(fin_fn()) if callable(fin_fn) else False
                    if payload is None and rt is not None and (not is_fin) and hasattr(rt, "should_emit_stream_update"):
                        if rt.should_emit_stream_update(getattr(req, "req_pool_idx", None)):
                            payload = rt.snapshot_request(
                                getattr(req, "req_pool_idx", None),
                                session_id=getattr(req, "rid", ""),
                            )
                    req.customized_info["x_monitor"] = _XMonitorSliceCarrier(payload)
                    injected.append((req, had_dict))
                try:
                    return _orig_stream_out(self, reqs, *args, **kwargs)
                finally:
                    for req, had_dict in injected:
                        if isinstance(req.customized_info, dict):
                            req.customized_info.pop("x_monitor", None)
                            if not had_dict and not req.customized_info:
                                req.customized_info = None

            Mixin.stream_output_generation = _wrapped_stream_output_generation

        Mixin._xmonitor_scheduler_wrapped = True

    # 3b. Scheduler: propagate request identities & origin_input_ids before each batch (for
    #     RadixCache prefix-anchor restoration + cancellation/slot-reuse cleanup) and reset on flush_cache.
    SchedulerCls = getattr(sched_mod, "Scheduler", None) if sched_mod is not None else None
    if SchedulerCls is not None and not getattr(SchedulerCls, "_xmonitor_batch_wrapped", False):
        if hasattr(SchedulerCls, "run_batch"):
            _orig_run_batch = SchedulerCls.run_batch

            def _wrapped_run_batch(self, batch, *args, **kwargs):
                rt = _get_scheduler_xmonitor_rt(self)
                reqs = getattr(batch, "reqs", None)
                if rt is not None and reqs and hasattr(rt, "register_batch_reqs"):
                    rt.register_batch_reqs(reqs)
                # RadixCache isolation: disable prefix cache writeback on steered requests
                if reqs:
                    for req in reqs:
                        sp = getattr(req, "sampling_params", None)
                        cp = getattr(sp, "custom_params", None) if sp is not None else None
                        if getattr(req, "x_steer", None) or (isinstance(cp, dict) and cp.get("__x_steer__")):
                            if hasattr(req, "prefix_indices"):
                                pass
                            for attr in ("no_cache", "disable_radix_cache"):
                                if hasattr(req, attr):
                                    try:
                                        setattr(req, attr, True)
                                    except Exception:
                                        pass
                return _orig_run_batch(self, batch, *args, **kwargs)

            SchedulerCls.run_batch = _wrapped_run_batch

        if hasattr(SchedulerCls, "flush_cache"):
            _orig_flush_cache = SchedulerCls.flush_cache

            def _wrapped_flush_cache(self, *args, **kwargs):
                res = _orig_flush_cache(self, *args, **kwargs)
                if res:
                    rt = _get_scheduler_xmonitor_rt(self)
                    if rt is not None and hasattr(rt, "on_flush_cache"):
                        rt.on_flush_cache()
                return res

            SchedulerCls.flush_cache = _wrapped_flush_cache

        if hasattr(SchedulerCls, "abort_request"):
            _orig_abort_request = SchedulerCls.abort_request

            def _wrapped_abort_request(self, recv_req, *args, **kwargs):
                waiting_before = list(getattr(self, "waiting_queue", None) or ())
                res = _orig_abort_request(self, recv_req, *args, **kwargs)
                rt = _get_scheduler_xmonitor_rt(self)
                if rt is not None and hasattr(rt, "release_slot"):
                    waiting_after_ids = {id(r) for r in (getattr(self, "waiting_queue", None) or ())}
                    for req in waiting_before:
                        if id(req) not in waiting_after_ids:
                            sid = getattr(req, "req_pool_idx", None)
                            if sid is not None:
                                rt.release_slot(sid)
                return res

            SchedulerCls.abort_request = _wrapped_abort_request

        SchedulerCls._xmonitor_batch_wrapped = True

    # 4. OpenAI Protocol: allow optional `x_monitor` on requests/responses and `x_monitors` on ModelCard
    for cls_name in (
        "ChatCompletionResponse",
        "ChatCompletionStreamResponse",
        "CompletionResponse",
        "CompletionStreamResponse",
    ):
        _patch_protocol_model(getattr(proto_mod, cls_name, None))
    for req_cls_name in ("ChatCompletionRequest", "CompletionRequest"):
        req_cls = getattr(proto_mod, req_cls_name, None)
        _patch_protocol_model(req_cls, field_name="x_monitor", field_type=Any)
        _patch_protocol_model(req_cls, field_name="x_steer", field_type=Any)
    _patch_protocol_model(
        getattr(proto_mod, "ModelCard", None),
        field_name="x_monitors",
        field_type=Optional[Dict[str, Any]],
    )

    # 4b. Model-scoped discovery on GET /v1/models
    try:
        from sglang.srt.entrypoints import http_server as hs_mod
    except Exception:
        hs_mod = None
    if hs_mod is not None and hasattr(hs_mod, "v1_models") and not getattr(hs_mod.v1_models, "_xmonitor_wrapped", False):
        _orig_v1_models = hs_mod.v1_models

        async def _wrapped_v1_models(*args, **kwargs):
            resp = await _orig_v1_models(*args, **kwargs)
            global_state = getattr(hs_mod, "_global_state", None)
            tm = getattr(global_state, "tokenizer_manager", None) if global_state is not None else None
            sa = getattr(tm, "server_args", None) if tm is not None else None
            return _attach_monitors_to_model_list(resp, sa)

        _wrapped_v1_models._xmonitor_wrapped = True
        hs_mod.v1_models = _wrapped_v1_models

    # 5. TokenizerManager & OpenAIServingChat: attach x_monitor on BOTH non-streaming & SSE streams
    if tm_mod is not None and hasattr(tm_mod, "TokenizerManager"):
        _wrap_generate_request_cls(tm_mod.TokenizerManager)

    ServingChat = chat_mod.OpenAIServingChat
    if not getattr(ServingChat, "_xmonitor_chat_wrapped", False):
        if hasattr(ServingChat, "_convert_to_internal_request"):
            _orig_convert = ServingChat._convert_to_internal_request

            def _wrapped_convert(self, request, *args, **kwargs):
                res = _orig_convert(self, request, *args, **kwargs)
                adapted = res[0] if isinstance(res, tuple) and len(res) >= 1 else res
                _inject_xmonitor_opts_into_adapted_request(adapted, request)
                return res

            ServingChat._convert_to_internal_request = _wrapped_convert

        if hasattr(ServingChat, "_build_chat_response"):
            _orig_build_chat_response = ServingChat._build_chat_response

            def _wrapped_build_chat_response(self, request, ret, created):
                resp = _orig_build_chat_response(self, request, ret, created)
                return _attach_xmonitor_to_non_stream_response(resp, ret, request=request)

            ServingChat._build_chat_response = _wrapped_build_chat_response

        if hasattr(ServingChat, "_generate_chat_stream"):
            _orig_gen_stream = ServingChat._generate_chat_stream

            async def _wrapped_generate_chat_stream(self, adapted_request, request, raw_request):
                # Ensure custom/mock TokenizerManager classes are also wrapped idempotently
                tm = getattr(self, "tokenizer_manager", None)
                if tm is not None:
                    _wrap_generate_request_cls(type(tm))

                xm_opt = _get_request_xmonitor_opt(request)
                cap: Dict[str, Any] = {"x_monitor": None, "id": None, "pending": []}
                token = _XMONITOR_STREAM_CAPTURE.set(cap)
                emitted_final = False
                try:
                    async for chunk in _orig_gen_stream(self, adapted_request, request, raw_request):
                        # Drain any live mid-generation streaming x_monitor updates immediately
                        pending = cap.get("pending")
                        if pending:
                            while pending:
                                upd = filter_xmonitor_payload(pending.pop(0), xm_opt)
                                if upd is not None:
                                    yield _make_xmonitor_sse_chunk(proto_mod, request, cap, payload=upd)
                        if isinstance(chunk, str) and chunk.strip() == "data: [DONE]":
                            xm_final = filter_xmonitor_payload(cap["x_monitor"], xm_opt)
                            if not emitted_final and xm_final is not None:
                                yield _make_xmonitor_sse_chunk(proto_mod, request, cap, payload=xm_final)
                                emitted_final = True
                            yield chunk
                        else:
                            if isinstance(chunk, str) and '"x_monitor":' in chunk and '"stream_update"' not in chunk:
                                emitted_final = True
                            yield chunk
                    xm_final = filter_xmonitor_payload(cap["x_monitor"], xm_opt)
                    if not emitted_final and xm_final is not None:
                        yield _make_xmonitor_sse_chunk(proto_mod, request, cap, payload=xm_final)
                finally:
                    _XMONITOR_STREAM_CAPTURE.reset(token)

            ServingChat._generate_chat_stream = _wrapped_generate_chat_stream

        ServingChat._xmonitor_chat_wrapped = True

    _APPLIED = True
    logger.info("[xmonitor.plugin] Applied zero-edit in-memory SGLang plugin cleanly.")
    return True
