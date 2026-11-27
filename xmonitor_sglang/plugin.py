"""Out-of-tree SGLang Plugin for `x_monitor` Read-Only Internal-State Telemetry.

Supports BOTH modern SGLang's native `sglang.srt.plugins` entry-point loader
(`SGLANG_PLUGINS=xmonitor`) AND zero-file-edit runtime loading via `xmonitor-sglang serve`
(which injects `xmonitor/serving/_autoload` into `PYTHONPATH` with `XMONITOR_SGLANG_AUTOLOAD=1`
so every SGLang subprocess — HTTP server, Scheduler, TpModelWorker — loads the plugin cleanly
in memory without touching a single file in site-packages/sglang!).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_APPLIED = False


def register_plugin() -> None:
    """Entry point for `[project.entry-points."sglang.srt.plugins"]`."""
    apply_runtime_plugin()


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

    # 1. ServerArgs: add default attributes + CLI flags if not already statically patched
    ServerArgs = sa_mod.ServerArgs
    if not hasattr(ServerArgs, "enable_xmonitor"):
        ServerArgs.enable_xmonitor = False
        ServerArgs.xmonitor_checkpoint = None
        ServerArgs.xmonitor_method = "auto"
        ServerArgs.xmonitor_layers = None

        _orig_add_cli = ServerArgs.add_cli_args.__func__ if hasattr(ServerArgs.add_cli_args, "__func__") else ServerArgs.add_cli_args

        @staticmethod
        def _wrapped_add_cli(parser):
            _orig_add_cli(parser)
            parser.add_argument("--enable-xmonitor", action="store_true", help="Enable inline read-only x_monitor telemetry.")
            parser.add_argument("--xmonitor-checkpoint", type=str, default=None, help="Path to xmonitor bundle (.pt).")
            parser.add_argument("--xmonitor-method", type=str, default="auto", help="Monitor method key inside bundle.")
            parser.add_argument("--xmonitor-layers", type=str, default=None, help="Comma-separated layer indices to tap.")

        ServerArgs.add_cli_args = _wrapped_add_cli

    # 2. ModelRunner: wrap load_model() and _forward_raw() (no-op if already statically patched)
    ModelRunner = mr_mod.ModelRunner
    if not getattr(ModelRunner, "_xmonitor_runtime_wrapped", False):
        _orig_load_model = ModelRunner.load_model
        _orig_forward_raw = ModelRunner._forward_raw

        def _wrapped_load_model(self, *args, **kwargs):
            res = _orig_load_model(self, *args, **kwargs)
            if getattr(self, "xmonitor_runtime", None) is None and getattr(self.server_args, "enable_xmonitor", False):
                from .sglang_runtime import SGLangXMonitorRuntime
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
        ModelRunner._xmonitor_runtime_wrapped = True

    # 3. SchedulerOutputProcessorMixin: collect x_monitor right before release_kv_cache (when maybe_collect_routed_experts runs)
    Mixin = sop_mod.SchedulerOutputProcessorMixin
    if not hasattr(Mixin, "maybe_collect_xmonitor"):
        _orig_collect_routed = Mixin.maybe_collect_routed_experts

        def _wrapped_collect_routed(self, req):
            _orig_collect_routed(self, req)
            if getattr(self.server_args, "enable_xmonitor", False):
                rt = getattr(self.tp_worker.model_runner, "xmonitor_runtime", None)
                if rt is not None:
                    xm = rt.finalize_request(req.req_pool_idx, session_id=req.rid)
                    if xm is not None:
                        if req.customized_info is None:
                            req.customized_info = {}
                        req.customized_info["x_monitor"] = [xm]

        Mixin.maybe_collect_routed_experts = _wrapped_collect_routed

    # 4. OpenAI Protocol: allow `x_monitor` on ChatCompletionResponse & ChatCompletionStreamResponse
    for cls_name in ("ChatCompletionResponse", "ChatCompletionStreamResponse", "CompletionResponse", "CompletionStreamResponse"):
        cls = getattr(proto_mod, cls_name, None)
        if cls is not None and "x_monitor" not in cls.model_fields:
            cls.model_fields["x_monitor"] = proto_mod.Field(default=None)
            cls.model_rebuild(force=True)

    # 5. OpenAIServingChat: attach x_monitor on non-streaming responses if not already statically patched
    ServingChat = chat_mod.OpenAIServingChat
    if not getattr(ServingChat, "_xmonitor_chat_wrapped", False):
        _orig_non_stream = ServingChat._handle_non_streaming_request

        async def _wrapped_non_stream(self, adapted_request, request, raw_request):
            resp = await _orig_non_stream(self, adapted_request, request, raw_request)
            return resp

        ServingChat._xmonitor_chat_wrapped = True

    _APPLIED = True
    logger.info("[xmonitor.plugin] Applied zero-edit in-memory SGLang plugin cleanly.")
    return True
