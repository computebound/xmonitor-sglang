"""Clean, Idempotent 5-File Patcher for Vanilla SGLang 0.5.9 (`x_monitor` Read-Only Telemetry).

Patches ONLY 5 files in an installed SGLang 0.5.9 environment (creating `.xmonitor.bak` backups):
  1. sglang/srt/server_args.py
       Adds --enable-xmonitor, --xmonitor-checkpoint, --xmonitor-method, --xmonitor-layers.
  2. sglang/srt/model_executor/model_runner.py
       Instantiates SGLangXMonitorRuntime at Load weight end; calls on_forward_start/on_forward_end
       around _forward_raw (Rank 0 post-AllReduce, zero extra NCCL traffic, zero second KV cache).
  3. sglang/srt/managers/scheduler_output_processor_mixin.py
       Finalizes req.x_monitor on req.finished() and ships it through SGLang's native
       customized_info["x_monitor"] transport (zero changes to io_struct/detokenizer/tokenizer!).
  4. sglang/srt/entrypoints/openai/protocol.py
       Adds optional `x_monitor: Optional[Dict[str, Any]] = None` to ChatCompletionResponse and
       ChatCompletionStreamResponse (omitted when None for 100% OpenAI backwards compatibility).
  5. sglang/srt/entrypoints/openai/serving_chat.py
       Attaches `x_monitor` to non-streaming ChatCompletionResponse and final streaming SSE chunk.

Usage:
  python sglang_plugin/install_xmonitor_sglang.py --sglang-root /path/to/site-packages/sglang --install
  python sglang_plugin/install_xmonitor_sglang.py --sglang-root /path/to/site-packages/sglang --export-patch sglang_plugin/sglang_0.5.9_xmonitor.patch
  python sglang_plugin/install_xmonitor_sglang.py --sglang-root /path/to/site-packages/sglang --uninstall
"""

from __future__ import annotations

import argparse
import difflib
import shutil
import sys
from pathlib import Path

MARKER = "# [XMONITOR_PATCH]"

PATCH_SPECS: list[dict[str, str]] = [
    # 1a. server_args.py dataclass fields
    {
        "rel": "srt/server_args.py",
        "anchor": "    enable_return_hidden_states: bool = False",
        "insert_after": (
            f"\n    {MARKER}\n"
            "    enable_xmonitor: bool = False\n"
            "    xmonitor_checkpoint: Optional[str] = None\n"
            "    xmonitor_method: str = \"auto\"\n"
            "    xmonitor_layers: Optional[str] = None"
        ),
    },
    # 1b. server_args.py CLI flags
    {
        "rel": "srt/server_args.py",
        "anchor": (
            '        parser.add_argument(\n'
            '            "--enable-return-hidden-states",\n'
            '            action="store_true",\n'
            '            help="Enable returning hidden states with responses.",\n'
            '        )'
        ),
        "insert_after": (
            f"\n        {MARKER}\n"
            '        parser.add_argument(\n'
            '            "--enable-xmonitor",\n'
            '            action="store_true",\n'
            '            help="Enable inline read-only x_monitor hidden-state telemetry.",\n'
            '        )\n'
            '        parser.add_argument(\n'
            '            "--xmonitor-checkpoint",\n'
            '            type=str,\n'
            '            default=ServerArgs.xmonitor_checkpoint,\n'
            '            help="Path to xmonitor checkpoint bundle (.pt).",\n'
            '        )\n'
            '        parser.add_argument(\n'
            '            "--xmonitor-method",\n'
            '            type=str,\n'
            '            default=ServerArgs.xmonitor_method,\n'
            '            help="Monitor method key inside xmonitor bundle (or auto).",\n'
            '        )\n'
            '        parser.add_argument(\n'
            '            "--xmonitor-layers",\n'
            '            type=str,\n'
            '            default=ServerArgs.xmonitor_layers,\n'
            '            help="Comma-separated layer indices to tap (e.g. 32,40,47,55).",\n'
            '        )'
        ),
    },
    # 2a. model_runner.py: initialize xmonitor_runtime right after Load weight end
    {
        "rel": "srt/model_executor/model_runner.py",
        "anchor": "        if self.server_args.debug_tensor_dump_output_folder is not None:",
        "insert_before": (
            f"        {MARKER}\n"
            "        self.xmonitor_runtime = None\n"
            "        if getattr(self.server_args, 'enable_xmonitor', False):\n"
            "            from xmonitor.serving.sglang_runtime import SGLangXMonitorRuntime\n"
            "            self.xmonitor_runtime = SGLangXMonitorRuntime.from_server_args(\n"
            "                self.model, self.server_args, self.tp_rank, self.device\n"
            "            )\n"
        ),
    },
    # 2b. model_runner.py: hook forward_start & forward_end around _forward_raw
    {
        "rel": "srt/model_executor/model_runner.py",
        "anchor": (
            "            output = self._forward_raw(\n"
            "                forward_batch,\n"
            "                skip_attn_backend_init,\n"
            "                pp_proxy_tensors,\n"
            "                reinit_attn_backend,\n"
            "                split_forward_count,\n"
            "            )"
        ),
        "replace_with": (
            f"            {MARKER}\n"
            "            if getattr(self, 'xmonitor_runtime', None) is not None:\n"
            "                self.xmonitor_runtime.on_forward_start(forward_batch)\n"
            "            output = self._forward_raw(\n"
            "                forward_batch,\n"
            "                skip_attn_backend_init,\n"
            "                pp_proxy_tensors,\n"
            "                reinit_attn_backend,\n"
            "                split_forward_count,\n"
            "            )\n"
            "            if getattr(self, 'xmonitor_runtime', None) is not None:\n"
            "                self.xmonitor_runtime.on_forward_end(forward_batch)"
        ),
    },
    # 3a. scheduler_output_processor_mixin.py: helper + finalize on prefill/decode finish
    {
        "rel": "srt/managers/scheduler_output_processor_mixin.py",
        "anchor": "    def maybe_collect_routed_experts(self: Scheduler, req: Req):",
        "insert_before": (
            f"    {MARKER}\n"
            "    def maybe_collect_xmonitor(self: Scheduler, req: Req):\n"
            "        if not getattr(self.server_args, 'enable_xmonitor', False):\n"
            "            return\n"
            "        rt = getattr(self.tp_worker.model_runner, 'xmonitor_runtime', None)\n"
            "        if rt is not None:\n"
            "            req.x_monitor = rt.finalize_request(\n"
            "                req.req_pool_idx,\n"
            "                session_id=req.rid,\n"
            "                origin_input_ids=getattr(req, 'origin_input_ids', None),\n"
            "            )\n\n"
        ),
    },
    {
        "rel": "srt/managers/scheduler_output_processor_mixin.py",
        "anchor": "                    if req.finished():\n                        self.maybe_collect_routed_experts(req)",
        "insert_after": f"\n                        self.maybe_collect_xmonitor(req)  {MARKER}",
    },
    {
        "rel": "srt/managers/scheduler_output_processor_mixin.py",
        "anchor": "            if req.finished():\n                self.maybe_collect_routed_experts(req)",
        "insert_after": f"\n                self.maybe_collect_xmonitor(req)  {MARKER}",
    },
    # 3b. scheduler_output_processor_mixin.py: attach x_monitor into native customized_info transport
    {
        "rel": "srt/managers/scheduler_output_processor_mixin.py",
        "anchor": (
            "                if req.customized_info is not None:\n"
            "                    for k, v in req.customized_info.items():\n"
            "                        if k not in customized_info:\n"
            "                            customized_info[k] = []\n"
            "                        customized_info[k].append(v[send_token_offset:])"
        ),
        "insert_after": (
            f"\n                {MARKER}\n"
            "                if getattr(self.server_args, 'enable_xmonitor', False):\n"
            "                    if 'x_monitor' not in customized_info:\n"
            "                        customized_info['x_monitor'] = []\n"
            "                    customized_info['x_monitor'].append(getattr(req, 'x_monitor', None))"
        ),
    },
    # 4a. protocol.py: add x_monitor to ALL non-streaming OpenAI responses (Completion & ChatCompletion)
    {
        "rel": "srt/entrypoints/openai/protocol.py",
        "replace_all": "true",
        "anchor": (
            "    metadata: Optional[Dict[str, Any]] = None\n"
            "    sglext: Optional[SglExt] = None\n\n"
            "    @model_serializer(mode=\"wrap\")\n"
            "    def _serialize(self, handler):\n"
            "        data = handler(self)\n"
            "        if self.sglext is None:\n"
            "            data.pop(\"sglext\", None)\n"
            "        return data"
        ),
        "replace_with": (
            "    metadata: Optional[Dict[str, Any]] = None\n"
            "    sglext: Optional[SglExt] = None\n"
            f"    x_monitor: Optional[Dict[str, Any]] = None  {MARKER}\n\n"
            "    @model_serializer(mode=\"wrap\")\n"
            "    def _serialize(self, handler):\n"
            "        data = handler(self)\n"
            "        if self.sglext is None:\n"
            "            data.pop(\"sglext\", None)\n"
            "        if self.x_monitor is None:\n"
            "            data.pop(\"x_monitor\", None)\n"
            "        return data"
        ),
    },
    # 4b. protocol.py: add x_monitor to ALL streaming OpenAI responses (CompletionStream & ChatCompletionStream)
    {
        "rel": "srt/entrypoints/openai/protocol.py",
        "replace_all": "true",
        "anchor": (
            "    usage: Optional[UsageInfo] = None\n"
            "    sglext: Optional[SglExt] = None\n\n"
            "    @model_serializer(mode=\"wrap\")\n"
            "    def _serialize(self, handler):\n"
            "        data = handler(self)\n"
            "        if self.sglext is None:\n"
            "            data.pop(\"sglext\", None)\n"
            "        return data"
        ),
        "replace_with": (
            "    usage: Optional[UsageInfo] = None\n"
            "    sglext: Optional[SglExt] = None\n"
            f"    x_monitor: Optional[Dict[str, Any]] = None  {MARKER}\n\n"
            "    @model_serializer(mode=\"wrap\")\n"
            "    def _serialize(self, handler):\n"
            "        data = handler(self)\n"
            "        if self.sglext is None:\n"
            "            data.pop(\"sglext\", None)\n"
            "        if self.x_monitor is None:\n"
            "            data.pop(\"x_monitor\", None)\n"
            "        return data"
        ),
    },
    # 5a. serving_chat.py: attach x_monitor to non-streaming ChatCompletionResponse
    {
        "rel": "srt/entrypoints/openai/serving_chat.py",
        "anchor": (
            "            metadata={\"weight_version\": ret[0][\"meta_info\"][\"weight_version\"]},\n"
            "            sglext=response_sglext,\n"
            "        )"
        ),
        "replace_with": (
            "            metadata={\"weight_version\": ret[0][\"meta_info\"][\"weight_version\"]},\n"
            "            sglext=response_sglext,\n"
            f"            x_monitor=ret[0][\"meta_info\"].get(\"x_monitor\"),  {MARKER}\n"
            "        )"
        ),
    },
    # 5b. serving_chat.py: capture x_monitor during streaming loop
    {
        "rel": "srt/entrypoints/openai/serving_chat.py",
        "anchor": "        routed_experts = {}",
        "insert_after": f"\n        x_monitor_map = {{}}  {MARKER}",
    },
    {
        "rel": "srt/entrypoints/openai/serving_chat.py",
        "anchor": '                routed_experts[index] = content["meta_info"].get("routed_experts", None)',
        "insert_after": f'\n                if content["meta_info"].get("x_monitor") is not None:\n                    x_monitor_map[index] = content["meta_info"]["x_monitor"]  {MARKER}',
    },
    # 5c. serving_chat.py: emit final x_monitor SSE chunk in streaming responses
    {
        "rel": "srt/entrypoints/openai/serving_chat.py",
        "anchor": "            # Additional usage chunk",
        "insert_before": (
            f"            {MARKER}\n"
            "            _xm_payload = next((v for v in x_monitor_map.values() if v is not None), None)\n"
            "            if _xm_payload is not None:\n"
            "                _xm_chunk = ChatCompletionStreamResponse(\n"
            "                    id=content['meta_info']['id'],\n"
            "                    created=int(time.time()),\n"
            "                    choices=[],\n"
            "                    model=request.model,\n"
            "                    x_monitor=_xm_payload,\n"
            "                )\n"
            "                yield f'data: {_xm_chunk.model_dump_json()}\\n\\n'\n\n"
        ),
    },
]


def _touched_files() -> list[str]:
    seen = []
    for sp in PATCH_SPECS:
        if sp["rel"] not in seen:
            seen.append(sp["rel"])
    return seen


def install_patches(sglang_root: Path) -> None:
    files = _touched_files()
    for rel in files:
        p = sglang_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing SGLang file: {p}")
        bak = p.with_suffix(p.suffix + ".xmonitor.bak")
        if not bak.exists():
            shutil.copy2(p, bak)
            print(f"  [backup] {rel} -> {bak.name}")
        else:
            # Start cleanly from original backup for idempotency
            shutil.copy2(bak, p)

    for idx, sp in enumerate(PATCH_SPECS):
        p = sglang_root / sp["rel"]
        txt = p.read_text(encoding="utf-8")
        anchor = sp["anchor"]
        if anchor not in txt:
            raise RuntimeError(f"Patch #{idx+1} anchor not found in {sp['rel']}:\n{anchor[:160]}")
        if "replace_with" in sp:
            if sp.get("replace_all") == "true":
                txt = txt.replace(anchor, sp["replace_with"])
            else:
                txt = txt.replace(anchor, sp["replace_with"], 1)
        elif "insert_after" in sp:
            txt = txt.replace(anchor, anchor + sp["insert_after"], 1)
        elif "insert_before" in sp:
            txt = txt.replace(anchor, sp["insert_before"] + anchor, 1)
        p.write_text(txt, encoding="utf-8")
        print(f"  [applied {idx+1:2d}/{len(PATCH_SPECS)}] {sp['rel']}")

    # Quick syntax compile check on all 5 patched files
    import py_compile
    for rel in files:
        py_compile.compile(str(sglang_root / rel), doraise=True)
    print(f"SUCCESS: All {len(PATCH_SPECS)} hunks applied & syntax-verified across {len(files)} SGLang files.")


def uninstall_patches(sglang_root: Path) -> None:
    for rel in _touched_files():
        p = sglang_root / rel
        bak = p.with_suffix(p.suffix + ".xmonitor.bak")
        if bak.exists():
            shutil.copy2(bak, p)
            bak.unlink()
            print(f"  [restored] {rel}")


def export_unified_patch(sglang_root: Path, out_patch: Path) -> None:
    diffs = []
    for rel in _touched_files():
        p = sglang_root / rel
        bak = p.with_suffix(p.suffix + ".xmonitor.bak")
        if not bak.exists():
            raise RuntimeError(f"Backup {bak} not found; run --install first.")
        a_lines = bak.read_text(encoding="utf-8").splitlines(keepends=True)
        b_lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
        diff = difflib.unified_diff(
            a_lines, b_lines, fromfile=f"a/sglang/{rel}", tofile=f"b/sglang/{rel}", n=3
        )
        diffs.append("".join(diff))
    out_patch.parent.mkdir(parents=True, exist_ok=True)
    out_patch.write_text("".join(diffs), encoding="utf-8")
    print(f"Exported clean unified diff ({out_patch.stat().st_size} bytes) -> {out_patch}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang-root", type=Path, required=True, help="Path to installed sglang package dir")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--export-patch", type=Path, default=None)
    args = ap.parse_args()

    if args.uninstall:
        uninstall_patches(args.sglang_root)
    if args.install:
        install_patches(args.sglang_root)
    if args.export_patch:
        export_unified_patch(args.sglang_root, args.export_patch)


if __name__ == "__main__":
    main()
