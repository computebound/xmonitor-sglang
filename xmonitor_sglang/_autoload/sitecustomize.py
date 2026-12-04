"""Autoload shim for zero-file-edit `xmonitor-sglang` subprocess injection."""
import os
if os.environ.get("XMONITOR_SGLANG_AUTOLOAD", "").strip().lower() in ("1", "true", "yes", "on"):
    try:
        from xmonitor_sglang.plugin import apply_runtime_plugin
        apply_runtime_plugin()
    except Exception as _exc:
        import sys
        print(f"[xmonitor-sglang] Autoload warning: {_exc}", file=sys.stderr)
