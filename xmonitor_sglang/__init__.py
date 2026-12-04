"""Self-contained zero-edit SGLang serving engine integration for `x_monitor`."""

from .plugin import apply_runtime_plugin, register_plugin

__all__ = ["apply_runtime_plugin", "register_plugin"]
