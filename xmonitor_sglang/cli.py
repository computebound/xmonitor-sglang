"""`xmonitor-sglang` CLI — Plug-and-Play Installer & Launcher for SGLang.

Commands:
  xmonitor-sglang status              Inspect installed SGLang version & patch status
  xmonitor-sglang install             Auto-detect installed SGLang & apply reversible 5-file patch
  xmonitor-sglang uninstall           Restore vanilla SGLang from backups
  xmonitor-sglang export-patch <path> Export clean unified diff against vanilla SGLang
  xmonitor-sglang serve [args...]     Launch `sglang.launch_server` with `--enable-xmonitor` pre-wired
                                      (uses static patch if installed, or zero-file-edit runtime plugin!)
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path


def _find_sglang_root(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        raise SystemExit("ERROR: `sglang` is not installed in this Python environment. Pass --sglang-root or activate your SGLang venv.")
    return Path(spec.origin).resolve().parent


def _load_patcher():
    plugin_root = Path(__file__).resolve().parents[2]
    if str(plugin_root) not in sys.path:
        sys.path.insert(0, str(plugin_root))
    import install_xmonitor_sglang as patcher
    return patcher


def cmd_status(args: argparse.Namespace) -> None:
    root = _find_sglang_root(args.sglang_root)
    import sglang
    ver = getattr(sglang, "__version__", "unknown")
    patcher = _load_patcher()
    patched = []
    unpatched = []
    for rel in patcher._touched_files():
        p = root / rel
        if p.exists() and patcher.MARKER in p.read_text(encoding="utf-8"):
            patched.append(rel)
        else:
            unpatched.append(rel)
    print(f"SGLang version : {ver}")
    print(f"SGLang root    : {root}")
    print(f"Static patch   : {'INSTALLED' if not unpatched else ('PARTIAL' if patched else 'NOT INSTALLED')} ({len(patched)}/{len(patched)+len(unpatched)} files)")
    if unpatched:
        print("  Tip: run `xmonitor-sglang install` to enable plain `python -m sglang.launch_server --enable-xmonitor`")
        print("       or run `xmonitor-sglang serve ...` directly for zero-file-edit runtime plugin mode.")


def cmd_install(args: argparse.Namespace) -> None:
    root = _find_sglang_root(args.sglang_root)
    patcher = _load_patcher()
    patcher.install_patches(root)


def cmd_uninstall(args: argparse.Namespace) -> None:
    root = _find_sglang_root(args.sglang_root)
    patcher = _load_patcher()
    patcher.uninstall_patches(root)


def cmd_export_patch(args: argparse.Namespace) -> None:
    root = _find_sglang_root(args.sglang_root)
    patcher = _load_patcher()
    patcher.export_unified_patch(root, Path(args.output))


def cmd_serve(args: argparse.Namespace, extra_sglang_args: list[str]) -> None:
    """Launch SGLang with x_monitor active (automatically enables zero-edit autoload if unpatched)."""
    env = os.environ.copy()
    autoload_dir = str(Path(__file__).resolve().parent / "_autoload")
    pkg_root = str(Path(__file__).resolve().parent.parent.parent)
    prev_pp = env.get("PYTHONPATH", "")
    parts = [autoload_dir, pkg_root] + ([prev_pp] if prev_pp else [])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["XMONITOR_SGLANG_AUTOLOAD"] = "1"
    env.setdefault("SGLANG_PLUGINS", "xmonitor")

    cmd = [sys.executable, "-m", "sglang.launch_server"]
    if "--enable-xmonitor" not in extra_sglang_args:
        cmd.append("--enable-xmonitor")
    cmd.extend(extra_sglang_args)
    print(f"[xmonitor-sglang] Exec: {' '.join(cmd)}", flush=True)
    raise SystemExit(subprocess.call(cmd, env=env))


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="xmonitor-sglang",
        description="Plug-and-play SGLang plugin installer & launcher for read-only `x_monitor` telemetry.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_st = sub.add_parser("status", help="Inspect SGLang version and x_monitor patch status")
    p_st.add_argument("--sglang-root", default=None)

    p_in = sub.add_parser("install", help="Apply reversible 5-file x_monitor patch to installed SGLang")
    p_in.add_argument("--sglang-root", default=None)

    p_un = sub.add_parser("uninstall", help="Restore vanilla SGLang from .xmonitor.bak backups")
    p_un.add_argument("--sglang-root", default=None)

    p_ex = sub.add_parser("export-patch", help="Export unified diff against vanilla SGLang")
    p_ex.add_argument("output", help="Destination .patch file path")
    p_ex.add_argument("--sglang-root", default=None)

    sub.add_parser("serve", help="Launch sglang.launch_server with x_monitor plugin enabled (passes all remaining flags to SGLang)")

    if len(sys.argv) >= 2 and sys.argv[1] == "serve":
        cmd_serve(argparse.Namespace(), sys.argv[2:])
        return

    args = ap.parse_args()
    if args.command == "status":
        cmd_status(args)
    elif args.command == "install":
        cmd_install(args)
    elif args.command == "uninstall":
        cmd_uninstall(args)
    elif args.command == "export-patch":
        cmd_export_patch(args)


if __name__ == "__main__":
    main()
