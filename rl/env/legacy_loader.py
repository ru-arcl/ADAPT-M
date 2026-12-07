import importlib.util
import os
import sys
from types import ModuleType
from typing import Optional


def load_legacy_module(
    legacy_path: str,
    module_name: str = "robotwin_legacy_rl_loop",
    extra_sys_path: Optional[str] = None,
) -> ModuleType:
    """
    Load a python file as a module even if its filename is not a valid identifier
    (e.g. '0318_*.py').
    """
    legacy_path = os.path.abspath(legacy_path)
    if not os.path.exists(legacy_path):
        raise FileNotFoundError(f"legacy script not found: {legacy_path}")

    if extra_sys_path:
        extra_sys_path = os.path.abspath(extra_sys_path)
        if extra_sys_path not in sys.path:
            sys.path.insert(0, extra_sys_path)
    # Legacy scripts may use flat imports like `from mt_act_utils import ...`.
    # Ensure the legacy script directory itself is importable.
    legacy_dir = os.path.dirname(legacy_path)
    if legacy_dir not in sys.path:
        sys.path.insert(0, legacy_dir)

    spec = importlib.util.spec_from_file_location(module_name, legacy_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to create module spec for: {legacy_path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod

