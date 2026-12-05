"""Load config/default.yaml, overridden by config/local.yaml if present."""
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def _deep_update(base: dict, new: dict) -> dict:
    """Merge `new` into `base` recursively (nested keys of `new` replace only those keys)."""
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config() -> dict:
    """Configuration of the project: config/default.yaml, with the keys of config/local.yaml (git-ignored,
    personal data paths) overriding it when that file exists.

    Returns:
        The configuration as nested dicts.
    """
    cfg = yaml.safe_load((REPO_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    local = REPO_ROOT / "config" / "local.yaml"
    if local.exists():
        _deep_update(cfg, yaml.safe_load(local.read_text(encoding="utf-8")) or {})
    return cfg


def path(cfg: dict, key: str) -> Path:
    """Absolute path of a configured file or folder.

    Args:
        cfg: configuration (`load_config`).
        key: key of cfg["paths"], e.g. "psa_hourly".
    Returns:
        The path as written in the config if absolute, otherwise resolved from the repo root.
    """
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()
