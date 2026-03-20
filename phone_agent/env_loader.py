"""Utilities for loading local ignored environment files."""

from __future__ import annotations

import os
from pathlib import Path


def _parse_env_line(raw_line: str) -> tuple[str, str] | None:
    line = raw_line.strip()
    if not line or line.startswith("#"):
        return None

    if line.startswith("export "):
        line = line[len("export ") :].strip()

    if "=" not in line:
        return None

    key, value = line.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not key:
        return None

    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]

    return key, value


def load_local_env(base_dir: str | Path | None = None) -> list[Path]:
    """Load ignored local env files without overriding real shell env vars."""

    project_root = Path(base_dir or Path(__file__).resolve().parents[1])
    candidates = [project_root / ".env", project_root / ".env.local"]
    loaded_files: list[Path] = []
    loaded_keys: set[str] = set()
    initial_keys = set(os.environ)

    for env_path in candidates:
        if not env_path.exists():
            continue

        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            parsed = _parse_env_line(raw_line)
            if parsed is None:
                continue

            key, value = parsed
            if key in initial_keys and key not in loaded_keys:
                continue

            os.environ[key] = value
            loaded_keys.add(key)

        loaded_files.append(env_path)

    return loaded_files
