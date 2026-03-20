#!/usr/bin/env python3
"""Thin Android CLI entrypoint."""

from __future__ import annotations

from phone_agent.cli.android import (
    handle_device_commands,
    main as android_main,
    parse_args,
)
from phone_agent.env_loader import load_local_env

__all__ = ["main", "parse_args", "handle_device_commands", "load_local_env"]


def main() -> None:
    """Load local env overrides before starting the Android CLI."""

    load_local_env()
    android_main()


if __name__ == "__main__":
    main()
