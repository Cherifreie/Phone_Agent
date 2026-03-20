"""Tests for local env autoloading."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from phone_agent.env_loader import load_local_env


class EnvLoaderTests(unittest.TestCase):
    def test_load_local_env_reads_env_local(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / ".env.local"
            env_path.write_text(
                "\n".join(
                    [
                        "PHONE_AGENT_BASE_URL=https://open.bigmodel.cn/api/paas/v4",
                        "PHONE_AGENT_MODEL=autoglm-phone",
                    ]
                ),
                encoding="utf-8",
            )

            old_base_url = os.environ.pop("PHONE_AGENT_BASE_URL", None)
            old_model = os.environ.pop("PHONE_AGENT_MODEL", None)
            try:
                loaded_files = load_local_env(temp_dir)
                self.assertEqual([path.name for path in loaded_files], [".env.local"])
                self.assertEqual(
                    os.environ["PHONE_AGENT_BASE_URL"],
                    "https://open.bigmodel.cn/api/paas/v4",
                )
                self.assertEqual(os.environ["PHONE_AGENT_MODEL"], "autoglm-phone")
            finally:
                if old_base_url is None:
                    os.environ.pop("PHONE_AGENT_BASE_URL", None)
                else:
                    os.environ["PHONE_AGENT_BASE_URL"] = old_base_url

                if old_model is None:
                    os.environ.pop("PHONE_AGENT_MODEL", None)
                else:
                    os.environ["PHONE_AGENT_MODEL"] = old_model

    def test_load_local_env_preserves_real_shell_env(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / ".env.local"
            env_path.write_text(
                "PHONE_AGENT_MODEL=autoglm-phone\n",
                encoding="utf-8",
            )

            old_model = os.environ.get("PHONE_AGENT_MODEL")
            os.environ["PHONE_AGENT_MODEL"] = "shell-model"
            try:
                load_local_env(temp_dir)
                self.assertEqual(os.environ["PHONE_AGENT_MODEL"], "shell-model")
            finally:
                if old_model is None:
                    os.environ.pop("PHONE_AGENT_MODEL", None)
                else:
                    os.environ["PHONE_AGENT_MODEL"] = old_model


if __name__ == "__main__":
    unittest.main()
