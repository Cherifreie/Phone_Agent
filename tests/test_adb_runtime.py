"""Tests for injectable Android ADB runtime seams."""

from __future__ import annotations

import subprocess
import unittest

from phone_agent.adb.connection import ADBConnection, ConnectionType
from phone_agent.adb.input import detect_and_set_adb_keyboard
from phone_agent.adb.screenshot import get_screenshot


class ADBRuntimeTests(unittest.TestCase):
    def test_connect_adds_default_port(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="connected to 192.168.1.8:5555",
                stderr="",
            )

        conn = ADBConnection(command_runner=fake_runner, sleep_fn=lambda _: None)
        success, message = conn.connect("192.168.1.8")

        self.assertTrue(success)
        self.assertIn("192.168.1.8:5555", message)
        self.assertEqual(calls[0], ["adb", "connect", "192.168.1.8:5555"])

    def test_list_devices_parses_usb_and_remote_models(self) -> None:
        output = "\n".join(
            [
                "List of devices attached",
                "emulator-5554 device product:sdk_gphone64 model:Pixel_8 device:emu64",
                "192.168.1.8:5555 device product:foo model:Remote_Pixel device:bar",
            ]
        )

        def fake_runner(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout=output, stderr="")

        conn = ADBConnection(command_runner=fake_runner, sleep_fn=lambda _: None)
        devices = conn.list_devices()

        self.assertEqual(len(devices), 2)
        self.assertEqual(devices[0].connection_type, ConnectionType.USB)
        self.assertEqual(devices[1].connection_type, ConnectionType.REMOTE)
        self.assertEqual(devices[1].model, "Remote_Pixel")

    def test_detect_and_set_adb_keyboard_switches_when_needed(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd, **kwargs):
            calls.append(cmd)
            if cmd[-4:] == ["settings", "get", "secure", "default_input_method"]:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="com.example.keyboard/.ImeService",
                    stderr="",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        original_ime = detect_and_set_adb_keyboard(command_runner=fake_runner)

        self.assertEqual(original_ime, "com.example.keyboard/.ImeService")
        self.assertIn(
            ["adb", "shell", "ime", "set", "com.android.adbkeyboard/.AdbIME"],
            calls,
        )

    def test_get_screenshot_returns_fallback_when_pull_missing(self) -> None:
        def fake_runner(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        screenshot = get_screenshot(
            command_runner=fake_runner,
            path_exists=lambda _: False,
        )

        self.assertFalse(screenshot.is_sensitive)
        self.assertEqual((screenshot.width, screenshot.height), (1080, 2400))
        self.assertTrue(screenshot.base64_data)


if __name__ == "__main__":
    unittest.main()
