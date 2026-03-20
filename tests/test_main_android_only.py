"""Regression tests for the Android-only CLI surface."""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import main
from phone_agent.adb.connection import ConnectionType
from phone_agent.cli import android as android_cli


class _FakeConnection:
    def __init__(
        self,
        *,
        connect_result: tuple[bool, str] = (True, "Connected"),
        disconnect_result: tuple[bool, str] = (True, "Disconnected"),
        enable_tcpip_result: tuple[bool, str] = (True, "TCP/IP enabled"),
        device_ip: str | None = "192.168.1.23",
    ):
        self.connect_result = connect_result
        self.disconnect_result = disconnect_result
        self.enable_tcpip_result = enable_tcpip_result
        self.device_ip = device_ip

    def connect(self, address: str) -> tuple[bool, str]:
        return self.connect_result

    def disconnect(self, address: str | None = None) -> tuple[bool, str]:
        return self.disconnect_result

    def enable_tcpip(self, port: int, device_id: str | None = None) -> tuple[bool, str]:
        return self.enable_tcpip_result

    def get_device_ip(self, device_id: str | None = None) -> str | None:
        return self.device_ip


class _FakeDeviceFactory:
    def __init__(self, devices: list[object], connection: _FakeConnection):
        self._devices = devices
        self._connection = connection

    def list_devices(self) -> list[object]:
        return self._devices

    def get_connection_class(self):
        connection = self._connection

        class _ConnectionFactory:
            def __new__(cls):
                return connection

        return _ConnectionFactory


class AndroidOnlyCliTests(unittest.TestCase):
    def test_parse_args_rejects_removed_device_type_flag(self) -> None:
        with patch.object(sys, "argv", ["main.py", "--device-type", "ios"]):
            with self.assertRaises(SystemExit):
                main.parse_args()

    def test_parse_args_keeps_android_defaults(self) -> None:
        with patch.object(sys, "argv", ["main.py", "--list-apps"]):
            args = main.parse_args()

        self.assertTrue(args.list_apps)
        self.assertIsNone(args.task)
        self.assertFalse(args.plan)

    def test_parse_args_supports_plan_flag(self) -> None:
        args = main.parse_args(["--plan", "打开微信"])

        self.assertTrue(args.plan)
        self.assertEqual(args.task, "打开微信")

    def test_parse_args_requires_task_for_plan(self) -> None:
        with self.assertRaises(SystemExit):
            main.parse_args(["--plan"])

    def test_parse_args_rejects_removed_planner_flag(self) -> None:
        with self.assertRaises(SystemExit):
            main.parse_args(["--planner-model", "planner-model"])

    def test_dry_run_list_devices_prints_devices(self) -> None:
        args = main.parse_args(["--list-devices"])
        factory = _FakeDeviceFactory(
            devices=[
                SimpleNamespace(
                    device_id="emulator-5554",
                    status="device",
                    connection_type=ConnectionType.USB,
                    model="Pixel_8",
                )
            ],
            connection=_FakeConnection(),
        )
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            handled = main.handle_device_commands(args, device_factory=factory)

        self.assertTrue(handled)
        output = buffer.getvalue()
        self.assertIn("Connected Android devices", output)
        self.assertIn("emulator-5554", output)
        self.assertIn("Pixel_8", output)

    def test_dry_run_connect_failure_surface(self) -> None:
        args = main.parse_args(["--connect", "192.168.1.8"])
        factory = _FakeDeviceFactory(
            devices=[],
            connection=_FakeConnection(connect_result=(False, "connect failed")),
        )
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            handled = main.handle_device_commands(args, device_factory=factory)

        self.assertTrue(handled)
        self.assertIn("connect failed", buffer.getvalue())
        self.assertIsNone(args.device_id)

    def test_dry_run_enable_tcpip_prints_remote_hint(self) -> None:
        args = main.parse_args(["--enable-tcpip"])
        factory = _FakeDeviceFactory(
            devices=[],
            connection=_FakeConnection(
                enable_tcpip_result=(True, "TCP/IP enabled"),
                device_ip="192.168.1.23",
            ),
        )
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            handled = main.handle_device_commands(args, device_factory=factory)

        self.assertTrue(handled)
        output = buffer.getvalue()
        self.assertIn("TCP/IP enabled", output)
        self.assertIn("python main.py --connect 192.168.1.23:5555", output)

    def test_run_plan_mode_prints_raw_output(self) -> None:
        args = main.parse_args(["--plan", "打开微信"])
        buffer = io.StringIO()

        with (
            redirect_stdout(buffer),
            patch("phone_agent.cli.android.build_deepseek_plan_model_config") as build_config,
            patch("phone_agent.cli.android.PlannerClient") as planner_client_class,
        ):
            build_config.return_value = SimpleNamespace(name="deepseek-config")
            planner_client = planner_client_class.return_value
            planner_client.plan.return_value = SimpleNamespace(
                plan_text="<plan>1. 打开微信",
                raw_content="<plan>1. 打开微信\n现在开始执行第一步",
                source="model",
            )
            android_cli.run_plan_mode("打开微信", args)

        planner_client_class.assert_called_once_with(build_config.return_value)
        self.assertEqual(
            buffer.getvalue().strip(),
            "<plan>1. 打开微信\n现在开始执行第一步",
        )


if __name__ == "__main__":
    unittest.main()
