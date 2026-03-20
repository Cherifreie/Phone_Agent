"""Android CLI orchestration extracted from the top-level entrypoint."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

from openai import OpenAI

from phone_agent import PhoneAgent
from phone_agent.agent import AgentConfig
from phone_agent.compiler.planner_client import PlannerClient, build_deepseek_plan_model_config
from phone_agent.config.apps import list_supported_apps
from phone_agent.device_factory import DeviceType, get_device_factory, set_device_type
from phone_agent.model import ModelConfig


def build_parser() -> argparse.ArgumentParser:
    """Build the Android CLI argument parser."""

    parser = argparse.ArgumentParser(
        description="Phone Agent - AI-powered Android automation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py
    python main.py --plan "Open WeChat and send a message"
    python main.py --base-url http://localhost:8000/v1
    python main.py --apikey sk-xxxxx
    python main.py --device-id emulator-5554
    python main.py --connect 192.168.1.100:5555
    python main.py --list-devices
    python main.py --enable-tcpip
    python main.py --list-apps
    python main.py "Open WeChat and send a message"
        """,
    )

    parser.add_argument(
        "--base-url",
        type=str,
        default=os.getenv("PHONE_AGENT_BASE_URL", "http://localhost:8000/v1"),
        help="Model API base URL",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("PHONE_AGENT_MODEL", "autoglm-phone-9b"),
        help="Model name",
    )
    parser.add_argument(
        "--apikey",
        type=str,
        default=os.getenv("PHONE_AGENT_API_KEY", "EMPTY"),
        help="API key for model authentication",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Run planner-only mode and print the planner model raw output",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=int(os.getenv("PHONE_AGENT_MAX_STEPS", "100")),
        help="Maximum steps per task",
    )
    parser.add_argument(
        "--device-id",
        "-d",
        type=str,
        default=os.getenv("PHONE_AGENT_DEVICE_ID"),
        help="ADB device ID",
    )
    parser.add_argument(
        "--connect",
        "-c",
        type=str,
        metavar="ADDRESS",
        help="Connect to a remote Android device (for example 192.168.1.100:5555)",
    )
    parser.add_argument(
        "--disconnect",
        type=str,
        nargs="?",
        const="all",
        metavar="ADDRESS",
        help="Disconnect from a remote device (or 'all' to disconnect all)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List connected Android devices and exit",
    )
    parser.add_argument(
        "--enable-tcpip",
        type=int,
        nargs="?",
        const=5555,
        metavar="PORT",
        help="Enable TCP/IP debugging on a USB-connected Android device",
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true", help="Suppress verbose output"
    )
    parser.add_argument(
        "--list-apps", action="store_true", help="List supported Android apps and exit"
    )
    parser.add_argument(
        "--lang",
        type=str,
        choices=["cn", "en"],
        default=os.getenv("PHONE_AGENT_LANG", "cn"),
        help="Language for system prompt",
    )
    parser.add_argument(
        "task",
        nargs="?",
        type=str,
        help="Task to execute (interactive mode if not provided)",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.plan and not args.task:
        parser.error("--plan requires a task")
    return args


def check_system_requirements() -> bool:
    """Check Android runtime requirements before running the agent."""

    print("Checking Android system requirements...")
    print("-" * 50)

    if shutil.which("adb") is None:
        print("1. Checking ADB installation... FAILED")
        print("   Error: ADB is not installed or not in PATH.")
        print("   Solution:")
        print("     - macOS: brew install android-platform-tools")
        print("     - Linux: sudo apt install android-tools-adb")
        print(
            "     - Windows: Download platform-tools from https://developer.android.com/studio/releases/platform-tools"
        )
        print("-" * 50)
        return False

    try:
        result = subprocess.run(
            ["adb", "version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        version_line = (result.stdout or result.stderr).strip().splitlines()[0]
        print(f"1. Checking ADB installation... OK ({version_line})")
    except (IndexError, subprocess.TimeoutExpired):
        print("1. Checking ADB installation... FAILED")
        print("   Error: Unable to run `adb version`.")
        print("-" * 50)
        return False

    try:
        result = subprocess.run(
            ["adb", "devices"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        lines = result.stdout.strip().splitlines()
        devices = [line for line in lines[1:] if line.strip() and "\tdevice" in line]
        if not devices:
            print("2. Checking connected devices... FAILED")
            print("   Error: No Android devices connected.")
            print("   Solution:")
            print("     1. Enable USB debugging on your Android device")
            print("     2. Connect via USB and authorize the connection")
            print("     3. Or connect remotely: python main.py --connect <ip>:<port>")
            print("-" * 50)
            return False

        device_ids = [line.split("\t", 1)[0] for line in devices]
        suffix = "..." if len(device_ids) > 2 else ""
        print(
            f"2. Checking connected devices... OK ({len(device_ids)} device(s): {', '.join(device_ids[:2])}{suffix})"
        )
    except subprocess.TimeoutExpired:
        print("2. Checking connected devices... FAILED")
        print("   Error: `adb devices` timed out.")
        print("-" * 50)
        return False

    try:
        result = subprocess.run(
            ["adb", "shell", "ime", "list", "-s"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if "com.android.adbkeyboard/.AdbIME" not in result.stdout:
            print("3. Checking ADB Keyboard... FAILED")
            print("   Error: ADB Keyboard is not installed on the device.")
            print("   Solution:")
            print(
                "     1. Download APK: https://github.com/senzhk/ADBKeyBoard/blob/master/ADBKeyboard.apk"
            )
            print("     2. Install it: adb install ADBKeyboard.apk")
            print("     3. Enable it in Settings > System > Languages & Input")
            print("-" * 50)
            return False

        print("3. Checking ADB Keyboard... OK")
    except subprocess.TimeoutExpired:
        print("3. Checking ADB Keyboard... FAILED")
        print("   Error: `adb shell ime list -s` timed out.")
        print("-" * 50)
        return False

    print("-" * 50)
    print("All Android system checks passed.\n")
    return True


def check_model_api(base_url: str, model_name: str, api_key: str = "EMPTY") -> bool:
    """Check if the model API is accessible."""

    print("Checking model API...")
    print("-" * 50)

    try:
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=30.0)
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=5,
            temperature=0.0,
            stream=False,
        )

        if response.choices and len(response.choices) > 0:
            print("1. Checking API connectivity... OK")
            print("-" * 50)
            print("Model API checks passed.\n")
            return True

        print("1. Checking API connectivity... FAILED")
        print("   Error: Received empty response from API")
        print("-" * 50)
        return False
    except Exception as exc:
        print("1. Checking API connectivity... FAILED")
        error_msg = str(exc)

        if "Connection refused" in error_msg or "Connection error" in error_msg:
            print(f"   Error: Cannot connect to {base_url}")
            print("   Solution:")
            print("     1. Check if the model server is running")
            print("     2. Verify the base URL is correct")
            print(f"     3. Try: curl {base_url}/chat/completions")
        elif "timed out" in error_msg.lower() or "timeout" in error_msg.lower():
            print(f"   Error: Connection to {base_url} timed out")
            print("   Solution:")
            print("     1. Check your network connection")
            print("     2. Verify the server is responding")
        elif (
            "Name or service not known" in error_msg
            or "nodename nor servname" in error_msg
        ):
            print("   Error: Cannot resolve hostname")
            print("   Solution:")
            print("     1. Check the URL is correct")
            print("     2. Verify DNS settings")
        else:
            print(f"   Error: {error_msg}")

        print("-" * 50)
        print("Model API check failed. Please fix the issues above.")
        return False


def create_agent(args: argparse.Namespace) -> tuple[PhoneAgent, AgentConfig, ModelConfig]:
    """Create the Android agent and its configs from CLI args."""

    model_config = ModelConfig(
        base_url=args.base_url,
        model_name=args.model,
        api_key=args.apikey,
        lang=args.lang,
    )
    agent_config = AgentConfig(
        max_steps=args.max_steps,
        device_id=args.device_id,
        verbose=not args.quiet,
        lang=args.lang,
    )
    agent = PhoneAgent(
        model_config=model_config,
        agent_config=agent_config,
    )
    return agent, agent_config, model_config


def handle_device_commands(
    args: argparse.Namespace,
    device_factory=None,
) -> bool:
    """
    Handle ADB device management commands.

    Returns:
        True if a device command was handled and the process should exit.
    """

    device_factory = device_factory or get_device_factory()
    connection_class = device_factory.get_connection_class()
    conn = connection_class()

    if args.list_devices:
        devices = device_factory.list_devices()
        if not devices:
            print("No Android devices connected.")
        else:
            print("Connected Android devices:")
            print("-" * 60)
            for device in devices:
                status_icon = "OK" if device.status == "device" else "!"
                model_info = f" ({device.model})" if device.model else ""
                print(
                    f"  [{status_icon}] {device.device_id:<30} [{device.connection_type.value}]{model_info}"
                )
        return True

    if args.connect:
        print(f"Connecting to {args.connect}...")
        success, message = conn.connect(args.connect)
        print(message)
        if success:
            args.device_id = args.connect
        return not success

    if args.disconnect:
        if args.disconnect == "all":
            print("Disconnecting all remote devices...")
            success, message = conn.disconnect()
        else:
            print(f"Disconnecting from {args.disconnect}...")
            success, message = conn.disconnect(args.disconnect)
        print(message)
        return True

    if args.enable_tcpip:
        port = args.enable_tcpip
        print(f"Enabling TCP/IP debugging on port {port}...")
        success, message = conn.enable_tcpip(port, args.device_id)
        print(message)

        if success:
            ip = conn.get_device_ip(args.device_id)
            if ip:
                print("\nYou can now connect remotely using:")
                print(f"  python main.py --connect {ip}:{port}")
                print("\nOr via ADB directly:")
                print(f"  adb connect {ip}:{port}")
            else:
                print("\nCould not determine device IP. Check device WiFi settings.")
        return True

    return False


def print_runtime_header(agent_config: AgentConfig, model_config: ModelConfig) -> None:
    """Print runtime summary before task execution."""

    print("=" * 50)
    print("Phone Agent - AI-powered Android automation")
    print("=" * 50)
    print(f"Model: {model_config.model_name}")
    print(f"Base URL: {model_config.base_url}")
    print(f"Max Steps: {agent_config.max_steps}")
    print(f"Language: {agent_config.lang}")
    print("Device Type: ADB")

    devices = get_device_factory().list_devices()
    if agent_config.device_id:
        print(f"Device: {agent_config.device_id}")
    elif devices:
        print(f"Device: {devices[0].device_id} (auto-detected)")

    print("=" * 50)


def run_plan_mode(task: str, args: argparse.Namespace) -> None:
    """Call the planner prompt directly and print the raw planner output."""

    model_config = build_deepseek_plan_model_config(lang=args.lang)
    planner_client = PlannerClient(model_config)
    planner_result = planner_client.plan(
        raw_query=task,
        preference_texts=[],
        fallback_plan=[],
    )

    if planner_result.plan_text is None:
        raise RuntimeError("Planner returned empty content")

    print(_safe_console_text(planner_result.raw_content.strip()))


def _safe_console_text(text: str) -> str:
    encoding = sys.stdout.encoding or "utf-8"
    return text.encode(encoding, errors="replace").decode(encoding, errors="replace")


def run_interactive_loop(agent: PhoneAgent, args: argparse.Namespace) -> None:
    """Run the interactive Android CLI loop."""

    print("\nEntering interactive mode. Type 'quit' to exit.\n")

    while True:
        try:
            task = input("Enter your task: ").strip()
            if task.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break
            if not task:
                continue

            print()
            result = agent.run(task)
            print(f"\nResult: {result}\n")
            agent.reset()
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as exc:
            print(f"\nError: {exc}\n")


def main(argv: list[str] | None = None) -> None:
    """Run the Android CLI entrypoint."""

    args = parse_args(argv)
    set_device_type(DeviceType.ADB)

    if args.list_apps:
        print("Supported Android apps:")
        for app in sorted(list_supported_apps()):
            print(f"  - {app}")
        return

    if handle_device_commands(args):
        return

    if args.plan and args.task:
        try:
            run_plan_mode(args.task, args)
        except Exception as exc:
            print(f"Planner error: {exc}", file=sys.stderr)
            sys.exit(1)
        return

    if not check_system_requirements():
        sys.exit(1)

    if not check_model_api(args.base_url, args.model, args.apikey):
        sys.exit(1)

    agent, agent_config, model_config = create_agent(args)
    print_runtime_header(agent_config, model_config)

    if args.task:
        print(f"\nTask: {args.task}\n")
        result = agent.run(args.task)
        print(f"\nResult: {result}")
        return

    run_interactive_loop(agent, args)
