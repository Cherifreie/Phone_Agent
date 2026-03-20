"""Main PhoneAgent class for orchestrating phone automation."""

import json
import traceback
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Callable
from uuid import uuid4

from phone_agent.actions import ActionHandler
from phone_agent.actions.handler import do, finish, parse_action
from phone_agent.compiler.planner_client import PlannerClient
from phone_agent.config import get_messages, get_system_prompt
from phone_agent.config.feature_flags import FeatureFlags
from phone_agent.device_factory import get_device_factory
from phone_agent.governor import ExecutionSnapshot, SimpleExecutionGovernor
from phone_agent.memory import MemoryRepository, TaskLogRecord
from phone_agent.middleware import FirstTurnBootstrapManager, PreparedFirstTurn
from phone_agent.model import ModelClient, ModelConfig
from phone_agent.model.client import MessageBuilder


@dataclass
class AgentConfig:
    """Configuration for the PhoneAgent."""

    max_steps: int = 100
    device_id: str | None = None
    lang: str = "cn"
    system_prompt: str | None = None
    verbose: bool = True
    app_hint: str | None = None
    memory_db_path: str = "phone_agent_data.sqlite3"
    max_profile_chars: int = 600
    feature_flags: FeatureFlags | None = None
    planner_mode: str = "rule"
    planner_model_config: ModelConfig | None = None

    def __post_init__(self):
        if self.system_prompt is None:
            self.system_prompt = get_system_prompt(self.lang)
        if self.feature_flags is None:
            self.feature_flags = FeatureFlags.from_env()


@dataclass
class StepResult:
    """Result of a single agent step."""

    success: bool
    finished: bool
    action: dict[str, Any] | None
    thinking: str
    message: str | None = None


class PhoneAgent:
    """
    AI-powered agent for automating Android phone interactions.

    The agent uses a vision-language model to understand screen content
    and decide on actions to complete user tasks.

    Args:
        model_config: Configuration for the AI model.
        agent_config: Configuration for the agent behavior.
        confirmation_callback: Optional callback for sensitive action confirmation.
        takeover_callback: Optional callback for takeover requests.

    Example:
        >>> from phone_agent import PhoneAgent
        >>> from phone_agent.model import ModelConfig
        >>>
        >>> model_config = ModelConfig(base_url="http://localhost:8000/v1")
        >>> agent = PhoneAgent(model_config)
        >>> agent.run("Open WeChat and send a message to John")
    """

    def __init__(
        self,
        model_config: ModelConfig | None = None,
        agent_config: AgentConfig | None = None,
        confirmation_callback: Callable[[str], bool] | None = None,
        takeover_callback: Callable[[str], None] | None = None,
    ):
        self.model_config = model_config or ModelConfig()
        self.agent_config = agent_config or AgentConfig()

        self.model_client = ModelClient(self.model_config)
        self.action_handler = ActionHandler(
            device_id=self.agent_config.device_id,
            confirmation_callback=confirmation_callback,
            takeover_callback=takeover_callback,
        )

        self._context: list[dict[str, Any]] = []
        self._step_count = 0
        self._current_task: str | None = None
        self._prepared_first_turn: PreparedFirstTurn | None = None
        self._action_history: list[str] = []
        self._memory_repository: MemoryRepository | None = None
        self._bootstrap_manager: FirstTurnBootstrapManager | None = None
        self._execution_governor: SimpleExecutionGovernor | None = None

        if (
            self.agent_config.feature_flags.enable_first_turn_enhancement
            or self.agent_config.feature_flags.enable_task_logging
        ):
            self._memory_repository = MemoryRepository(self.agent_config.memory_db_path)
        if self.agent_config.feature_flags.enable_first_turn_enhancement:
            self._bootstrap_manager = FirstTurnBootstrapManager(
                repository=self._memory_repository or MemoryRepository(self.agent_config.memory_db_path),
                max_profile_chars=self.agent_config.max_profile_chars,
                planner_client=(
                    PlannerClient(self.agent_config.planner_model_config or self.model_config)
                    if self.agent_config.planner_mode == "model"
                    else None
                ),
            )
        if self.agent_config.feature_flags.enable_execution_governor:
            self._execution_governor = SimpleExecutionGovernor()

    def run(self, task: str) -> str:
        """
        Run the agent to complete a task.

        Args:
            task: Natural language description of the task.

        Returns:
            Final message from the agent.
        """
        self._context = []
        self._step_count = 0
        self._current_task = task
        self._prepared_first_turn = None
        self._action_history = []

        # First step with user prompt
        result = self._execute_step(task, is_first=True)

        if result.finished:
            self._finalize_task(result.message or "Task completed")
            return result.message or "Task completed"

        # Continue until finished or max steps reached
        while self._step_count < self.agent_config.max_steps:
            result = self._execute_step(is_first=False)

            if result.finished:
                self._finalize_task(result.message or "Task completed")
                return result.message or "Task completed"

        self._finalize_task("Max steps reached")
        return "Max steps reached"

    def step(self, task: str | None = None) -> StepResult:
        """
        Execute a single step of the agent.

        Useful for manual control or debugging.

        Args:
            task: Task description (only needed for first step).

        Returns:
            StepResult with step details.
        """
        is_first = len(self._context) == 0

        if is_first and not task:
            raise ValueError("Task is required for the first step")

        return self._execute_step(task, is_first)

    def reset(self) -> None:
        """Reset the agent state for a new task."""
        self._context = []
        self._step_count = 0
        self._current_task = None
        self._prepared_first_turn = None
        self._action_history = []

    def _execute_step(
        self, user_prompt: str | None = None, is_first: bool = False
    ) -> StepResult:
        """Execute a single step of the agent loop."""
        self._step_count += 1

        # Capture current screen state
        device_factory = get_device_factory()
        screenshot = device_factory.get_screenshot(self.agent_config.device_id)
        current_app = device_factory.get_current_app(self.agent_config.device_id)

        # Build messages
        if is_first:
            self._context.append(
                MessageBuilder.create_system_message(self.agent_config.system_prompt)
            )

            screen_info = MessageBuilder.build_screen_info(current_app)
            text_content = f"{self._prepare_first_turn_prompt(user_prompt or '')}\n\n{screen_info}"

            self._context.append(
                MessageBuilder.create_user_message(
                    text=text_content, image_base64=screenshot.base64_data
                )
            )
        else:
            screen_info = MessageBuilder.build_screen_info(current_app)
            execution_context = self._build_followup_execution_context(current_app)
            text_content = f"{execution_context}\n\n** Screen Info **\n\n{screen_info}"

            self._context.append(
                MessageBuilder.create_user_message(
                    text=text_content, image_base64=screenshot.base64_data
                )
            )

        # Get model response
        try:
            msgs = get_messages(self.agent_config.lang)
            print("\n" + "=" * 50)
            print(f"💭 {msgs['thinking']}:")
            print("-" * 50)
            response = self.model_client.request(self._context)
        except Exception as e:
            if self.agent_config.verbose:
                traceback.print_exc()
            return StepResult(
                success=False,
                finished=True,
                action=None,
                thinking="",
                message=f"Model error: {e}",
            )

        # Parse action from response
        try:
            action = parse_action(response.action)
        except ValueError:
            if self.agent_config.verbose:
                traceback.print_exc()
            action = finish(message=response.action)

        if self.agent_config.verbose:
            # Print thinking process
            print("-" * 50)
            print(f"🎯 {msgs['action']}:")
            print(json.dumps(action, ensure_ascii=False, indent=2))
            print("=" * 50 + "\n")

        # Remove image from context to save space
        self._context[-1] = MessageBuilder.remove_images_from_message(self._context[-1])

        # Execute action
        try:
            result = self.action_handler.execute(
                action, screenshot.width, screenshot.height
            )
        except Exception as e:
            if self.agent_config.verbose:
                traceback.print_exc()
            result = self.action_handler.execute(
                finish(message=str(e)), screenshot.width, screenshot.height
            )

        self._record_action(action, result.message)

        # Add assistant response to context
        self._context.append(
            MessageBuilder.create_assistant_message(
                f"<think>{response.thinking}</think><answer>{response.action}</answer>"
            )
        )

        # Check if finished
        finished = action.get("_metadata") == "finish" or result.should_finish

        if finished and self.agent_config.verbose:
            msgs = get_messages(self.agent_config.lang)
            print("\n" + "🎉 " + "=" * 48)
            print(
                f"✅ {msgs['task_completed']}: {result.message or action.get('message', msgs['done'])}"
            )
            print("=" * 50 + "\n")

        return StepResult(
            success=result.success,
            finished=finished,
            action=action,
            thinking=response.thinking,
            message=result.message or action.get("message"),
        )

    @property
    def context(self) -> list[dict[str, Any]]:
        """Get the current conversation context."""
        return self._context.copy()

    @property
    def step_count(self) -> int:
        """Get the current step count."""
        return self._step_count

    def _prepare_first_turn_prompt(self, task: str) -> str:
        if not self._bootstrap_manager:
            return task

        try:
            self._prepared_first_turn = self._bootstrap_manager.prepare(
                raw_query=task,
                app_hint=self.agent_config.app_hint,
            )
            return self._prepared_first_turn.first_turn_context
        except Exception:
            if self.agent_config.verbose:
                traceback.print_exc()
            self._prepared_first_turn = None
            return task

    def _record_action(self, action: dict[str, Any] | None, message: str | None) -> None:
        if not action:
            return

        action_name = action.get("action") or action.get("_metadata", "unknown")
        detail = (
            action.get("app")
            or action.get("message")
            or action.get("text")
            or action.get("duration")
        )
        summary = str(action_name)
        if detail:
            summary = f"{summary}({detail})"
        if message:
            summary = f"{summary} -> {message}"
        self._action_history.append(summary)

    def _finalize_task(self, final_message: str) -> None:
        if (
            not self._memory_repository
            or not self.agent_config.feature_flags.enable_task_logging
            or not self._current_task
        ):
            return

        compiled_task = (
            self._prepared_first_turn.compiled_task
            if self._prepared_first_turn
            else {
                "task_type": "agent",
                "task_summary": self._current_task,
            }
        )
        record = TaskLogRecord(
            task_id=str(uuid4()),
            task_type=str(compiled_task["task_type"]),
            app=self.agent_config.app_hint,
            raw_query=self._current_task,
            task_summary=str(compiled_task["task_summary"]),
            trajectory_summary=self._build_trajectory_summary(),
            result_summary=final_message,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        try:
            self._memory_repository.write_task_log(record)
        except Exception:
            if self.agent_config.verbose:
                traceback.print_exc()

    def _build_trajectory_summary(self) -> str:
        if not self._action_history:
            return "任务在首轮即终止，未产生有效设备动作。"
        actions = "；".join(self._action_history[:5])
        return f"共执行 {len(self._action_history)} 步，关键动作：{actions}"

    def _build_followup_execution_context(self, current_app: str) -> str:
        if not self._execution_governor or not self._current_task:
            return "【执行态治理】\n根据当前页面继续推进任务。"

        compiled_task = self._prepared_first_turn.compiled_task if self._prepared_first_turn else {}
        snapshot = ExecutionSnapshot(
            step_count=self._step_count,
            current_app=current_app,
            task_type=str(compiled_task.get("task_type", "agent")),
            task_summary=str(compiled_task.get("task_summary", self._current_task)),
            raw_query=self._current_task,
            missing_info=[str(item) for item in compiled_task.get("missing_info", [])],
            recent_actions=self._action_history,
        )
        return self._execution_governor.build_context(snapshot)
