from enum import Enum
import json
from typing import Any, Optional

from pydantic import BaseModel, Field


class StopReason(str, Enum):
    """Lý do kết thúc vòng lặp xử lý của agent."""

    COMPLETED = "completed"
    BUDGET_EXHAUSTED = "budget_exhausted"
    LOOP_DETECTED = "loop_detected"
    API_ERROR = "api_error"


class StepBudget(BaseModel):
    """Ngân sách bước thực thi và lượt gọi tool (theo mẫu s1_03)."""

    max_steps: int = Field(default=6, ge=1, description="Số bước gọi LLM tối đa.")
    max_tool_calls: int = Field(default=10, ge=1, description="Số lượt gọi tool tối đa.")
    steps_used: int = Field(default=0, ge=0, description="Số bước đã sử dụng.")
    tool_calls_used: int = Field(default=0, ge=0, description="Số lượt gọi tool đã sử dụng.")

    @property
    def remaining_steps(self) -> int:
        return max(0, self.max_steps - self.steps_used)

    @property
    def remaining_tool_calls(self) -> int:
        return max(0, self.max_tool_calls - self.tool_calls_used)

    @property
    def is_exhausted(self) -> bool:
        return (
            self.steps_used >= self.max_steps
            or self.tool_calls_used >= self.max_tool_calls
        )

    def can_take_step(self) -> bool:
        return self.steps_used < self.max_steps

    def can_call_tool(self) -> bool:
        return self.tool_calls_used < self.max_tool_calls

    def consume_step(self) -> int:
        if not self.can_take_step():
            raise RuntimeError("Đã hết ngân sách bước thực thi (max_steps).")
        self.steps_used += 1
        return self.steps_used

    def consume_tool_call(self) -> int:
        if not self.can_call_tool():
            raise RuntimeError("Đã hết ngân sách lượt gọi tool (max_tool_calls).")
        self.tool_calls_used += 1
        return self.tool_calls_used


class LoopCheckResult(BaseModel):
    """Kết quả kiểm tra phát hiện vòng lặp gọi tool."""

    is_loop: bool = False
    pattern: Optional[str] = None
    reason: Optional[str] = None
    signature: Optional[str] = None


def _normalize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(k): _normalize_value(v)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    if isinstance(value, str):
        return value.strip()
    return value


def canonicalize_tool_call(tool_name: str, arguments: Any) -> str:
    """Chuẩn hóa chữ ký lời gọi tool để phát hiện trùng lặp chính xác."""
    if arguments is None:
        parsed: Any = {}
    elif isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            parsed = arguments.strip()
    else:
        parsed = arguments

    normalized = _normalize_value(parsed)
    serialized = json.dumps(
        normalized,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"{tool_name}:{serialized}"


class LoopDetector:
    """Bộ phát hiện lặp lời gọi tool (theo mẫu s1_04)."""

    def __init__(
        self,
        max_identical_calls: int = 2,
        max_cycle_length: int = 3,
        max_consecutive_failures: int = 3,
    ) -> None:
        if max_identical_calls < 2:
            raise ValueError("max_identical_calls phải >= 2.")
        if max_cycle_length < 2:
            raise ValueError("max_cycle_length phải >= 2.")
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures phải >= 1.")

        self.max_identical_calls = max_identical_calls
        self.max_cycle_length = max_cycle_length
        self.max_consecutive_failures = max_consecutive_failures
        self._history: list[str] = []
        self._counts: dict[str, int] = {}
        self._last_failed_tool: Optional[str] = None
        self._consecutive_failures: int = 0

    def check_and_record_call(self, tool_name: str, arguments: Any) -> LoopCheckResult:
        """Kiểm tra lặp giống hệt hoặc lặp theo chu kỳ trước khi thực thi tool."""
        signature = canonicalize_tool_call(tool_name, arguments)

        next_count = self._counts.get(signature, 0) + 1
        if next_count >= self.max_identical_calls:
            return LoopCheckResult(
                is_loop=True,
                pattern="exact_repeat",
                reason=(
                    f"Phát hiện gọi lặp lại cùng tool và tham số ({signature}) "
                    f"lần thứ {next_count}."
                ),
                signature=signature,
            )

        candidate = self._history + [signature]
        for cycle_len in range(2, self.max_cycle_length + 1):
            if len(candidate) >= 2 * cycle_len:
                if candidate[-cycle_len:] == candidate[-2 * cycle_len : -cycle_len]:
                    return LoopCheckResult(
                        is_loop=True,
                        pattern="cycle_repeat",
                        reason=(
                            f"Phát hiện chu kỳ lặp {cycle_len} bước liên tiếp "
                            f"khi gọi {signature}."
                        ),
                        signature=signature,
                    )

        self._history.append(signature)
        self._counts[signature] = next_count
        return LoopCheckResult(is_loop=False, signature=signature)

    def record_result(self, tool_name: str, result: dict[str, Any]) -> LoopCheckResult:
        """Theo dõi chuỗi thất bại liên tiếp trên cùng một tool."""
        is_failure = result.get("found") is False or bool(result.get("error"))
        if is_failure:
            if self._last_failed_tool == tool_name:
                self._consecutive_failures += 1
            else:
                self._last_failed_tool = tool_name
                self._consecutive_failures = 1

            if self._consecutive_failures >= self.max_consecutive_failures:
                return LoopCheckResult(
                    is_loop=True,
                    pattern="consecutive_failures",
                    reason=(
                        f"Tool '{tool_name}' thất bại hoặc không tìm thấy kết quả "
                        f"{self._consecutive_failures} lần liên tiếp."
                    ),
                )
        else:
            self._last_failed_tool = None
            self._consecutive_failures = 0

        return LoopCheckResult(is_loop=False)

    def reset(self) -> None:
        """Đặt lại trạng thái theo dõi lặp."""
        self._history.clear()
        self._counts.clear()
        self._last_failed_tool = None
        self._consecutive_failures = 0
