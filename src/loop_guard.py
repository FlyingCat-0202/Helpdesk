from enum import Enum
import json
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field


class StopReason(str, Enum):
    """5 kiểu dừng vòng lặp theo slide s1_04 cùng trạng thái lỗi API."""

    COMPLETED = "completed"
    BUDGET_EXHAUSTED = "budget_exhausted"
    LOOP_DETECTED = "loop_detected"
    STUCK = "stuck"
    NEEDS_HUMAN = "needs_human"
    API_ERROR = "api_error"


class StepBudget(BaseModel):
    """Ngân sách vòng lặp 4 chiều theo slide s1_03: bước, token, thời gian, tiền."""

    max_steps: int = Field(default=6, ge=1, description="Số bước gọi LLM tối đa.")
    max_tool_calls: int = Field(default=10, ge=1, description="Số lượt gọi tool tối đa.")
    max_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        description="Ngân sách tổng số token (input + output) tối đa.",
    )
    max_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Ngân sách thời gian thực thi tối đa (giây).",
    )
    max_cost_usd: Optional[float] = Field(
        default=None,
        gt=0,
        description="Ngân sách chi phí danh nghĩa tối đa (USD).",
    )
    input_price_per_million: float = Field(
        default=0.40,
        ge=0,
        description="Đơn giá input theo FIT-AI ($0.40 / 1M tokens).",
    )
    output_price_per_million: float = Field(
        default=1.00,
        ge=0,
        description="Đơn giá output theo FIT-AI ($1.00 / 1M tokens).",
    )
    steps_used: int = Field(default=0, ge=0, description="Số bước đã sử dụng.")
    tool_calls_used: int = Field(default=0, ge=0, description="Số lượt gọi tool đã sử dụng.")
    input_tokens_used: int = Field(default=0, ge=0, description="Tổng input token đã sử dụng.")
    output_tokens_used: int = Field(default=0, ge=0, description="Tổng output token đã sử dụng.")
    elapsed_seconds: float = Field(default=0.0, ge=0.0, description="Thời gian đã sử dụng (giây).")

    @property
    def remaining_steps(self) -> int:
        return max(0, self.max_steps - self.steps_used)

    @property
    def remaining_tool_calls(self) -> int:
        return max(0, self.max_tool_calls - self.tool_calls_used)

    @property
    def total_tokens_used(self) -> int:
        return self.input_tokens_used + self.output_tokens_used

    @property
    def cost_usd_used(self) -> float:
        return (
            (self.input_tokens_used / 1_000_000.0) * self.input_price_per_million
            + (self.output_tokens_used / 1_000_000.0) * self.output_price_per_million
        )

    @property
    def is_exhausted(self) -> bool:
        return self.exhausted_reason() is not None

    def record_usage(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Số token ghi nhận phải >= 0.")
        self.input_tokens_used += int(input_tokens)
        self.output_tokens_used += int(output_tokens)

    def update_elapsed(self, elapsed_seconds: float) -> None:
        self.elapsed_seconds = max(0.0, float(elapsed_seconds))

    def _runtime_exhausted_reason(self) -> Optional[str]:
        if self.max_tokens is not None and self.total_tokens_used >= self.max_tokens:
            return f"Đã hết ngân sách token ({self.total_tokens_used}/{self.max_tokens} tokens)."
        if self.max_seconds is not None and self.elapsed_seconds >= self.max_seconds:
            return (
                f"Đã hết ngân sách thời gian "
                f"({self.elapsed_seconds:.2f}s/{self.max_seconds:.2f}s)."
            )
        if self.max_cost_usd is not None and self.cost_usd_used >= self.max_cost_usd:
            return (
                f"Đã hết ngân sách chi phí "
                f"(${self.cost_usd_used:.6f}/${self.max_cost_usd:.6f} USD)."
            )
        return None

    def tool_exhausted_reason(self) -> Optional[str]:
        runtime_reason = self._runtime_exhausted_reason()
        if runtime_reason is not None:
            return runtime_reason
        if self.tool_calls_used >= self.max_tool_calls:
            return (
                f"Đã hết ngân sách lượt gọi tool "
                f"({self.tool_calls_used}/{self.max_tool_calls} lượt)."
            )
        return None

    def exhausted_reason(self) -> Optional[str]:
        if self.steps_used >= self.max_steps:
            return f"Đã hết ngân sách bước ({self.steps_used}/{self.max_steps} bước)."
        return self.tool_exhausted_reason()

    def can_take_step(self) -> bool:
        return self.steps_used < self.max_steps and self._runtime_exhausted_reason() is None

    def can_call_tool(self) -> bool:
        return self.tool_exhausted_reason() is None

    def consume_step(self) -> int:
        if not self.can_take_step():
            raise RuntimeError(
                self.exhausted_reason()
                or "Đã hết ngân sách bước thực thi (max_steps)."
            )
        self.steps_used += 1
        return self.steps_used

    def consume_tool_call(self) -> int:
        if not self.can_call_tool():
            raise RuntimeError(
                self.tool_exhausted_reason()
                or "Đã hết ngân sách lượt gọi tool (max_tool_calls)."
            )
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


def _serialize_normalized(value: Any) -> str:
    if isinstance(value, str):
        try:
            parsed: Any = json.loads(value)
        except json.JSONDecodeError:
            parsed = value.strip()
    elif value is None:
        parsed = {}
    else:
        parsed = value

    normalized = _normalize_value(parsed)
    return json.dumps(
        normalized,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def canonicalize_tool_call(tool_name: str, arguments: Any) -> str:
    """Chuẩn hóa chữ ký lời gọi tool để phát hiện trùng lặp chính xác."""
    serialized = _serialize_normalized(arguments)
    return f"{tool_name}:{serialized}"


def canonicalize_observation(result: Any) -> str:
    """Chuẩn hóa kết quả trả về của tool để phát hiện trùng observation."""
    return _serialize_normalized(result)


_META_KEYS = {"found", "count", "message", "ok", "step", "attempt", "timestamp"}


def extract_progress_keys(result: Any) -> frozenset[str]:
    """Trích xuất tập dữ kiện/thực thể mới từ kết quả tool để đo tiến triển."""
    if not isinstance(result, dict):
        return frozenset()

    if result.get("error") or result.get("ok") is False or result.get("found") is False:
        return frozenset()

    status = str(result.get("status", "")).strip().lower()
    if status in {"error", "failed", "not_found", "empty"}:
        return frozenset()

    facts: set[str] = set()

    orders = result.get("orders")
    if isinstance(orders, list):
        for order in orders:
            if isinstance(order, dict) and order.get("order_id"):
                facts.add(f"order:{order['order_id']}")

    items = result.get("items")
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                if item.get("sku"):
                    facts.add(f"sku:{item['sku']}")
                elif item.get("id"):
                    facts.add(f"item:{item['id']}")
                else:
                    facts.add(f"item:{canonicalize_observation(item)}")

    for direct_key in ("order_id", "sku", "product_id", "id"):
        if result.get(direct_key):
            facts.add(f"{direct_key}:{result[direct_key]}")

    for list_key in ("facts", "entities", "records", "results"):
        seq = result.get(list_key)
        if isinstance(seq, list):
            for entry in seq:
                if entry is not None and entry != "":
                    facts.add(f"{list_key}:{canonicalize_observation(entry)}")

    if not facts:
        for key, value in result.items():
            if key in _META_KEYS or key in {"orders", "items", "facts", "entities", "records", "results"}:
                continue
            if value is None or value == "" or value == [] or value == {}:
                continue
            facts.add(f"kv:{key}:{canonicalize_observation(value)}")

    return frozenset(facts)


class LoopDetector:
    """Bộ phát hiện lặp theo 3 tín hiệu của slide s1_04:

    1. Trùng action (`duplicate_action`) trong cửa sổ trượt, kèm chu kỳ (`cycle_repeat`).
    2. Trùng observation (`duplicate_observation`) dù đối số có thể khác nhau.
    3. Không tiến triển (`no_progress`) qua N lượt gọi tool liên tiếp.
    """

    def __init__(
        self,
        window_size: int = 6,
        max_identical_calls: int = 3,
        max_identical_observations: int = 3,
        max_no_progress_steps: int = 3,
        max_cycle_length: int = 3,
        progress_extractor: Optional[Callable[[Any], frozenset[str]]] = None,
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size phải >= 2.")
        if max_identical_calls < 2:
            raise ValueError("max_identical_calls phải >= 2.")
        if max_identical_observations < 2:
            raise ValueError("max_identical_observations phải >= 2.")
        if max_no_progress_steps < 2:
            raise ValueError("max_no_progress_steps phải >= 2.")
        if max_cycle_length < 2:
            raise ValueError("max_cycle_length phải >= 2.")

        self.window_size = window_size
        self.max_identical_calls = max_identical_calls
        self.max_identical_observations = max_identical_observations
        self.max_no_progress_steps = max_no_progress_steps
        self.max_cycle_length = max_cycle_length
        self._progress_extractor = progress_extractor or extract_progress_keys

        self._action_history: list[str] = []
        self._observation_history: list[str] = []
        self._known_facts: set[str] = set()
        self._no_progress_streak: int = 0

    def reset(self) -> None:
        self._action_history.clear()
        self._observation_history.clear()
        self._known_facts.clear()
        self._no_progress_streak = 0

    def check_and_record_call(self, tool_name: str, arguments: Any) -> LoopCheckResult:
        signature = canonicalize_tool_call(tool_name, arguments)
        recent_actions = self._action_history[-(self.window_size - 1) :]
        window_count = recent_actions.count(signature) + 1

        if window_count >= self.max_identical_calls:
            self._action_history.append(signature)
            return LoopCheckResult(
                is_loop=True,
                pattern="duplicate_action",
                reason=(
                    f"Phát hiện trùng action: tool '{tool_name}' với cùng đối số "
                    f"lặp lại lần thứ {window_count} trong cửa sổ {self.window_size} bước."
                ),
                signature=signature,
            )

        candidate_history = [*self._action_history, signature]
        self._action_history.append(signature)

        for cycle_len in range(2, self.max_cycle_length + 1):
            if len(candidate_history) >= 2 * cycle_len:
                tail = candidate_history[-cycle_len:]
                prev = candidate_history[-2 * cycle_len : -cycle_len]
                if tail == prev and len(set(tail)) > 1:
                    return LoopCheckResult(
                        is_loop=True,
                        pattern="cycle_repeat",
                        reason=(
                            f"Phát hiện chu kỳ lặp độ dài {cycle_len} giữa các lời gọi tool."
                        ),
                        signature=signature,
                    )

        return LoopCheckResult(is_loop=False, signature=signature)

    def record_result(self, tool_name: str, result: Any) -> LoopCheckResult:
        obs_signature = canonicalize_observation(result)
        recent_obs = self._observation_history[-(self.window_size - 1) :]
        obs_count = recent_obs.count(obs_signature) + 1
        self._observation_history.append(obs_signature)

        facts = self._progress_extractor(result)
        new_facts = facts - self._known_facts
        if new_facts:
            self._known_facts.update(new_facts)
            self._no_progress_streak = 0
        else:
            self._no_progress_streak += 1

        if obs_count >= self.max_identical_observations:
            return LoopCheckResult(
                is_loop=True,
                pattern="duplicate_observation",
                reason=(
                    f"Phát hiện trùng observation: kết quả của tool '{tool_name}' "
                    f"giống hệt nhau {obs_count} lần trong cửa sổ {self.window_size} lượt."
                ),
                signature=obs_signature,
            )

        if self._no_progress_streak >= self.max_no_progress_steps:
            return LoopCheckResult(
                is_loop=True,
                pattern="no_progress",
                reason=(
                    f"Phát hiện không tiến triển: không có dữ kiện mới nào được bổ sung "
                    f"sau {self._no_progress_streak} lượt gọi tool liên tiếp."
                ),
                signature=obs_signature,
            )

        return LoopCheckResult(is_loop=False, signature=obs_signature)
