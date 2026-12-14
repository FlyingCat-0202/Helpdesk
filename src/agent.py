import json
import os
import time
from types import SimpleNamespace
from typing import Any, Callable, Optional, Union
import urllib.error
import urllib.request

from pydantic import BaseModel, Field

from src.loop_guard import LoopDetector, StepBudget, StopReason
from src.tools import TOOLS_SCHEMA, execute_tool


DEFAULT_BASE_URL = "https://api-fit.hcmus.edu.vn/v1"
DEFAULT_MODEL = "Qwen-27B"
DEFAULT_USER_AGENT = "NovaGear-Helpdesk/1.0"

SYSTEM_PROMPT = (
    "Bạn là trợ lý chăm sóc khách hàng (Helpdesk) chính thức của cửa hàng công nghệ NovaGear.\n"
    "Quy tắc phản hồi:\n"
    "1. Luôn trả lời ngắn gọn, lịch sự, chính xác bằng tiếng Việt.\n"
    "2. Khi khách hỏi về đơn hàng hoặc sản phẩm/tồn kho, hãy dùng các tool `lookup_order` "
    "và `check_inventory` để kiểm tra dữ liệu thực tế trước khi trả lời.\n"
    "3. Tuyệt đối không bịa đặt mã đơn hàng, trạng thái giao hàng, giá bán hoặc số lượng tồn kho.\n"
    "4. Nếu thiếu thông tin (như mã đơn hàng hoặc số điện thoại), hãy lịch sự hỏi lại khách hàng."
)


class ToolCallTrace(BaseModel):
    """Nhật ký một lượt gọi tool trong vòng lặp agent."""

    step: int
    tool_name: str
    arguments: Any = None
    result: Optional[dict[str, Any]] = None
    blocked_by_loop_detector: bool = False
    blocked_by_budget: bool = False


class AgentResult(BaseModel):
    """Kết quả cuối cùng sau khi kết thúc vòng lặp xử lý của HelpdeskAgent."""

    answer: str
    stop_reason: StopReason
    steps_used: int
    tool_calls_used: int
    max_steps: int
    max_tool_calls: int
    loop_detail: Optional[str] = None
    error_detail: Optional[str] = None
    traces: list[ToolCallTrace] = Field(default_factory=list)
    messages: list[dict[str, Any]] = Field(default_factory=list)


class FITAIAPIError(RuntimeError):
    """Lỗi gọi API từ FIT-AI gateway kèm HTTP status code."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        is_budget_exceeded: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.is_budget_exceeded = is_budget_exceeded


class _UrllibChatCompletions:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = 60.0,
    ) -> None:
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._user_agent = user_agent
        self._timeout = timeout

    def create(self, **kwargs: Any) -> SimpleNamespace:
        payload = json.dumps(kwargs, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self._endpoint,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
                "User-Agent": self._user_agent,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise FITAIAPIError(
                f"HTTP {exc.code}: {body}",
                status_code=exc.code,
                is_budget_exceeded=("budget" in body.lower()),
            ) from exc
        except urllib.error.URLError as exc:
            raise FITAIAPIError(f"Lỗi kết nối FIT-AI API: {exc.reason}") from exc

        choices = []
        for choice in raw_data.get("choices", []):
            msg_dict = choice.get("message", {})
            raw_tcs = msg_dict.get("tool_calls") or []
            tool_calls = [
                SimpleNamespace(
                    id=tc.get("id", ""),
                    type=tc.get("type", "function"),
                    function=SimpleNamespace(
                        name=tc.get("function", {}).get("name", ""),
                        arguments=tc.get("function", {}).get("arguments", "{}"),
                    ),
                )
                for tc in raw_tcs
            ]
            choices.append(
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=msg_dict.get("content"),
                        tool_calls=tool_calls or None,
                    )
                )
            )
        return SimpleNamespace(choices=choices)


class UrllibOpenAIClient:
    """Client tối giản tương thích OpenAI SDK dùng thư viện chuẩn urllib."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = "",
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = 60.0,
    ) -> None:
        self.chat = SimpleNamespace(
            completions=_UrllibChatCompletions(
                base_url=base_url,
                api_key=api_key,
                user_agent=user_agent,
                timeout=timeout,
            )
        )


def create_fitai_client(
    api_key: Optional[str] = None,
    base_url: str = DEFAULT_BASE_URL,
) -> Any:
    """Khởi tạo client trỏ về FIT-AI Gateway từ biến môi trường FITAI_API_KEY."""
    resolved_key = (api_key or os.environ.get("FITAI_API_KEY") or "").strip()
    if not resolved_key:
        raise ValueError(
            "Thiếu API key: vui lòng truyền api_key hoặc thiết lập biến môi trường FITAI_API_KEY."
        )

    try:
        from openai import OpenAI  # type: ignore import-not-found

        return OpenAI(
            base_url=base_url,
            api_key=resolved_key,
            default_headers={"User-Agent": DEFAULT_USER_AGENT},
        )
    except ImportError:
        return UrllibOpenAIClient(base_url=base_url, api_key=resolved_key)


def _is_retryable_rate_limit(exc: Exception) -> bool:
    if getattr(exc, "is_budget_exceeded", False) is True:
        return False
    message_lower = str(exc).lower()
    if "budget" in message_lower:
        return False
    if getattr(exc, "status_code", None) == 429:
        return True
    if exc.__class__.__name__ == "RateLimitError":
        return True
    return "429" in message_lower


def call_with_backoff(
    call_fn: Callable[[], Any],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Gọi LLM kèm Exponential Backoff khi gặp 429 Rate limit exceeded."""
    for attempt in range(max_retries + 1):
        try:
            return call_fn()
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable_rate_limit(exc):
                raise
            sleep_fn(base_delay * (2**attempt))
    raise RuntimeError("Unexpected termination of retry loop.")


def _extract_tool_call_fields(
    tool_call: Any,
    fallback_index: int,
) -> tuple[str, str, str, Any]:
    if isinstance(tool_call, dict):
        tc_id = str(tool_call.get("id") or f"call_{fallback_index}")
        tc_type = str(tool_call.get("type") or "function")
        fn = tool_call.get("function") or {}
        fn_name = str(fn.get("name") or "")
        raw_args = fn.get("arguments", "{}")
        return tc_id, tc_type, fn_name, raw_args

    tc_id = str(getattr(tool_call, "id", "") or f"call_{fallback_index}")
    tc_type = str(getattr(tool_call, "type", "") or "function")
    fn = getattr(tool_call, "function", None)
    fn_name = str(getattr(fn, "name", "") or "")
    raw_args = getattr(fn, "arguments", "{}")
    return tc_id, tc_type, fn_name, raw_args


def _parse_trace_arguments(raw_args: Any) -> Any:
    if isinstance(raw_args, str):
        try:
            return json.loads(raw_args)
        except json.JSONDecodeError:
            return raw_args
    return raw_args


class HelpdeskAgent:
    """Vòng lặp Helpdesk agent có ngân sách bước (s1_03) và bộ phát hiện lặp (s1_04)."""

    def __init__(
        self,
        client: Any = None,
        model: str = DEFAULT_MODEL,
        max_steps: int = 6,
        max_tool_calls: int = 10,
        max_identical_calls: int = 2,
        max_cycle_length: int = 3,
        max_consecutive_failures: int = 3,
        max_retries: int = 3,
        backoff_base_delay: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        system_prompt: str = SYSTEM_PROMPT,
        tools_schema: Optional[list[dict[str, Any]]] = None,
        tool_executor: Callable[[str, Union[dict[str, Any], str, None]], dict[str, Any]] = execute_tool,
    ) -> None:
        self.client = client
        self.model = model
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls
        self.max_identical_calls = max_identical_calls
        self.max_cycle_length = max_cycle_length
        self.max_consecutive_failures = max_consecutive_failures
        self.max_retries = max_retries
        self.backoff_base_delay = backoff_base_delay
        self.sleep_fn = sleep_fn
        self.system_prompt = system_prompt
        self.tools_schema = TOOLS_SCHEMA if tools_schema is None else tools_schema
        self.tool_executor = tool_executor

    def run(
        self,
        user_message: str,
        history: Optional[list[dict[str, Any]]] = None,
    ) -> AgentResult:
        client = self.client if self.client is not None else create_fitai_client()
        budget = StepBudget(
            max_steps=self.max_steps,
            max_tool_calls=self.max_tool_calls,
        )
        detector = LoopDetector(
            max_identical_calls=self.max_identical_calls,
            max_cycle_length=self.max_cycle_length,
            max_consecutive_failures=self.max_consecutive_failures,
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            *(history or []),
            {"role": "user", "content": user_message},
        ]
        traces: list[ToolCallTrace] = []

        while budget.can_take_step():
            step = budget.consume_step()
            try:
                response = call_with_backoff(
                    lambda: client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        tools=self.tools_schema,
                        tool_choice="auto",
                        temperature=0.2,
                    ),
                    max_retries=self.max_retries,
                    base_delay=self.backoff_base_delay,
                    sleep_fn=self.sleep_fn,
                )
            except Exception as exc:
                return AgentResult(
                    answer="Xin lỗi, hệ thống AI đang gặp sự cố kết nối. Vui lòng thử lại sau.",
                    stop_reason=StopReason.API_ERROR,
                    steps_used=budget.steps_used,
                    tool_calls_used=budget.tool_calls_used,
                    max_steps=budget.max_steps,
                    max_tool_calls=budget.max_tool_calls,
                    error_detail=str(exc),
                    traces=traces,
                    messages=messages,
                )

            msg = response.choices[0].message
            content = getattr(msg, "content", None) or ""
            tool_calls = getattr(msg, "tool_calls", None) or []

            extracted_tcs = [
                _extract_tool_call_fields(tc, idx)
                for idx, tc in enumerate(tool_calls, start=1)
            ]
            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "content": content,
            }
            if extracted_tcs:
                assistant_entry["tool_calls"] = [
                    {
                        "id": tc_id,
                        "type": tc_type,
                        "function": {
                            "name": fn_name,
                            "arguments": (
                                raw_args
                                if isinstance(raw_args, str)
                                else json.dumps(raw_args, ensure_ascii=False)
                            ),
                        },
                    }
                    for tc_id, tc_type, fn_name, raw_args in extracted_tcs
                ]
            messages.append(assistant_entry)

            if not extracted_tcs:
                return AgentResult(
                    answer=str(content).strip(),
                    stop_reason=StopReason.COMPLETED,
                    steps_used=budget.steps_used,
                    tool_calls_used=budget.tool_calls_used,
                    max_steps=budget.max_steps,
                    max_tool_calls=budget.max_tool_calls,
                    traces=traces,
                    messages=messages,
                )

            for tc_id, _tc_type, fn_name, raw_args in extracted_tcs:
                parsed_args = _parse_trace_arguments(raw_args)

                if not budget.can_call_tool():
                    traces.append(
                        ToolCallTrace(
                            step=step,
                            tool_name=fn_name,
                            arguments=parsed_args,
                            blocked_by_budget=True,
                        )
                    )
                    return AgentResult(
                        answer=(
                            "Xin lỗi, yêu cầu đã vượt quá giới hạn lượt tra cứu cho phép. "
                            "Vui lòng cung cấp thêm thông tin cụ thể hoặc liên hệ nhân viên hỗ trợ."
                        ),
                        stop_reason=StopReason.BUDGET_EXHAUSTED,
                        steps_used=budget.steps_used,
                        tool_calls_used=budget.tool_calls_used,
                        max_steps=budget.max_steps,
                        max_tool_calls=budget.max_tool_calls,
                        traces=traces,
                        messages=messages,
                    )

                pre_check = detector.check_and_record_call(fn_name, raw_args)
                if pre_check.is_loop:
                    traces.append(
                        ToolCallTrace(
                            step=step,
                            tool_name=fn_name,
                            arguments=parsed_args,
                            blocked_by_loop_detector=True,
                        )
                    )
                    return AgentResult(
                        answer=(
                            "Xin lỗi, hệ thống phát hiện thao tác tra cứu bị lặp lại và đã tự động dừng. "
                            "Vui lòng kiểm tra lại thông tin cung cấp hoặc liên hệ nhân viên hỗ trợ."
                        ),
                        stop_reason=StopReason.LOOP_DETECTED,
                        steps_used=budget.steps_used,
                        tool_calls_used=budget.tool_calls_used,
                        max_steps=budget.max_steps,
                        max_tool_calls=budget.max_tool_calls,
                        loop_detail=pre_check.reason,
                        traces=traces,
                        messages=messages,
                    )

                budget.consume_tool_call()
                result = self.tool_executor(fn_name, raw_args)
                traces.append(
                    ToolCallTrace(
                        step=step,
                        tool_name=fn_name,
                        arguments=parsed_args,
                        result=result,
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

                post_check = detector.record_result(fn_name, result)
                if post_check.is_loop:
                    return AgentResult(
                        answer=(
                            "Xin lỗi, hệ thống tra cứu thất bại nhiều lần liên tiếp nên đã tạm dừng. "
                            "Vui lòng kiểm tra lại mã đơn hàng/thông tin sản phẩm hoặc liên hệ nhân viên hỗ trợ."
                        ),
                        stop_reason=StopReason.LOOP_DETECTED,
                        steps_used=budget.steps_used,
                        tool_calls_used=budget.tool_calls_used,
                        max_steps=budget.max_steps,
                        max_tool_calls=budget.max_tool_calls,
                        loop_detail=post_check.reason,
                        traces=traces,
                        messages=messages,
                    )

        return AgentResult(
            answer=(
                "Xin lỗi, yêu cầu đã chạm giới hạn số bước xử lý tối đa mà chưa hoàn tất câu trả lời. "
                "Vui lòng chia nhỏ câu hỏi hoặc liên hệ nhân viên hỗ trợ."
            ),
            stop_reason=StopReason.BUDGET_EXHAUSTED,
            steps_used=budget.steps_used,
            tool_calls_used=budget.tool_calls_used,
            max_steps=budget.max_steps,
            max_tool_calls=budget.max_tool_calls,
            traces=traces,
            messages=messages,
        )


def run_helpdesk_agent(
    user_message: str,
    *,
    client: Any = None,
    history: Optional[list[dict[str, Any]]] = None,
    **agent_kwargs: Any,
) -> AgentResult:
    """Hàm tiện ích khởi tạo và chạy HelpdeskAgent cho một tin nhắn."""
    agent = HelpdeskAgent(client=client, **agent_kwargs)
    return agent.run(user_message=user_message, history=history)
