import argparse
import json
import os
import sys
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
    handoff_to_human: bool = False
    loop_pattern: Optional[str] = None
    loop_detail: Optional[str] = None
    budget_detail: Optional[str] = None
    error_detail: Optional[str] = None
    input_tokens_used: int = 0
    output_tokens_used: int = 0
    cost_usd_used: float = 0.0
    elapsed_seconds: float = 0.0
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

        raw_usage = raw_data.get("usage")
        usage = None
        if isinstance(raw_usage, dict):
            usage = SimpleNamespace(
                prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
                completion_tokens=int(raw_usage.get("completion_tokens") or 0),
                total_tokens=int(raw_usage.get("total_tokens") or 0),
            )
        return SimpleNamespace(choices=choices, usage=usage)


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


class _OfflineDemoCompletions:
    def __init__(self, mode: str) -> None:
        if mode not in {"normal", "loop"}:
            raise ValueError(f"Chế độ demo không hợp lệ: {mode}")
        self.mode = mode
        self._turn = 0

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self._turn += 1
        if self.mode == "normal":
            if self._turn == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="",
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_demo_1",
                                        type="function",
                                        function=SimpleNamespace(
                                            name="lookup_order",
                                            arguments=json.dumps(
                                                {"order_id": "NG-20261201"},
                                                ensure_ascii=False,
                                            ),
                                        ),
                                    )
                                ],
                            )
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=180, completion_tokens=35),
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                "Đơn hàng NG-20261201 hiện đang ở trạng thái Đang giao hàng "
                                "qua Giao Hàng Nhanh (mã vận đơn GHN88234109), dự kiến giao ngày 2026-12-15."
                            ),
                            tool_calls=None,
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=260, completion_tokens=65),
            )

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id=f"call_loop_{self._turn}",
                                type="function",
                                function=SimpleNamespace(
                                    name="lookup_order",
                                    arguments=json.dumps(
                                        {"order_id": "NG-99999999"},
                                        ensure_ascii=False,
                                    ),
                                ),
                            )
                        ],
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=180, completion_tokens=35),
        )


def make_offline_demo_client(mode: str = "normal") -> Any:
    """Tạo fake OpenAI client chạy offline theo mẫu s1_03/s1_04 (normal hoặc loop)."""
    completions = _OfflineDemoCompletions(mode=mode)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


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


def _extract_token_usage(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return 0, 0

    if isinstance(usage, dict):
        in_tok = usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
        out_tok = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
        return max(0, int(in_tok)), max(0, int(out_tok))

    in_tok = getattr(usage, "prompt_tokens", None)
    if in_tok is None:
        in_tok = getattr(usage, "input_tokens", 0)
    out_tok = getattr(usage, "completion_tokens", None)
    if out_tok is None:
        out_tok = getattr(usage, "output_tokens", 0)
    return max(0, int(in_tok or 0)), max(0, int(out_tok or 0))


def _summarize_partial_progress(traces: list[ToolCallTrace]) -> str:
    executed = [trace for trace in traces if trace.result is not None]
    if not executed:
        return ""

    facts: list[str] = []
    for trace in executed:
        res = trace.result or {}
        for order in res.get("orders") or []:
            if isinstance(order, dict) and order.get("order_id"):
                status = order.get("status_label") or order.get("status") or ""
                facts.append(
                    f"đơn {order['order_id']} ({status})" if status else f"đơn {order['order_id']}"
                )
        for item in res.get("items") or []:
            if isinstance(item, dict) and (item.get("sku") or item.get("name")):
                label = item.get("sku") or item.get("name")
                facts.append(f"sản phẩm {label}")

    if facts:
        unique_facts = list(dict.fromkeys(facts))
        return f"Dữ liệu đã thu thập trước khi dừng: {', '.join(unique_facts)}."

    tool_names = ", ".join(dict.fromkeys(trace.tool_name for trace in executed))
    return f"Đã chạy {len(executed)} lượt tra cứu ({tool_names}) nhưng chưa có kết quả cuối."


def _format_budget_exhausted_answer(
    budget_reason: Optional[str],
    traces: list[ToolCallTrace],
) -> str:
    reason_text = (budget_reason or "Đã dùng hết ngân sách xử lý tối đa.").rstrip(".")
    partial = _summarize_partial_progress(traces)
    parts = [
        f"Xin lỗi, yêu cầu chưa thể hoàn tất: {reason_text}.",
    ]
    if partial:
        parts.append(partial)
    parts.append("Hệ thống xin phép chuyển yêu cầu cho nhân viên hỗ trợ tiếp nhận.")
    return " ".join(parts)


def _format_loop_detected_answer(
    loop_reason: Optional[str],
    traces: list[ToolCallTrace],
) -> str:
    detail_text = (loop_reason or "Phát hiện thao tác tra cứu bị lặp lại bất thường.").rstrip(".")
    partial = _summarize_partial_progress(traces)
    parts = [
        f"Xin lỗi, hệ thống đã tự động dừng do phát hiện vòng lặp ({detail_text}).",
    ]
    if partial:
        parts.append(partial)
    parts.append("Hệ thống đã chuyển trường hợp này cho nhân viên hỗ trợ xử lý.")
    return " ".join(parts)


class HelpdeskAgent:
    """Vòng lặp Helpdesk agent có ngân sách 4 chiều (s1_03) và bộ phát hiện lặp (s1_04)."""

    def __init__(
        self,
        client: Any = None,
        model: str = DEFAULT_MODEL,
        max_steps: int = 6,
        max_tool_calls: int = 10,
        max_tokens: Optional[int] = None,
        max_seconds: Optional[float] = None,
        max_cost_usd: Optional[float] = None,
        enable_loop_detector: bool = True,
        window_size: int = 6,
        max_identical_calls: int = 3,
        max_identical_observations: int = 3,
        max_no_progress_steps: int = 3,
        max_cycle_length: int = 3,
        max_retries: int = 3,
        backoff_base_delay: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        system_prompt: str = SYSTEM_PROMPT,
        tools_schema: Optional[list[dict[str, Any]]] = None,
        tool_executor: Callable[[str, Union[dict[str, Any], str, None]], dict[str, Any]] = execute_tool,
    ) -> None:
        self.client = client
        self.model = model
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls
        self.max_tokens = max_tokens
        self.max_seconds = max_seconds
        self.max_cost_usd = max_cost_usd
        self.enable_loop_detector = enable_loop_detector
        self.window_size = window_size
        self.max_identical_calls = max_identical_calls
        self.max_identical_observations = max_identical_observations
        self.max_no_progress_steps = max_no_progress_steps
        self.max_cycle_length = max_cycle_length
        self.max_retries = max_retries
        self.backoff_base_delay = backoff_base_delay
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn
        self.system_prompt = system_prompt
        self.tools_schema = TOOLS_SCHEMA if tools_schema is None else tools_schema
        self.tool_executor = tool_executor

    def run(
        self,
        user_message: str,
        history: Optional[list[dict[str, Any]]] = None,
    ) -> AgentResult:
        client = self.client if self.client is not None else create_fitai_client()
        started_at = self.clock_fn()
        budget = StepBudget(
            max_steps=self.max_steps,
            max_tool_calls=self.max_tool_calls,
            max_tokens=self.max_tokens,
            max_seconds=self.max_seconds,
            max_cost_usd=self.max_cost_usd,
        )
        detector = (
            LoopDetector(
                window_size=self.window_size,
                max_identical_calls=self.max_identical_calls,
                max_identical_observations=self.max_identical_observations,
                max_no_progress_steps=self.max_no_progress_steps,
                max_cycle_length=self.max_cycle_length,
            )
            if self.enable_loop_detector
            else None
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            *(history or []),
            {"role": "user", "content": user_message},
        ]
        traces: list[ToolCallTrace] = []

        def _sync_elapsed() -> float:
            budget.update_elapsed(max(0.0, self.clock_fn() - started_at))
            return budget.elapsed_seconds

        def _build_result(
            *,
            answer: str,
            stop_reason: StopReason,
            handoff_to_human: bool = False,
            loop_pattern: Optional[str] = None,
            loop_detail: Optional[str] = None,
            budget_detail: Optional[str] = None,
            error_detail: Optional[str] = None,
        ) -> AgentResult:
            _sync_elapsed()
            return AgentResult(
                answer=answer,
                stop_reason=stop_reason,
                steps_used=budget.steps_used,
                tool_calls_used=budget.tool_calls_used,
                max_steps=budget.max_steps,
                max_tool_calls=budget.max_tool_calls,
                handoff_to_human=handoff_to_human,
                loop_pattern=loop_pattern,
                loop_detail=loop_detail,
                budget_detail=budget_detail,
                error_detail=error_detail,
                input_tokens_used=budget.input_tokens_used,
                output_tokens_used=budget.output_tokens_used,
                cost_usd_used=round(budget.cost_usd_used, 8),
                elapsed_seconds=round(budget.elapsed_seconds, 6),
                traces=traces,
                messages=messages,
            )

        _sync_elapsed()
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
                return _build_result(
                    answer=(
                        "Xin lỗi, hệ thống AI đang gặp sự cố kết nối nên không thể xử lý tiếp. "
                        "Yêu cầu đã được chuyển cho nhân viên hỗ trợ."
                    ),
                    stop_reason=StopReason.API_ERROR,
                    handoff_to_human=True,
                    error_detail=str(exc),
                )

            in_tok, out_tok = _extract_token_usage(response)
            budget.record_usage(in_tok, out_tok)
            _sync_elapsed()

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
                return _build_result(
                    answer=str(content).strip(),
                    stop_reason=StopReason.COMPLETED,
                    handoff_to_human=False,
                )

            for tc_id, _tc_type, fn_name, raw_args in extracted_tcs:
                parsed_args = _parse_trace_arguments(raw_args)
                _sync_elapsed()

                if not budget.can_call_tool():
                    reason = budget.tool_exhausted_reason()
                    traces.append(
                        ToolCallTrace(
                            step=step,
                            tool_name=fn_name,
                            arguments=parsed_args,
                            blocked_by_budget=True,
                        )
                    )
                    return _build_result(
                        answer=_format_budget_exhausted_answer(reason, traces),
                        stop_reason=StopReason.BUDGET_EXHAUSTED,
                        handoff_to_human=True,
                        budget_detail=reason,
                    )

                if detector is not None:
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
                        return _build_result(
                            answer=_format_loop_detected_answer(pre_check.reason, traces),
                            stop_reason=StopReason.LOOP_DETECTED,
                            handoff_to_human=True,
                            loop_pattern=pre_check.pattern,
                            loop_detail=pre_check.reason,
                        )

                budget.consume_tool_call()
                result = self.tool_executor(fn_name, raw_args)
                _sync_elapsed()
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

                if detector is not None:
                    post_check = detector.record_result(fn_name, result)
                    if post_check.is_loop:
                        return _build_result(
                            answer=_format_loop_detected_answer(post_check.reason, traces),
                            stop_reason=StopReason.LOOP_DETECTED,
                            handoff_to_human=True,
                            loop_pattern=post_check.pattern,
                            loop_detail=post_check.reason,
                        )

            _sync_elapsed()

        budget_reason = budget.exhausted_reason()
        return _build_result(
            answer=_format_budget_exhausted_answer(budget_reason, traces),
            stop_reason=StopReason.BUDGET_EXHAUSTED,
            handoff_to_human=True,
            budget_detail=budget_reason,
        )


def run_helpdesk_agent(
    user_message: str,
    *,
    client: Any = None,
    history: Optional[list[dict[str, Any]]] = None,
    **agent_kwargs: Any,
) -> AgentResult:
    """Hàm tiện ích chạy nhanh HelpdeskAgent cho một lượt hỏi của khách hàng."""
    agent = HelpdeskAgent(client=client, **agent_kwargs)
    return agent.run(user_message=user_message, history=history)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chạy NovaGear Helpdesk Agent theo vòng lặp s1_03/s1_04."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Câu hỏi đầu vào của khách hàng.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=6,
        help="Ngân sách số bước gọi LLM tối đa (--budget, mặc định: 6).",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=10,
        help="Số lượt gọi tool tối đa (mặc định: 10).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Ngân sách tổng số token tối đa.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Ngân sách thời gian chạy tối đa (giây).",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Ngân sách chi phí danh nghĩa tối đa (USD).",
    )
    parser.add_argument(
        "--no-loop-detector",
        action="store_true",
        help="Tắt bộ phát hiện lặp (mô phỏng chế độ chỉ có --budget của s1_04).",
    )
    parser.add_argument(
        "--mode",
        choices=["normal", "loop"],
        default="normal",
        help="Chế độ fake client offline: normal hoặc loop.",
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="Gọi FIT-AI LLM API thật qua biến môi trường FITAI_API_KEY.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    default_prompt = (
        "Kiểm tra giúp tôi đơn hàng NG-99999999"
        if args.mode == "loop"
        else "Kiểm tra giúp tôi đơn hàng NG-20261201"
    )
    prompt = args.prompt or default_prompt

    client = (
        create_fitai_client()
        if args.real
        else make_offline_demo_client(mode=args.mode)
    )

    result = run_helpdesk_agent(
        prompt,
        client=client,
        max_steps=args.budget,
        max_tool_calls=args.max_tool_calls,
        max_tokens=args.max_tokens,
        max_seconds=args.max_seconds,
        max_cost_usd=args.max_cost_usd,
        enable_loop_detector=not args.no_loop_detector,
    )

    print(f"stop_reason={result.stop_reason.value}")
    print(f"handoff_to_human={result.handoff_to_human}")
    print(f"steps={result.steps_used}/{result.max_steps}")
    print(f"tool_calls={result.tool_calls_used}/{result.max_tool_calls}")
    print(
        f"tokens=in:{result.input_tokens_used},out:{result.output_tokens_used} "
        f"cost_usd={result.cost_usd_used:.6f} elapsed={result.elapsed_seconds:.4f}s"
    )
    if result.budget_detail:
        print(f"budget_detail={result.budget_detail}")
    if result.loop_pattern or result.loop_detail:
        print(f"loop={result.loop_pattern}: {result.loop_detail}")
    print(f"answer={result.answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
