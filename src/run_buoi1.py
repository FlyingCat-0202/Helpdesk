import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Optional

from src.agent import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    create_fitai_client,
    run_helpdesk_agent,
)
from src.classifier import classify_intent, make_offline_classifier_client
from src.loop_guard import StopReason


SAMPLE_QUESTIONS: list[dict[str, str]] = [
    {
        "id": "Q1",
        "title": "Tra cứu trạng thái đơn hàng",
        "question": "Shop kiểm tra giúp mình đơn NG-20261201 tới đâu rồi ạ? SĐT 0901234567.",
    },
    {
        "id": "Q2",
        "title": "Tư vấn sản phẩm & kiểm tra tồn kho",
        "question": "Bên shop có mẫu chuột không dây nào dưới 1 triệu phù hợp tay nhỏ và còn hàng không ạ?",
    },
    {
        "id": "Q3",
        "title": "Đổi phiên bản đơn hàng (đa bước: tra đơn + tra tồn kho)",
        "question": (
            "Mình muốn đổi sang bản Brown Switch cho đơn NG-20261205 (SĐT 0912345678), "
            "shop kiểm tra giúp mình đơn đang ở trạng thái nào và bản Brown Switch còn hàng không ạ?"
        ),
    },
]


def _make_tc(tc_id: str, name: str, args: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        id=tc_id,
        type="function",
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(args, ensure_ascii=False),
        ),
    )


def _extract_last_tool_payloads(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "tool":
            try:
                loaded = json.loads(str(msg.get("content", "{}")))
                if isinstance(loaded, dict):
                    payloads.append(loaded)
            except json.JSONDecodeError:
                continue
    return payloads


class _OfflineSampleAgentCompletions:
    def __init__(self, question_id: str) -> None:
        if question_id not in {"Q1", "Q2", "Q3"}:
            raise ValueError(f"Không có kịch bản offline cho câu hỏi '{question_id}'.")
        self.question_id = question_id
        self._turn = 0

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self._turn += 1
        messages = kwargs.get("messages") or []
        tool_payloads = _extract_last_tool_payloads(messages)

        if self.question_id == "Q1":
            if self._turn == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="",
                                tool_calls=[
                                    _make_tc(
                                        "call_q1_1",
                                        "lookup_order",
                                        {"order_id": "NG-20261201", "phone": "0901234567"},
                                    )
                                ],
                            )
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=220, completion_tokens=30),
                )
            order = (tool_payloads[-1].get("orders") or [{}])[0] if tool_payloads else {}
            answer = (
                f"Đơn hàng {order.get('order_id', 'NG-20261201')} hiện có trạng thái "
                f"{order.get('status_label', 'Đang giao hàng')}, vận chuyển qua "
                f"{order.get('carrier', 'Giao Hàng Nhanh')} (mã vận đơn {order.get('tracking_code', 'GHN88234109')}), "
                f"dự kiến giao ngày {order.get('estimated_delivery', '2026-12-15')}."
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=answer, tool_calls=None))],
                usage=SimpleNamespace(prompt_tokens=340, completion_tokens=60),
            )

        if self.question_id == "Q2":
            if self._turn == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="",
                                tool_calls=[
                                    _make_tc(
                                        "call_q2_1",
                                        "check_inventory",
                                        {
                                            "category": "Chuột gaming",
                                            "max_price_vnd": 1000000,
                                            "in_stock_only": True,
                                        },
                                    )
                                ],
                            )
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=220, completion_tokens=35),
                )
            item = (tool_payloads[-1].get("items") or [{}])[0] if tool_payloads else {}
            price_str = f"{int(item.get('price_vnd', 790000)):,}".replace(",", ".")
            answer = (
                f"Hiện shop còn mẫu {item.get('name', 'Chuột không dây NovaGear Mini Air')} "
                f"(SKU {item.get('sku', 'NG-MS-001')}) giá {price_str}đ, "
                f"tồn kho {item.get('stock', 24)} sản phẩm, thiết kế nhỏ gọn phù hợp tay nhỏ."
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=answer, tool_calls=None))],
                usage=SimpleNamespace(prompt_tokens=360, completion_tokens=65),
            )

        # Q3: multi-step (step 1 lookup_order, step 2 check_inventory, step 3 final answer)
        if self._turn == 1:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="",
                            tool_calls=[
                                _make_tc(
                                    "call_q3_1",
                                    "lookup_order",
                                    {"order_id": "NG-20261205", "phone": "0912345678"},
                                )
                            ],
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=230, completion_tokens=30),
            )
        if self._turn == 2:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="",
                            tool_calls=[
                                _make_tc(
                                    "call_q3_2",
                                    "check_inventory",
                                    {"sku": "NG-KB-001"},
                                )
                            ],
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=360, completion_tokens=28),
            )

        order = (tool_payloads[0].get("orders") or [{}])[0] if len(tool_payloads) >= 1 else {}
        item = (tool_payloads[1].get("items") or [{}])[0] if len(tool_payloads) >= 2 else {}
        answer = (
            f"Đơn {order.get('order_id', 'NG-20261205')} hiện ở trạng thái "
            f"{order.get('status_label', 'Đang xử lý')} (chưa giao cho đơn vị vận chuyển nên có thể hỗ trợ đổi). "
            f"Phiên bản {item.get('name', 'Bàn phím cơ NovaGear K75 Pro (Brown Switch)')} "
            f"(SKU {item.get('sku', 'NG-KB-001')}) hiện còn {item.get('stock', 15)} chiếc tại {item.get('warehouse', 'Kho TP.HCM')}."
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=answer, tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=480, completion_tokens=80),
        )


def make_offline_sample_agent_client(question_id: str) -> Any:
    """Tạo fake OpenAI client chạy offline cho từng câu hỏi mẫu trong Lab Buổi 1."""
    completions = _OfflineSampleAgentCompletions(question_id=question_id)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def _format_report(
    records: list[dict[str, Any]],
    *,
    use_real: bool,
    max_steps: int,
    max_tool_calls: int,
) -> str:
    mode_label = "real (FIT-AI API)" if use_real else "offline (fake client)"
    lines: list[str] = [
        "NovaGear Helpdesk Agent — Kết quả chạy Lab Buổi 1 (3 câu hỏi mẫu)",
        "=" * 72,
        f"Mode: {mode_label}",
        f"Model: {DEFAULT_MODEL}",
        f"Base URL: {DEFAULT_BASE_URL}",
        f"Budget: max_steps={max_steps}, max_tool_calls={max_tool_calls}, loop_detector=enabled",
        "",
    ]

    completed_count = 0
    total_steps = 0
    total_tool_calls = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0

    for item in records:
        q_id = item["id"]
        title = item["title"]
        question = item["question"]
        classification = item["classification"]
        result = item["result"]

        if result.stop_reason == StopReason.COMPLETED:
            completed_count += 1
        total_steps += result.steps_used
        total_tool_calls += result.tool_calls_used
        total_input_tokens += result.input_tokens_used
        total_output_tokens += result.output_tokens_used
        total_cost_usd += result.cost_usd_used

        lines.append(f"=== {q_id}: {title} ===")
        lines.append(f"Câu hỏi khách hàng: {question}")
        lines.append("[1] Phân loại ý định (Pydantic IntentClassification JSON):")
        lines.append(f"  {classification.model_dump_json()}")
        lines.append("[2] Vòng lặp Agent (s1_03/s1_04):")
        lines.append(
            f"  stop_reason={result.stop_reason.value}, handoff_to_human={result.handoff_to_human}"
        )
        lines.append(
            f"  steps={result.steps_used}/{result.max_steps}, "
            f"tool_calls={result.tool_calls_used}/{result.max_tool_calls}"
        )
        lines.append(
            f"  tokens=in:{result.input_tokens_used},out:{result.output_tokens_used}, "
            f"cost_usd=${result.cost_usd_used:.6f}, elapsed={result.elapsed_seconds:.4f}s"
        )
        if result.budget_detail:
            lines.append(f"  budget_detail={result.budget_detail}")
        if result.loop_pattern or result.loop_detail:
            lines.append(f"  loop={result.loop_pattern}: {result.loop_detail}")
        if result.error_detail:
            lines.append(f"  error_detail={result.error_detail}")

        lines.append("[3] Nhật ký gọi Tool (traces):")
        if not result.traces:
            lines.append("  (Không gọi tool)")
        else:
            for idx, trace in enumerate(result.traces, start=1):
                args_str = json.dumps(trace.arguments, ensure_ascii=False)
                flags: list[str] = []
                if trace.blocked_by_loop_detector:
                    flags.append("blocked_by_loop_detector")
                if trace.blocked_by_budget:
                    flags.append("blocked_by_budget")
                if trace.result is not None:
                    res = trace.result
                    summary = (
                        f"found={res.get('found')}, count={res.get('count')}, "
                        f"message={res.get('message')}"
                    )
                else:
                    summary = "result=None"
                flag_suffix = f" [{' '.join(flags)}]" if flags else ""
                lines.append(
                    f"  {idx}. step={trace.step} {trace.tool_name}({args_str}) -> {summary}{flag_suffix}"
                )

        lines.append("[4] Câu trả lời cuối cùng:")
        for ans_line in (result.answer or "").splitlines() or [""]:
            lines.append(f"  {ans_line}")
        lines.append("")

    lines.extend(
        [
            "=" * 72,
            "Tổng kết phiên chạy:",
            f"  completed={completed_count}/{len(records)}",
            f"  total_steps={total_steps}, total_tool_calls={total_tool_calls}",
            (
                f"  total_tokens=in:{total_input_tokens},out:{total_output_tokens},"
                f"total:{total_input_tokens + total_output_tokens}"
            ),
            f"  total_cost_usd=${total_cost_usd:.6f}",
        ]
    )
    return "\n".join(lines) + "\n"


def run_buoi1_samples(
    *,
    use_real: bool = False,
    max_steps: int = 6,
    max_tool_calls: int = 10,
    output_path: Optional[Path] = None,
    classifier_client: Any = None,
    agent_client_factory: Optional[Callable[[str], Any]] = None,
) -> tuple[list[dict[str, Any]], str]:
    """Chạy 3 câu hỏi mẫu Lab Buổi 1 qua classifier và HelpdeskAgent, trả về kết quả và report."""
    shared_real_client = create_fitai_client() if use_real and (classifier_client is None or agent_client_factory is None) else None
    resolved_classifier_client = (
        classifier_client
        if classifier_client is not None
        else (shared_real_client if use_real else make_offline_classifier_client())
    )

    records: list[dict[str, Any]] = []
    for sample in SAMPLE_QUESTIONS:
        q_id = sample["id"]
        question = sample["question"]

        classification = classify_intent(
            question,
            client=resolved_classifier_client,
        )

        if agent_client_factory is not None:
            agent_client = agent_client_factory(q_id)
        elif use_real:
            agent_client = shared_real_client
        else:
            agent_client = make_offline_sample_agent_client(q_id)

        result = run_helpdesk_agent(
            question,
            client=agent_client,
            max_steps=max_steps,
            max_tool_calls=max_tool_calls,
            enable_loop_detector=True,
        )

        records.append(
            {
                "id": q_id,
                "title": sample["title"],
                "question": question,
                "classification": classification,
                "result": result,
            }
        )

    report_text = _format_report(
        records,
        use_real=use_real,
        max_steps=max_steps,
        max_tool_calls=max_tool_calls,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report_text, encoding="utf-8")

    return records, report_text


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chạy 3 câu hỏi mẫu Lab Buổi 1 cho NovaGear Helpdesk Agent."
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="Dùng FIT-AI LLM API thật qua biến môi trường FITAI_API_KEY.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Đường dẫn file lưu output (ví dụ: runs/buoi1.txt).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=6,
        help="Ngân sách bước tối đa cho mỗi câu hỏi (mặc định: 6).",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=10,
        help="Số lượt gọi tool tối đa cho mỗi câu hỏi (mặc định: 10).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    _, report_text = run_buoi1_samples(
        use_real=args.real,
        max_steps=args.budget,
        max_tool_calls=args.max_tool_calls,
        output_path=args.output,
    )
    print(report_text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
