import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.agent import (
    FITAIAPIError,
    HelpdeskAgent,
    SYSTEM_PROMPT,
    create_fitai_client,
    run_helpdesk_agent,
)
from src.loop_guard import StopReason


def _make_tool_call(tc_id: str, name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=tc_id,
        type="function",
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
        ),
    )


def _make_response(content: str = "", tool_calls: list | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    tool_calls=tool_calls,
                )
            )
        ]
    )


class FakeCompletions:
    def __init__(self, outcomes: list) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._outcomes:
            raise AssertionError("Không còn mock response nào trong FakeCompletions.")
        next_item = self._outcomes.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class FakeOpenAIClient:
    def __init__(self, outcomes: list) -> None:
        self.completions = FakeCompletions(outcomes)
        self.chat = SimpleNamespace(completions=self.completions)


class TestHelpdeskAgent(unittest.TestCase):
    def test_direct_answer_without_tool_calls(self) -> None:
        client = FakeOpenAIClient([_make_response("Chào bạn, NovaGear có hỗ trợ bảo hành 12 tháng.")])
        result = run_helpdesk_agent("Chính sách bảo hành bên shop thế nào?", client=client)

        self.assertEqual(result.stop_reason, StopReason.COMPLETED)
        self.assertEqual(result.steps_used, 1)
        self.assertEqual(result.tool_calls_used, 0)
        self.assertEqual(result.answer, "Chào bạn, NovaGear có hỗ trợ bảo hành 12 tháng.")
        self.assertEqual(result.messages[0], {"role": "system", "content": SYSTEM_PROMPT})

    def test_multi_step_with_real_lookup_order_tool(self) -> None:
        client = FakeOpenAIClient(
            [
                _make_response(
                    tool_calls=[
                        _make_tool_call(
                            "call_1",
                            "lookup_order",
                            {"order_id": "NG-20261201"},
                        )
                    ]
                ),
                _make_response("Đơn NG-20261201 của bạn hiện đang giao hàng qua Giao Hàng Nhanh."),
            ]
        )

        result = run_helpdesk_agent("Kiểm tra giúp mình đơn NG-20261201", client=client)

        self.assertEqual(result.stop_reason, StopReason.COMPLETED)
        self.assertEqual(result.steps_used, 2)
        self.assertEqual(result.tool_calls_used, 1)
        self.assertEqual(len(result.traces), 1)
        self.assertEqual(result.traces[0].tool_name, "lookup_order")
        self.assertTrue(result.traces[0].result["found"])
        self.assertEqual(
            result.traces[0].result["orders"][0]["status_label"],
            "Đang giao hàng",
        )

    def test_multiple_tool_calls_in_single_turn(self) -> None:
        client = FakeOpenAIClient(
            [
                _make_response(
                    tool_calls=[
                        _make_tool_call("c1", "lookup_order", {"order_id": "NG-20261201"}),
                        _make_tool_call("c2", "check_inventory", {"sku": "NG-MS-001"}),
                    ]
                ),
                _make_response("Đơn đang giao và chuột Mini Air vẫn còn hàng."),
            ]
        )

        result = run_helpdesk_agent("Kiểm tra đơn NG-20261201 và chuột NG-MS-001", client=client)

        self.assertEqual(result.stop_reason, StopReason.COMPLETED)
        self.assertEqual(result.steps_used, 2)
        self.assertEqual(result.tool_calls_used, 2)
        self.assertEqual(len(result.traces), 2)

    def test_step_budget_exhausted(self) -> None:
        client = FakeOpenAIClient(
            [
                _make_response(tool_calls=[_make_tool_call("c1", "check_inventory", {"sku": "NG-KB-001"})]),
                _make_response(tool_calls=[_make_tool_call("c2", "check_inventory", {"sku": "NG-MS-001"})]),
                _make_response("Sẽ không chạy tới bước này"),
            ]
        )

        agent = HelpdeskAgent(client=client, max_steps=2, max_tool_calls=10)
        result = agent.run("Kiểm tra nhiều sản phẩm")

        self.assertEqual(result.stop_reason, StopReason.BUDGET_EXHAUSTED)
        self.assertEqual(result.steps_used, 2)
        self.assertEqual(result.tool_calls_used, 2)

    def test_tool_call_budget_exhausted_within_turn(self) -> None:
        client = FakeOpenAIClient(
            [
                _make_response(
                    tool_calls=[
                        _make_tool_call("c1", "check_inventory", {"sku": "NG-KB-001"}),
                        _make_tool_call("c2", "check_inventory", {"sku": "NG-MS-001"}),
                        _make_tool_call("c3", "check_inventory", {"sku": "NG-HS-001"}),
                    ]
                )
            ]
        )

        agent = HelpdeskAgent(client=client, max_steps=5, max_tool_calls=2)
        result = agent.run("Tra cứu 3 mã SKU")

        self.assertEqual(result.stop_reason, StopReason.BUDGET_EXHAUSTED)
        self.assertEqual(result.tool_calls_used, 2)
        self.assertEqual(len(result.traces), 3)
        self.assertTrue(result.traces[2].blocked_by_budget)

    def test_exact_repeat_loop_detected_before_second_execution(self) -> None:
        client = FakeOpenAIClient(
            [
                _make_response(tool_calls=[_make_tool_call("c1", "lookup_order", {"order_id": "NG-20261201"})]),
                _make_response(tool_calls=[_make_tool_call("c2", "lookup_order", {"order_id": "NG-20261201"})]),
            ]
        )

        agent = HelpdeskAgent(client=client, max_identical_calls=2)
        result = agent.run("Tra đơn NG-20261201")

        self.assertEqual(result.stop_reason, StopReason.LOOP_DETECTED)
        self.assertEqual(result.tool_calls_used, 1)
        self.assertEqual(len(result.traces), 2)
        self.assertTrue(result.traces[1].blocked_by_loop_detector)
        self.assertIn("lặp", result.loop_detail.lower())

    def test_cycle_repeat_loop_detected(self) -> None:
        client = FakeOpenAIClient(
            [
                _make_response(tool_calls=[_make_tool_call("c1", "lookup_order", {"order_id": "NG-20261201"})]),
                _make_response(tool_calls=[_make_tool_call("c2", "check_inventory", {"sku": "NG-MS-001"})]),
                _make_response(tool_calls=[_make_tool_call("c3", "lookup_order", {"order_id": "NG-20261201"})]),
                _make_response(tool_calls=[_make_tool_call("c4", "check_inventory", {"sku": "NG-MS-001"})]),
            ]
        )

        agent = HelpdeskAgent(
            client=client,
            max_steps=6,
            max_identical_calls=5,
            max_cycle_length=3,
        )
        result = agent.run("Kiểm tra lặp chu kỳ")

        self.assertEqual(result.stop_reason, StopReason.LOOP_DETECTED)
        self.assertEqual(result.tool_calls_used, 3)
        self.assertTrue(result.traces[3].blocked_by_loop_detector)
        self.assertIn("chu kỳ", result.loop_detail.lower())

    def test_consecutive_failures_loop_detected(self) -> None:
        client = FakeOpenAIClient(
            [
                _make_response(tool_calls=[_make_tool_call("c1", "lookup_order", {"order_id": "NG-99999991"})]),
                _make_response(tool_calls=[_make_tool_call("c2", "lookup_order", {"order_id": "NG-99999992"})]),
                _make_response(tool_calls=[_make_tool_call("c3", "lookup_order", {"order_id": "NG-99999993"})]),
            ]
        )

        agent = HelpdeskAgent(client=client, max_steps=6, max_consecutive_failures=3)
        result = agent.run("Tìm các mã đơn không tồn tại")

        self.assertEqual(result.stop_reason, StopReason.LOOP_DETECTED)
        self.assertEqual(result.tool_calls_used, 3)
        self.assertIn("thất bại", result.loop_detail.lower())

    def test_rate_limit_429_retries_with_exponential_backoff(self) -> None:
        sleeps: list[float] = []
        client = FakeOpenAIClient(
            [
                FITAIAPIError("HTTP 429: Rate limit exceeded", status_code=429, is_budget_exceeded=False),
                FITAIAPIError("HTTP 429: Rate limit exceeded", status_code=429, is_budget_exceeded=False),
                _make_response("Đã phản hồi thành công sau khi retry."),
            ]
        )

        agent = HelpdeskAgent(
            client=client,
            max_retries=3,
            backoff_base_delay=1.0,
            sleep_fn=sleeps.append,
        )
        result = agent.run("Xin chào")

        self.assertEqual(result.stop_reason, StopReason.COMPLETED)
        self.assertEqual(sleeps, [1.0, 2.0])
        self.assertEqual(result.answer, "Đã phản hồi thành công sau khi retry.")

    def test_budget_exceeded_429_fails_without_retry(self) -> None:
        sleeps: list[float] = []
        client = FakeOpenAIClient(
            [
                FITAIAPIError("HTTP 429: Budget has been exceeded", status_code=429, is_budget_exceeded=True),
                _make_response("Không được phép gọi tới đây"),
            ]
        )

        agent = HelpdeskAgent(
            client=client,
            max_retries=3,
            backoff_base_delay=1.0,
            sleep_fn=sleeps.append,
        )
        result = agent.run("Xin chào")

        self.assertEqual(result.stop_reason, StopReason.API_ERROR)
        self.assertEqual(sleeps, [])
        self.assertIn("Budget has been exceeded", result.error_detail)

    def test_create_fitai_client_requires_api_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                create_fitai_client()


if __name__ == "__main__":
    unittest.main()
