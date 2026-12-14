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
    make_offline_demo_client,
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


def _make_response(
    content: str = "",
    tool_calls: list | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    tool_calls=tool_calls,
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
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
        client = FakeOpenAIClient(
            [
                _make_response(
                    "Chào bạn, NovaGear có hỗ trợ bảo hành 12 tháng.",
                    prompt_tokens=120,
                    completion_tokens=30,
                )
            ]
        )
        result = run_helpdesk_agent("Chính sách bảo hành bên shop thế nào?", client=client)

        self.assertEqual(result.stop_reason, StopReason.COMPLETED)
        self.assertFalse(result.handoff_to_human)
        self.assertEqual(result.steps_used, 1)
        self.assertEqual(result.tool_calls_used, 0)
        self.assertEqual(result.input_tokens_used, 120)
        self.assertEqual(result.output_tokens_used, 30)
        self.assertGreater(result.cost_usd_used, 0.0)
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
                    ],
                    prompt_tokens=150,
                    completion_tokens=25,
                ),
                _make_response(
                    "Đơn NG-20261201 của bạn hiện đang giao hàng qua Giao Hàng Nhanh.",
                    prompt_tokens=220,
                    completion_tokens=40,
                ),
            ]
        )

        result = run_helpdesk_agent("Kiểm tra giúp mình đơn NG-20261201", client=client)

        self.assertEqual(result.stop_reason, StopReason.COMPLETED)
        self.assertFalse(result.handoff_to_human)
        self.assertEqual(result.steps_used, 2)
        self.assertEqual(result.tool_calls_used, 1)
        self.assertEqual(result.input_tokens_used, 370)
        self.assertEqual(result.output_tokens_used, 65)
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
        self.assertFalse(result.handoff_to_human)
        self.assertEqual(result.steps_used, 2)
        self.assertEqual(result.tool_calls_used, 2)
        self.assertEqual(len(result.traces), 2)

    def test_step_budget_exhausted_reports_partial_progress_and_handoff(self) -> None:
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
        self.assertTrue(result.handoff_to_human)
        self.assertEqual(result.steps_used, 2)
        self.assertEqual(result.tool_calls_used, 2)
        self.assertIn("NG-KB-001", result.answer)
        self.assertIn("NG-MS-001", result.answer)
        self.assertIn("bước", result.budget_detail or "")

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
        self.assertTrue(result.handoff_to_human)
        self.assertEqual(result.tool_calls_used, 2)
        self.assertEqual(len(result.traces), 3)
        self.assertTrue(result.traces[2].blocked_by_budget)

    def test_token_time_and_cost_budgets_in_agent_run(self) -> None:
        # 1. Token budget exhausted before tool call runs
        token_client = FakeOpenAIClient(
            [
                _make_response(
                    tool_calls=[_make_tool_call("c1", "lookup_order", {"order_id": "NG-20261201"})],
                    prompt_tokens=100,
                    completion_tokens=60,
                )
            ]
        )
        token_res = HelpdeskAgent(client=token_client, max_tokens=150).run("Tra đơn")
        self.assertEqual(token_res.stop_reason, StopReason.BUDGET_EXHAUSTED)
        self.assertTrue(token_res.handoff_to_human)
        self.assertEqual(token_res.tool_calls_used, 0)
        self.assertEqual(token_res.input_tokens_used, 100)
        self.assertEqual(token_res.output_tokens_used, 60)
        self.assertIn("token", (token_res.budget_detail or "").lower())

        # 2. Time budget exhausted via deterministic clock_fn
        ticks = iter([10.0, 10.2, 10.8, 12.5, 12.6])
        time_client = FakeOpenAIClient(
            [
                _make_response(
                    tool_calls=[_make_tool_call("c1", "lookup_order", {"order_id": "NG-20261201"})]
                ),
                _make_response("Không chạy tới bước 2 vì hết thời gian"),
            ]
        )
        time_res = HelpdeskAgent(
            client=time_client,
            max_steps=5,
            max_seconds=2.0,
            clock_fn=lambda: next(ticks, 13.0),
        ).run("Tra đơn")
        self.assertEqual(time_res.stop_reason, StopReason.BUDGET_EXHAUSTED)
        self.assertTrue(time_res.handoff_to_human)
        self.assertGreaterEqual(time_res.elapsed_seconds, 2.0)
        self.assertIn("thời gian", (time_res.budget_detail or "").lower())

        # 3. Cost budget exhausted ($0.40/1M in + $1.00/1M out => 1000*0.4/1e6 + 500*1/1e6 = $0.0009)
        cost_client = FakeOpenAIClient(
            [
                _make_response(
                    tool_calls=[_make_tool_call("c1", "lookup_order", {"order_id": "NG-20261201"})],
                    prompt_tokens=1000,
                    completion_tokens=500,
                )
            ]
        )
        cost_res = HelpdeskAgent(client=cost_client, max_cost_usd=0.0005).run("Tra đơn")
        self.assertEqual(cost_res.stop_reason, StopReason.BUDGET_EXHAUSTED)
        self.assertTrue(cost_res.handoff_to_human)
        self.assertAlmostEqual(cost_res.cost_usd_used, 0.0009, places=6)
        self.assertIn("chi phí", (cost_res.budget_detail or "").lower())

    def test_s1_04_offline_loop_demo_with_and_without_detector(self) -> None:
        # Without loop detector: hits budget=8 after 8 repeated calls
        res_no_guard = run_helpdesk_agent(
            "Kiểm tra đơn NG-99999999",
            client=make_offline_demo_client("loop"),
            max_steps=8,
            enable_loop_detector=False,
        )
        self.assertEqual(res_no_guard.stop_reason, StopReason.BUDGET_EXHAUSTED)
        self.assertTrue(res_no_guard.handoff_to_human)
        self.assertEqual(res_no_guard.steps_used, 8)
        self.assertEqual(res_no_guard.tool_calls_used, 8)

        # With loop detector enabled: stops at 3rd repeat and hands off to human
        res_guarded = run_helpdesk_agent(
            "Kiểm tra đơn NG-99999999",
            client=make_offline_demo_client("loop"),
            max_steps=8,
            enable_loop_detector=True,
        )
        self.assertEqual(res_guarded.stop_reason, StopReason.LOOP_DETECTED)
        self.assertTrue(res_guarded.handoff_to_human)
        self.assertEqual(res_guarded.steps_used, 3)
        self.assertEqual(res_guarded.tool_calls_used, 2)
        self.assertEqual(res_guarded.loop_pattern, "duplicate_action")
        self.assertTrue(res_guarded.traces[2].blocked_by_loop_detector)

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
        self.assertTrue(result.handoff_to_human)
        self.assertEqual(result.loop_pattern, "cycle_repeat")
        self.assertEqual(result.tool_calls_used, 3)
        self.assertTrue(result.traces[3].blocked_by_loop_detector)

    def test_duplicate_observation_loop_detected(self) -> None:
        client = FakeOpenAIClient(
            [
                _make_response(tool_calls=[_make_tool_call("c1", "lookup_order", {"order_id": "NG-001"})]),
                _make_response(tool_calls=[_make_tool_call("c2", "lookup_order", {"order_id": "NG-002"})]),
                _make_response(tool_calls=[_make_tool_call("c3", "lookup_order", {"order_id": "NG-003"})]),
            ]
        )

        agent = HelpdeskAgent(
            client=client,
            max_steps=6,
            max_identical_observations=3,
            max_no_progress_steps=3,
            tool_executor=lambda _name, _args: {
                "found": False,
                "count": 0,
                "orders": [],
                "message": "Không tìm thấy dữ liệu đơn hàng.",
            },
        )
        result = agent.run("Tra nhiều mã đơn trả về kết quả giống hệt nhau")

        self.assertEqual(result.stop_reason, StopReason.LOOP_DETECTED)
        self.assertTrue(result.handoff_to_human)
        self.assertEqual(result.loop_pattern, "duplicate_observation")
        self.assertEqual(result.tool_calls_used, 3)

    def test_no_progress_loop_detected(self) -> None:
        client = FakeOpenAIClient(
            [
                _make_response(tool_calls=[_make_tool_call("c1", "lookup_order", {"order_id": "NG-99999991"})]),
                _make_response(tool_calls=[_make_tool_call("c2", "lookup_order", {"order_id": "NG-99999992"})]),
                _make_response(tool_calls=[_make_tool_call("c3", "lookup_order", {"order_id": "NG-99999993"})]),
            ]
        )

        def distinct_empty_executor(_name: str, raw_args) -> dict:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            return {
                "found": False,
                "count": 0,
                "orders": [],
                "message": f"Không tìm thấy đơn {parsed['order_id']}.",
            }

        agent = HelpdeskAgent(
            client=client,
            max_steps=6,
            max_identical_observations=3,
            max_no_progress_steps=3,
            tool_executor=distinct_empty_executor,
        )
        result = agent.run("Tìm các mã đơn không tồn tại")

        self.assertEqual(result.stop_reason, StopReason.LOOP_DETECTED)
        self.assertTrue(result.handoff_to_human)
        self.assertEqual(result.loop_pattern, "no_progress")
        self.assertEqual(result.tool_calls_used, 3)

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
        self.assertFalse(result.handoff_to_human)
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
        self.assertTrue(result.handoff_to_human)
        self.assertEqual(sleeps, [])
        self.assertIn("Budget has been exceeded", result.error_detail or "")

    def test_create_fitai_client_requires_api_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                create_fitai_client()


if __name__ == "__main__":
    unittest.main()
