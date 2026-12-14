import json
import unittest

from pydantic import ValidationError

from src.loop_guard import (
    LoopDetector,
    StepBudget,
    StopReason,
    canonicalize_observation,
    canonicalize_tool_call,
    extract_progress_keys,
)


class TestStepBudget(unittest.TestCase):
    def test_step_and_tool_call_consumption(self) -> None:
        budget = StepBudget(max_steps=3, max_tool_calls=4)
        self.assertEqual(budget.remaining_steps, 3)
        self.assertEqual(budget.remaining_tool_calls, 4)
        self.assertFalse(budget.is_exhausted)
        self.assertIsNone(budget.exhausted_reason())
        self.assertTrue(budget.can_take_step())
        self.assertTrue(budget.can_call_tool())

        self.assertEqual(budget.consume_step(), 1)
        self.assertEqual(budget.consume_tool_call(), 1)
        self.assertEqual(budget.remaining_steps, 2)
        self.assertEqual(budget.remaining_tool_calls, 3)

        budget.consume_step()
        budget.consume_step()
        self.assertFalse(budget.can_take_step())
        self.assertTrue(budget.is_exhausted)
        self.assertIn("bước", budget.exhausted_reason() or "")

        with self.assertRaises(RuntimeError):
            budget.consume_step()

        budget_tools = StepBudget(max_steps=5, max_tool_calls=2)
        budget_tools.consume_tool_call()
        budget_tools.consume_tool_call()
        self.assertFalse(budget_tools.can_call_tool())
        self.assertTrue(budget_tools.can_take_step())
        self.assertTrue(budget_tools.is_exhausted)
        self.assertIn("lượt gọi tool", budget_tools.exhausted_reason() or "")
        with self.assertRaises(RuntimeError):
            budget_tools.consume_tool_call()

    def test_token_time_and_cost_budgets(self) -> None:
        token_budget = StepBudget(max_tokens=100)
        token_budget.record_usage(60, 30)
        self.assertEqual(token_budget.total_tokens_used, 90)
        self.assertFalse(token_budget.is_exhausted)
        token_budget.record_usage(5, 5)
        self.assertEqual(token_budget.total_tokens_used, 100)
        self.assertTrue(token_budget.is_exhausted)
        self.assertFalse(token_budget.can_take_step())
        self.assertFalse(token_budget.can_call_tool())
        self.assertIn("token", token_budget.exhausted_reason() or "")

        time_budget = StepBudget(max_seconds=5.0)
        time_budget.update_elapsed(4.9)
        self.assertFalse(time_budget.is_exhausted)
        time_budget.update_elapsed(5.0)
        self.assertTrue(time_budget.is_exhausted)
        self.assertIn("thời gian", time_budget.exhausted_reason() or "")

        cost_budget = StepBudget(max_cost_usd=0.50)
        cost_budget.record_usage(input_tokens=500_000, output_tokens=300_000)
        self.assertAlmostEqual(cost_budget.cost_usd_used, 0.50, places=6)
        self.assertTrue(cost_budget.is_exhausted)
        self.assertIn("chi phí", cost_budget.exhausted_reason() or "")

    def test_invalid_budget_limits_and_usage_raise(self) -> None:
        with self.assertRaises(ValidationError):
            StepBudget(max_steps=0)
        with self.assertRaises(ValidationError):
            StepBudget(max_tool_calls=0)
        with self.assertRaises(ValidationError):
            StepBudget(max_tokens=0)
        with self.assertRaises(ValidationError):
            StepBudget(max_seconds=0)
        with self.assertRaises(ValidationError):
            StepBudget(max_cost_usd=0)

        budget = StepBudget()
        with self.assertRaises(ValueError):
            budget.record_usage(-1, 0)


class TestLoopDetector(unittest.TestCase):
    def test_stop_reason_matches_five_slide_modes(self) -> None:
        self.assertEqual(StopReason.COMPLETED.value, "completed")
        self.assertEqual(StopReason.BUDGET_EXHAUSTED.value, "budget_exhausted")
        self.assertEqual(StopReason.LOOP_DETECTED.value, "loop_detected")
        self.assertEqual(StopReason.STUCK.value, "stuck")
        self.assertEqual(StopReason.NEEDS_HUMAN.value, "needs_human")
        self.assertEqual(StopReason.API_ERROR.value, "api_error")

    def test_duplicate_action_triggers_at_third_repeat_with_canonical_args(self) -> None:
        detector = LoopDetector(max_identical_calls=3)

        first = detector.check_and_record_call(
            "lookup_order",
            {"order_id": "NG-20261201", "phone": "0901234567"},
        )
        self.assertFalse(first.is_loop)

        second = detector.check_and_record_call(
            "lookup_order",
            json.dumps({"phone": " 0901234567 ", "order_id": "  NG-20261201  "}),
        )
        self.assertFalse(second.is_loop)

        third = detector.check_and_record_call(
            "lookup_order",
            {"order_id": "NG-20261201", "phone": "0901234567"},
        )
        self.assertTrue(third.is_loop)
        self.assertEqual(third.pattern, "duplicate_action")
        self.assertEqual(third.signature, first.signature)

    def test_sliding_window_eviction_for_duplicate_action(self) -> None:
        detector = LoopDetector(
            window_size=4,
            max_identical_calls=3,
            max_cycle_length=2,
        )
        self.assertFalse(detector.check_and_record_call("lookup_order", {"order_id": "A"}).is_loop)
        self.assertFalse(detector.check_and_record_call("lookup_order", {"order_id": "A"}).is_loop)
        self.assertFalse(detector.check_and_record_call("lookup_order", {"order_id": "B"}).is_loop)
        self.assertFalse(detector.check_and_record_call("lookup_order", {"order_id": "C"}).is_loop)

        # Call 1's "A" has slid out of the 4-item window [A, B, C, A] -> count is 2 (< 3)
        self.assertFalse(detector.check_and_record_call("lookup_order", {"order_id": "A"}).is_loop)
        self.assertFalse(detector.check_and_record_call("lookup_order", {"order_id": "A"}).is_loop)

        third_in_window = detector.check_and_record_call("lookup_order", {"order_id": "A"})
        self.assertTrue(third_in_window.is_loop)
        self.assertEqual(third_in_window.pattern, "duplicate_action")

    def test_distinct_arguments_on_same_tool_are_allowed(self) -> None:
        detector = LoopDetector(max_identical_calls=3)
        for sku in ("NG-KB-001", "NG-MS-001", "NG-HS-001", "NG-MN-001"):
            res = detector.check_and_record_call("check_inventory", {"sku": sku})
            self.assertFalse(res.is_loop)

    def test_cycle_detection_length_two_and_three(self) -> None:
        detector2 = LoopDetector(max_identical_calls=5, max_cycle_length=3)
        seq2 = [
            ("lookup_order", {"order_id": "NG-20261201"}),
            ("check_inventory", {"sku": "NG-MS-001"}),
            ("lookup_order", {"order_id": "NG-20261201"}),
        ]
        for tool, args in seq2:
            self.assertFalse(detector2.check_and_record_call(tool, args).is_loop)

        loop2 = detector2.check_and_record_call("check_inventory", {"sku": "NG-MS-001"})
        self.assertTrue(loop2.is_loop)
        self.assertEqual(loop2.pattern, "cycle_repeat")

        detector3 = LoopDetector(window_size=8, max_identical_calls=5, max_cycle_length=3)
        seq3 = [
            ("check_inventory", {"sku": "NG-KB-001"}),
            ("check_inventory", {"sku": "NG-MS-001"}),
            ("check_inventory", {"sku": "NG-HS-001"}),
            ("check_inventory", {"sku": "NG-KB-001"}),
            ("check_inventory", {"sku": "NG-MS-001"}),
        ]
        for tool, args in seq3:
            self.assertFalse(detector3.check_and_record_call(tool, args).is_loop)

        loop3 = detector3.check_and_record_call("check_inventory", {"sku": "NG-HS-001"})
        self.assertTrue(loop3.is_loop)
        self.assertEqual(loop3.pattern, "cycle_repeat")

    def test_duplicate_observation_with_different_arguments(self) -> None:
        detector = LoopDetector(
            max_identical_calls=3,
            max_identical_observations=3,
            max_no_progress_steps=3,
        )
        identical_obs = {
            "found": False,
            "count": 0,
            "orders": [],
            "message": "Không tìm thấy dữ liệu.",
        }

        for idx, query in enumerate(("NG-001", "NG-002", "NG-003"), start=1):
            pre = detector.check_and_record_call("lookup_order", {"order_id": query})
            self.assertFalse(pre.is_loop)
            post = detector.record_result("lookup_order", identical_obs)
            if idx < 3:
                self.assertFalse(post.is_loop)
            else:
                self.assertTrue(post.is_loop)
                self.assertEqual(post.pattern, "duplicate_observation")

    def test_no_progress_and_fact_discovery_resets_streak_and_reset(self) -> None:
        detector = LoopDetector(
            max_identical_observations=3,
            max_no_progress_steps=3,
        )

        # Two empty/failing observations -> no loop yet
        self.assertFalse(
            detector.record_result(
                "lookup_order",
                {"found": False, "orders": [], "message": "Không thấy NG-A"},
            ).is_loop
        )
        self.assertFalse(
            detector.record_result(
                "lookup_order",
                {"found": False, "orders": [], "message": "Không thấy NG-B"},
            ).is_loop
        )

        # Discovering a new order resets no-progress streak
        self.assertFalse(
            detector.record_result(
                "lookup_order",
                {"found": True, "orders": [{"order_id": "NG-20261201"}]},
            ).is_loop
        )

        # Re-observing already-known order gives no new progress
        self.assertFalse(
            detector.record_result(
                "lookup_order",
                {"found": True, "orders": [{"order_id": "NG-20261201"}], "message": "qua SĐT"},
            ).is_loop
        )

        # Discovering a new SKU resets streak again
        self.assertFalse(
            detector.record_result(
                "check_inventory",
                {"found": True, "items": [{"sku": "NG-KB-001"}]},
            ).is_loop
        )

        # Three consecutive distinct empty observations trigger no_progress
        self.assertFalse(
            detector.record_result(
                "check_inventory",
                {"found": False, "items": [], "message": "Không có mẫu X"},
            ).is_loop
        )
        self.assertFalse(
            detector.record_result(
                "check_inventory",
                {"found": False, "items": [], "message": "Không có mẫu Y"},
            ).is_loop
        )
        third_no_progress = detector.record_result(
            "check_inventory",
            {"found": False, "items": [], "message": "Không có mẫu Z"},
        )
        self.assertTrue(third_no_progress.is_loop)
        self.assertEqual(third_no_progress.pattern, "no_progress")

        detector.reset()
        self.assertFalse(
            detector.record_result(
                "check_inventory",
                {"found": False, "items": [], "message": "Sau reset"},
            ).is_loop
        )

    def test_helpers_and_invalid_init_raise(self) -> None:
        sig = canonicalize_tool_call("lookup_order", "  not-json  ")
        self.assertEqual(sig, 'lookup_order:"not-json"')

        obs_a = canonicalize_observation({"a": 1, "b": "  hi "})
        obs_b = canonicalize_observation({"b": "hi", "a": 1})
        self.assertEqual(obs_a, obs_b)

        self.assertEqual(
            extract_progress_keys({"found": True, "orders": [{"order_id": "NG-1"}]}),
            frozenset({"order:NG-1"}),
        )
        self.assertEqual(
            extract_progress_keys({"found": False, "orders": []}),
            frozenset(),
        )

        with self.assertRaises(ValueError):
            LoopDetector(window_size=1)
        with self.assertRaises(ValueError):
            LoopDetector(max_identical_calls=1)
        with self.assertRaises(ValueError):
            LoopDetector(max_identical_observations=1)
        with self.assertRaises(ValueError):
            LoopDetector(max_no_progress_steps=1)
        with self.assertRaises(ValueError):
            LoopDetector(max_cycle_length=1)


if __name__ == "__main__":
    unittest.main()
