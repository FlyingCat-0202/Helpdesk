import json
import unittest

from pydantic import ValidationError

from src.loop_guard import (
    LoopDetector,
    StepBudget,
    canonicalize_tool_call,
)


class TestStepBudget(unittest.TestCase):
    def test_step_and_tool_call_consumption(self) -> None:
        budget = StepBudget(max_steps=3, max_tool_calls=4)
        self.assertEqual(budget.remaining_steps, 3)
        self.assertEqual(budget.remaining_tool_calls, 4)
        self.assertFalse(budget.is_exhausted)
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

        with self.assertRaises(RuntimeError):
            budget.consume_step()

        budget.consume_tool_call()
        budget.consume_tool_call()
        budget.consume_tool_call()
        self.assertFalse(budget.can_call_tool())
        with self.assertRaises(RuntimeError):
            budget.consume_tool_call()

    def test_invalid_budget_limits_raise_validation_error(self) -> None:
        with self.assertRaises(ValidationError):
            StepBudget(max_steps=0)
        with self.assertRaises(ValidationError):
            StepBudget(max_tool_calls=0)


class TestLoopDetector(unittest.TestCase):
    def test_exact_repeat_with_equivalent_arguments(self) -> None:
        detector = LoopDetector(max_identical_calls=2)

        first = detector.check_and_record_call(
            "lookup_order",
            {"order_id": "NG-20261201", "phone": "0901234567"},
        )
        self.assertFalse(first.is_loop)

        second = detector.check_and_record_call(
            "lookup_order",
            json.dumps({"phone": " 0901234567 ", "order_id": "  NG-20261201  "}),
        )
        self.assertTrue(second.is_loop)
        self.assertEqual(second.pattern, "exact_repeat")
        self.assertEqual(second.signature, first.signature)

    def test_distinct_arguments_on_same_tool_are_allowed(self) -> None:
        detector = LoopDetector(max_identical_calls=2)
        for sku in ("NG-KB-001", "NG-MS-001", "NG-HS-001"):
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

        detector3 = LoopDetector(max_identical_calls=5, max_cycle_length=3)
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

    def test_consecutive_failures_and_reset(self) -> None:
        detector = LoopDetector(max_consecutive_failures=3)

        self.assertFalse(
            detector.record_result("lookup_order", {"found": False}).is_loop
        )
        self.assertFalse(
            detector.record_result("lookup_order", {"error": "bad args"}).is_loop
        )
        # Success resets streak
        self.assertFalse(
            detector.record_result("lookup_order", {"found": True}).is_loop
        )

        self.assertFalse(
            detector.record_result("lookup_order", {"found": False}).is_loop
        )
        self.assertFalse(
            detector.record_result("lookup_order", {"found": False}).is_loop
        )
        third_fail = detector.record_result("lookup_order", {"found": False})
        self.assertTrue(third_fail.is_loop)
        self.assertEqual(third_fail.pattern, "consecutive_failures")

        detector.reset()
        self.assertFalse(
            detector.record_result("lookup_order", {"found": False}).is_loop
        )

    def test_canonicalize_handles_invalid_json_and_invalid_init_raises(self) -> None:
        sig = canonicalize_tool_call("lookup_order", "  not-json  ")
        self.assertEqual(sig, 'lookup_order:"not-json"')

        with self.assertRaises(ValueError):
            LoopDetector(max_identical_calls=1)
        with self.assertRaises(ValueError):
            LoopDetector(max_cycle_length=1)
        with self.assertRaises(ValueError):
            LoopDetector(max_consecutive_failures=0)


if __name__ == "__main__":
    unittest.main()
