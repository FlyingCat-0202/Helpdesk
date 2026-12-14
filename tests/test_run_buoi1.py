from pathlib import Path
import tempfile
import unittest

from src.loop_guard import StopReason
from src.run_buoi1 import SAMPLE_QUESTIONS, run_buoi1_samples
from src.schemas import IntentType


class TestRunBuoi1Samples(unittest.TestCase):
    def test_run_buoi1_offline_samples_and_write_report(self) -> None:
        self.assertEqual(len(SAMPLE_QUESTIONS), 3)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "runs" / "buoi1.txt"
            records, report_text = run_buoi1_samples(
                use_real=False,
                output_path=out_file,
            )

            self.assertEqual(len(records), 3)
            self.assertTrue(out_file.exists())
            saved_text = out_file.read_text(encoding="utf-8")
            self.assertEqual(saved_text, report_text)
            self.assertTrue(len(saved_text.strip()) > 0)
            self.assertNotIn("sk" + "-", saved_text)

            expected_intents = [
                IntentType.ORDER_STATUS,
                IntentType.PRODUCT_INQUIRY,
                IntentType.CANCEL_OR_MODIFY_ORDER,
            ]
            expected_tools = [
                ["lookup_order"],
                ["check_inventory"],
                ["lookup_order", "check_inventory"],
            ]

            for rec, exp_intent, exp_tool_list in zip(records, expected_intents, expected_tools):
                self.assertEqual(rec["classification"].intent, exp_intent)
                res = rec["result"]
                self.assertEqual(res.stop_reason, StopReason.COMPLETED)
                self.assertFalse(res.handoff_to_human)
                called_tools = [t.tool_name for t in res.traces]
                self.assertEqual(called_tools, exp_tool_list)
                self.assertTrue(all((t.result or {}).get("found") for t in res.traces))


if __name__ == "__main__":
    unittest.main()
