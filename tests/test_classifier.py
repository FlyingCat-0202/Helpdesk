import json
from types import SimpleNamespace
import unittest

from src.classifier import (
    _extract_json_payload,
    classify_intent,
    make_offline_classifier_client,
)
from src.run_buoi1 import SAMPLE_QUESTIONS
from src.schemas import IntentType


class _RecordingClassifierClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class TestClassifier(unittest.TestCase):
    def test_valid_json_classification(self) -> None:
        client = make_offline_classifier_client(
            [
                json.dumps(
                    {
                        "intent": "order_status",
                        "order_id": "#ng-20261201",
                        "phone": "+84 901 234 567",
                    }
                )
            ]
        )
        res = classify_intent("Kiểm tra đơn NG-20261201", client=client)
        self.assertEqual(res.intent, IntentType.ORDER_STATUS)
        self.assertEqual(res.order_id, "NG-20261201")
        self.assertEqual(res.phone, "0901234567")

    def test_extracts_fenced_and_prose_wrapped_json(self) -> None:
        fenced = (
            "Đây là kết quả phân loại:\n"
            "```json\n"
            '{"intent": "product_inquiry", "order_id": null, "phone": null}\n'
            "```\n"
            "Chúc bạn một ngày tốt lành."
        )
        self.assertEqual(
            _extract_json_payload(fenced),
            '{"intent": "product_inquiry", "order_id": null, "phone": null}',
        )

        client = make_offline_classifier_client([fenced])
        res = classify_intent("Shop có chuột nào dưới 1 triệu không?", client=client)
        self.assertEqual(res.intent, IntentType.PRODUCT_INQUIRY)
        self.assertIsNone(res.order_id)
        self.assertIsNone(res.phone)

    def test_validation_error_triggers_retry_with_feedback(self) -> None:
        client = _RecordingClassifierClient(
            [
                'Kết quả: {"intent": "invalid_enum", "order_id": null, "phone": null, "extra": 1}',
                '{"intent": "return_warranty", "order_id": "NG-20261188", "phone": null}',
            ]
        )
        res = classify_intent(
            "Bàn phím đơn NG-20261188 bị liệt phím, mình muốn bảo hành.",
            client=client,
            max_validation_retries=2,
        )
        self.assertEqual(res.intent, IntentType.RETURN_WARRANTY)
        self.assertEqual(res.order_id, "NG-20261188")
        self.assertEqual(len(client.calls), 2)

        retry_messages = client.calls[1]["messages"]
        self.assertGreaterEqual(len(retry_messages), 4)
        self.assertIn("invalid_enum", retry_messages[2]["content"])
        self.assertIn("JSON Schema", retry_messages[3]["content"])

    def test_exhausting_validation_retries_raises_value_error(self) -> None:
        client = make_offline_classifier_client(
            [
                "not json at all",
                '{"intent": "bad_value"}',
                '{"intent": "still_bad"}',
            ]
        )
        with self.assertRaises(ValueError):
            classify_intent(
                "Tin nhắn bất kỳ",
                client=client,
                max_validation_retries=2,
            )

    def test_offline_classifier_on_sample_questions(self) -> None:
        client = make_offline_classifier_client()
        expected = [
            (IntentType.ORDER_STATUS, "NG-20261201", "0901234567"),
            (IntentType.PRODUCT_INQUIRY, None, None),
            (IntentType.CANCEL_OR_MODIFY_ORDER, "NG-20261205", "0912345678"),
        ]
        for sample, (exp_intent, exp_order, exp_phone) in zip(SAMPLE_QUESTIONS, expected):
            with self.subTest(q_id=sample["id"]):
                parsed = classify_intent(sample["question"], client=client)
                self.assertEqual(parsed.intent, exp_intent)
                self.assertEqual(parsed.order_id, exp_order)
                self.assertEqual(parsed.phone, exp_phone)


if __name__ == "__main__":
    unittest.main()
