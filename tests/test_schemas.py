import json
import unittest

from pydantic import ValidationError

from src import IntentClassification, IntentType


class TestIntentClassificationSchema(unittest.TestCase):
    def test_all_supported_intents(self) -> None:
        expected_intents = [
            "order_status",
            "return_warranty",
            "cancel_or_modify_order",
            "product_inquiry",
            "complaint_support",
            "other",
        ]
        for intent_value in expected_intents:
            with self.subTest(intent=intent_value):
                item = IntentClassification(intent=intent_value)
                self.assertEqual(item.intent, IntentType(intent_value))
                self.assertIsNone(item.order_id)
                self.assertIsNone(item.phone)

    def test_blank_optional_fields_normalize_to_none(self) -> None:
        item = IntentClassification(
            intent=IntentType.PRODUCT_INQUIRY,
            order_id="   #  ",
            phone="  - . () ",
        )
        self.assertIsNone(item.order_id)
        self.assertIsNone(item.phone)

    def test_order_id_normalization(self) -> None:
        cases = [
            ("NG-20261201", "NG-20261201"),
            ("  #ng-20261213-0042  ", "NG-20261213-0042"),
            ("#ng_0099", "NG_0099"),
        ]
        for raw_order_id, expected in cases:
            with self.subTest(raw_order_id=raw_order_id):
                item = IntentClassification(
                    intent=IntentType.ORDER_STATUS,
                    order_id=raw_order_id,
                )
                self.assertEqual(item.order_id, expected)

    def test_phone_normalization(self) -> None:
        cases = [
            ("0901234567", "0901234567"),
            ("0901 234 567", "0901234567"),
            ("0901-234-567", "0901234567"),
            ("(090) 123.4567", "0901234567"),
            ("+84 912 345 678", "0912345678"),
            ("84912345678", "0912345678"),
            ("02812345678", "02812345678"),
        ]
        for raw_phone, expected in cases:
            with self.subTest(raw_phone=raw_phone):
                item = IntentClassification(
                    intent=IntentType.ORDER_STATUS,
                    phone=raw_phone,
                )
                self.assertEqual(item.phone, expected)

    def test_invalid_inputs_raise_validation_error(self) -> None:
        with self.assertRaises(ValidationError):
            IntentClassification()  # type: ignore[call-arg]

        invalid_payloads = [
            {"intent": "unknown_intent"},
            {"intent": "order_status", "order_id": "A"},
            {"intent": "order_status", "order_id": "-NG123"},
            {"intent": "order_status", "order_id": "NG 2026"},
            {"intent": "order_status", "order_id": "NG@123"},
            {"intent": "order_status", "order_id": 12345},
            {"intent": "order_status", "phone": "12345"},
            {"intent": "order_status", "phone": "090123456"},
            {"intent": "order_status", "phone": "090123456789"},
            {"intent": "order_status", "phone": "090abc4567"},
            {"intent": "order_status", "phone": 901234567},
            {"intent": "order_status", "unexpected_field": "extra"},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    IntentClassification.model_validate(payload)

    def test_json_round_trip_and_schema(self) -> None:
        raw_json = json.dumps(
            {
                "intent": "cancel_or_modify_order",
                "order_id": "#ng-20261205",
                "phone": "+84 912-345-678",
            }
        )
        parsed = IntentClassification.model_validate_json(raw_json)
        self.assertEqual(parsed.intent, IntentType.CANCEL_OR_MODIFY_ORDER)
        self.assertEqual(parsed.order_id, "NG-20261205")
        self.assertEqual(parsed.phone, "0912345678")

        dumped = parsed.model_dump(mode="json")
        self.assertEqual(
            dumped,
            {
                "intent": "cancel_or_modify_order",
                "order_id": "NG-20261205",
                "phone": "0912345678",
            },
        )

        schema = IntentClassification.model_json_schema()
        self.assertIn("intent", schema["properties"])
        self.assertIn("order_id", schema["properties"])
        self.assertIn("phone", schema["properties"])
        self.assertIs(schema.get("additionalProperties"), False)


if __name__ == "__main__":
    unittest.main()
