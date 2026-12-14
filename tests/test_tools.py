import json
from pathlib import Path
import unittest

from src import TOOLS_SCHEMA, check_inventory, execute_tool, lookup_order


REPO_ROOT = Path(__file__).resolve().parent.parent
ORDERS_PATH = REPO_ROOT / "data" / "orders.json"
INVENTORY_PATH = REPO_ROOT / "data" / "inventory.json"


class TestLookupOrderTool(unittest.TestCase):
    def test_lookup_by_order_id_variants(self) -> None:
        for raw_id in ("NG-20261201", "ng-20261201", "#ng-20261201", "  #NG-20261201  "):
            with self.subTest(raw_id=raw_id):
                result = lookup_order(order_id=raw_id)
                self.assertTrue(result["found"])
                self.assertEqual(result["count"], 1)
                self.assertEqual(result["orders"][0]["order_id"], "NG-20261201")
                self.assertEqual(result["orders"][0]["status"], "shipping")

    def test_lookup_by_normalized_phone_returns_multiple(self) -> None:
        result = lookup_order(phone="+84 901-234-567")
        self.assertTrue(result["found"])
        self.assertEqual(result["count"], 2)
        order_ids = {order["order_id"] for order in result["orders"]}
        self.assertEqual(order_ids, {"NG-20261201", "NG-20261213-0042"})

    def test_lookup_by_order_id_and_matching_phone(self) -> None:
        result = lookup_order(order_id="NG-20261201", phone="84901234567")
        self.assertTrue(result["found"])
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["orders"][0]["order_id"], "NG-20261201")

    def test_lookup_by_order_id_and_mismatched_phone_returns_not_found(self) -> None:
        result = lookup_order(order_id="NG-20261201", phone="0912345678")
        self.assertFalse(result["found"])
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["orders"], [])

    def test_lookup_nonexistent_and_missing_and_invalid(self) -> None:
        cases = [
            {"order_id": "NG-99999999"},
            {"phone": "0999888777"},
            {},
            {"order_id": "   ", "phone": "  "},
            {"order_id": "NG@INVALID"},
            {"phone": "12345"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                result = lookup_order(**kwargs)
                self.assertFalse(result["found"])
                self.assertEqual(result["count"], 0)
                self.assertEqual(result["orders"], [])


class TestCheckInventoryTool(unittest.TestCase):
    def test_check_by_sku_in_stock_and_out_of_stock(self) -> None:
        in_stock = check_inventory(sku="ng-ms-001")
        self.assertTrue(in_stock["found"])
        self.assertEqual(in_stock["count"], 1)
        self.assertEqual(in_stock["items"][0]["sku"], "NG-MS-001")
        self.assertTrue(in_stock["items"][0]["available"])

        out_of_stock = check_inventory(sku="NG-MS-002")
        self.assertTrue(out_of_stock["found"])
        self.assertEqual(out_of_stock["count"], 1)
        self.assertEqual(out_of_stock["items"][0]["stock"], 0)
        self.assertFalse(out_of_stock["items"][0]["available"])
        self.assertEqual(out_of_stock["items"][0]["restock_date"], "2026-12-20")

        missing = check_inventory(sku="NG-XX-999")
        self.assertFalse(missing["found"])
        self.assertEqual(missing["count"], 0)
        self.assertEqual(missing["items"], [])

    def test_query_accented_and_unaccented_and_filters(self) -> None:
        accented_mouse = check_inventory(query="chuột không dây")
        unaccented_mouse = check_inventory(query="chuot khong day")
        self.assertEqual(accented_mouse["count"], 2)
        self.assertEqual(
            [item["sku"] for item in accented_mouse["items"]],
            [item["sku"] for item in unaccented_mouse["items"]],
        )

        accented_kb = check_inventory(query="bàn phím cơ")
        unaccented_kb = check_inventory(query="ban phim co")
        self.assertEqual(accented_kb["count"], 2)
        self.assertEqual(
            [item["sku"] for item in accented_kb["items"]],
            [item["sku"] for item in unaccented_kb["items"]],
        )

        under_one_million = check_inventory(
            query="chuot khong day",
            max_price_vnd=1_000_000,
            in_stock_only=True,
        )
        self.assertTrue(under_one_million["found"])
        self.assertEqual(under_one_million["count"], 1)
        self.assertEqual(under_one_million["items"][0]["sku"], "NG-MS-001")
        self.assertEqual(under_one_million["items"][0]["price_vnd"], 790_000)

    def test_category_in_stock_invalid_price_and_no_filter(self) -> None:
        cat_accented = check_inventory(category="bàn phím")
        cat_unaccented = check_inventory(category="ban phim")
        self.assertEqual(cat_accented["count"], 2)
        self.assertEqual(cat_unaccented["count"], 2)

        in_stock_only = check_inventory(in_stock_only=True)
        self.assertTrue(in_stock_only["found"])
        self.assertEqual(in_stock_only["count"], 6)
        self.assertTrue(all(item["stock"] > 0 for item in in_stock_only["items"]))

        for bad_price in (-1, True, False):
            with self.subTest(bad_price=bad_price):
                res = check_inventory(max_price_vnd=bad_price)  # type: ignore[arg-type]
                self.assertFalse(res["found"])
                self.assertEqual(res["count"], 0)

        all_items = check_inventory()
        self.assertTrue(all_items["found"])
        self.assertEqual(all_items["count"], 8)


class TestToolsSchemaAndDispatcher(unittest.TestCase):
    def test_tools_schema_structure(self) -> None:
        self.assertEqual(len(TOOLS_SCHEMA), 2)
        names = [tool["function"]["name"] for tool in TOOLS_SCHEMA]
        self.assertEqual(names, ["lookup_order", "check_inventory"])
        for tool in TOOLS_SCHEMA:
            self.assertEqual(tool["type"], "function")
            params = tool["function"]["parameters"]
            self.assertEqual(params["type"], "object")
            self.assertNotIn("data_path", params["properties"])
            self.assertFalse(params["additionalProperties"])

    def test_execute_tool_dict_and_json_string(self) -> None:
        res_order = execute_tool("lookup_order", {"order_id": "NG-20261205"})
        self.assertTrue(res_order["found"])
        self.assertEqual(res_order["orders"][0]["status"], "processing")

        res_inv = execute_tool(
            "check_inventory",
            json.dumps({"query": "tai nghe", "in_stock_only": True}),
        )
        self.assertTrue(res_inv["found"])
        self.assertEqual(res_inv["items"][0]["sku"], "NG-HS-001")

    def test_execute_tool_rejects_invalid_calls(self) -> None:
        unknown = execute_tool("delete_order", {"order_id": "NG-20261201"})
        self.assertFalse(unknown["found"])
        self.assertIn("error", unknown)

        bad_json = execute_tool("lookup_order", "{bad json")
        self.assertFalse(bad_json["found"])
        self.assertIn("error", bad_json)

        injected_path = execute_tool(
            "lookup_order",
            {"order_id": "NG-20261201", "data_path": "/etc/passwd"},
        )
        self.assertFalse(injected_path["found"])
        self.assertIn("error", injected_path)


class TestMockDataIntegrityAndReadOnly(unittest.TestCase):
    def test_order_skus_exist_and_files_not_mutated(self) -> None:
        orders_before = ORDERS_PATH.read_bytes()
        inventory_before = INVENTORY_PATH.read_bytes()

        orders = json.loads(orders_before.decode("utf-8"))
        inventory = json.loads(inventory_before.decode("utf-8"))
        inventory_skus = {item["sku"] for item in inventory}

        for order in orders:
            for item in order["items"]:
                self.assertIn(item["sku"], inventory_skus)

        lookup_order(order_id="NG-20261201")
        lookup_order(phone="0901234567")
        check_inventory(query="chuot khong day", max_price_vnd=1_000_000, in_stock_only=True)
        execute_tool("check_inventory", {"sku": "NG-KB-001"})

        self.assertEqual(ORDERS_PATH.read_bytes(), orders_before)
        self.assertEqual(INVENTORY_PATH.read_bytes(), inventory_before)


if __name__ == "__main__":
    unittest.main()
