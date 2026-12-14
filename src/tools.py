import json
from pathlib import Path
import re
from typing import Any, Callable, Optional, Union
import unicodedata

from src.schemas import IntentClassification


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_ORDERS_PATH = DATA_DIR / "orders.json"
DEFAULT_INVENTORY_PATH = DATA_DIR / "inventory.json"


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Dữ liệu trong '{path}' phải là danh sách JSON.")
    return data


def _normalize_text(text: str) -> str:
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    without_accents = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return re.sub(r"\s+", " ", without_accents.lower()).strip()


def lookup_order(
    order_id: Optional[str] = None,
    phone: Optional[str] = None,
    data_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Tra cứu thông tin đơn hàng từ dữ liệu JSON (chỉ đọc)."""
    try:
        norm_order_id = IntentClassification.normalize_order_id(order_id)
        norm_phone = IntentClassification.normalize_phone(phone)
    except ValueError as exc:
        return {
            "found": False,
            "count": 0,
            "orders": [],
            "message": str(exc),
        }

    if norm_order_id is None and norm_phone is None:
        return {
            "found": False,
            "count": 0,
            "orders": [],
            "message": "Vui lòng cung cấp mã đơn hàng (order_id) hoặc số điện thoại (phone) để tra cứu.",
        }

    orders = _load_json_list(data_path or DEFAULT_ORDERS_PATH)

    if norm_order_id is not None:
        matched_order = next(
            (o for o in orders if str(o.get("order_id", "")).upper() == norm_order_id),
            None,
        )
        if matched_order is None:
            return {
                "found": False,
                "count": 0,
                "orders": [],
                "message": f"Không tìm thấy đơn hàng với mã '{norm_order_id}'.",
            }
        if norm_phone is not None and matched_order.get("customer_phone") != norm_phone:
            return {
                "found": False,
                "count": 0,
                "orders": [],
                "message": f"Mã đơn hàng '{norm_order_id}' không khớp với số điện thoại đã cung cấp.",
            }
        return {
            "found": True,
            "count": 1,
            "orders": [matched_order],
            "message": "Tìm thấy 1 đơn hàng.",
        }

    matched_orders = [o for o in orders if o.get("customer_phone") == norm_phone]
    if not matched_orders:
        return {
            "found": False,
            "count": 0,
            "orders": [],
            "message": "Không tìm thấy đơn hàng nào với số điện thoại đã cung cấp.",
        }
    return {
        "found": True,
        "count": len(matched_orders),
        "orders": matched_orders,
        "message": f"Tìm thấy {len(matched_orders)} đơn hàng.",
    }


def _enrich_inventory_item(item: dict[str, Any]) -> dict[str, Any]:
    return {
        **item,
        "available": bool(item.get("stock", 0) > 0),
    }


def check_inventory(
    query: Optional[str] = None,
    sku: Optional[str] = None,
    category: Optional[str] = None,
    max_price_vnd: Optional[int] = None,
    in_stock_only: bool = False,
    data_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Tra cứu tồn kho và thông tin sản phẩm từ dữ liệu JSON (chỉ đọc)."""
    if max_price_vnd is not None:
        if isinstance(max_price_vnd, bool) or not isinstance(max_price_vnd, int) or max_price_vnd < 0:
            return {
                "found": False,
                "count": 0,
                "items": [],
                "message": "Giá tối đa (max_price_vnd) phải là số nguyên không âm.",
            }

    if not isinstance(in_stock_only, bool):
        return {
            "found": False,
            "count": 0,
            "items": [],
            "message": "Tham số in_stock_only phải là giá trị boolean.",
        }

    for field_name, field_val in (("query", query), ("sku", sku), ("category", category)):
        if field_val is not None and not isinstance(field_val, str):
            return {
                "found": False,
                "count": 0,
                "items": [],
                "message": f"Tham số {field_name} phải là chuỗi ký tự.",
            }

    items = _load_json_list(data_path or DEFAULT_INVENTORY_PATH)

    if sku is not None and sku.strip():
        norm_sku = sku.strip().upper()
        sku_matches = [
            item for item in items if str(item.get("sku", "")).upper() == norm_sku
        ]
        if not sku_matches:
            return {
                "found": False,
                "count": 0,
                "items": [],
                "message": f"Không tìm thấy sản phẩm với mã SKU '{norm_sku}'.",
            }
        filtered = []
        for item in sku_matches:
            if max_price_vnd is not None and int(item.get("price_vnd", 0)) > max_price_vnd:
                continue
            if in_stock_only and int(item.get("stock", 0)) <= 0:
                continue
            filtered.append(_enrich_inventory_item(item))

        if not filtered:
            return {
                "found": False,
                "count": 0,
                "items": [],
                "message": f"Không tìm thấy sản phẩm với mã SKU '{norm_sku}' đáp ứng điều kiện lọc.",
            }
        return {
            "found": True,
            "count": len(filtered),
            "items": filtered,
            "message": f"Tìm thấy {len(filtered)} sản phẩm.",
        }

    norm_category = _normalize_text(category) if category else ""
    query_tokens = _normalize_text(query).split() if query else []

    results: list[dict[str, Any]] = []
    for item in items:
        if norm_category and norm_category not in _normalize_text(str(item.get("category", ""))):
            continue
        if query_tokens:
            searchable = _normalize_text(
                " ".join(
                    [
                        str(item.get("sku", "")),
                        str(item.get("name", "")),
                        str(item.get("category", "")),
                        str(item.get("specs", "")),
                    ]
                )
            )
            if not all(token in searchable for token in query_tokens):
                continue
        if max_price_vnd is not None and int(item.get("price_vnd", 0)) > max_price_vnd:
            continue
        if in_stock_only and int(item.get("stock", 0)) <= 0:
            continue
        results.append(_enrich_inventory_item(item))

    if not results:
        return {
            "found": False,
            "count": 0,
            "items": [],
            "message": "Không tìm thấy sản phẩm nào phù hợp trong kho.",
        }

    return {
        "found": True,
        "count": len(results),
        "items": results,
        "message": f"Tìm thấy {len(results)} sản phẩm.",
    }


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": (
                "Tra cứu trạng thái, sản phẩm, vận chuyển và thanh toán của đơn hàng NovaGear "
                "theo mã đơn hàng (order_id) hoặc số điện thoại (phone)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Mã đơn hàng, ví dụ: NG-20261201 hoặc NG-20261213-0042.",
                    },
                    "phone": {
                        "type": "string",
                        "description": "Số điện thoại khách hàng, ví dụ: 0901234567 hoặc +84901234567.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_inventory",
            "description": (
                "Kiểm tra tồn kho, giá bán, thông số và ngày dự kiến nhập lại hàng của sản phẩm NovaGear "
                "theo từ khóa, mã SKU, danh mục, giá tối đa hoặc tình trạng còn hàng."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Từ khóa tìm kiếm tên hoặc thông số sản phẩm (hỗ trợ có dấu/không dấu).",
                    },
                    "sku": {
                        "type": "string",
                        "description": "Mã SKU sản phẩm, ví dụ: NG-MS-001.",
                    },
                    "category": {
                        "type": "string",
                        "description": "Danh mục sản phẩm, ví dụ: Bàn phím cơ, Chuột gaming, Tai nghe, Màn hình, Sạc & Cáp.",
                    },
                    "max_price_vnd": {
                        "type": "integer",
                        "description": "Giá tối đa tính bằng VND, ví dụ: 1000000.",
                    },
                    "in_stock_only": {
                        "type": "boolean",
                        "description": "Chỉ trả về các sản phẩm đang còn hàng (stock > 0).",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
]

_TOOL_REGISTRY: dict[str, tuple[Callable[..., dict[str, Any]], set[str]]] = {
    "lookup_order": (lookup_order, {"order_id", "phone"}),
    "check_inventory": (
        check_inventory,
        {"query", "sku", "category", "max_price_vnd", "in_stock_only"},
    ),
}


def execute_tool(
    tool_name: str,
    arguments: Union[dict[str, Any], str, None] = None,
) -> dict[str, Any]:
    """Điều phối gọi tool đọc theo tên và tham số JSON từ LLM."""
    if tool_name not in _TOOL_REGISTRY:
        return {
            "found": False,
            "error": f"Tool không hợp lệ: '{tool_name}'.",
        }

    if arguments is None:
        parsed_args: dict[str, Any] = {}
    elif isinstance(arguments, str):
        try:
            loaded = json.loads(arguments)
        except json.JSONDecodeError as exc:
            return {
                "found": False,
                "error": f"JSON tham số không hợp lệ: {exc}",
            }
        if not isinstance(loaded, dict):
            return {
                "found": False,
                "error": "Tham số JSON phải là một object.",
            }
        parsed_args = loaded
    elif isinstance(arguments, dict):
        parsed_args = arguments
    else:
        return {
            "found": False,
            "error": "Tham số phải là dict hoặc chuỗi JSON object.",
        }

    tool_fn, allowed_keys = _TOOL_REGISTRY[tool_name]
    unexpected_keys = sorted(set(parsed_args.keys()) - allowed_keys)
    if unexpected_keys:
        return {
            "found": False,
            "error": f"Tham số không được hỗ trợ cho '{tool_name}': {', '.join(unexpected_keys)}.",
        }

    return tool_fn(**parsed_args)
