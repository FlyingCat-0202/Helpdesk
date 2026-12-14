from enum import Enum
import re
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


ORDER_ID_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9_-]{1,31}$")
PHONE_PATTERN = re.compile(r"^0\d{9,10}$")


class IntentType(str, Enum):
    """Các loại ý định yêu cầu hỗ trợ khách hàng của NovaGear."""

    ORDER_STATUS = "order_status"
    RETURN_WARRANTY = "return_warranty"
    CANCEL_OR_MODIFY_ORDER = "cancel_or_modify_order"
    PRODUCT_INQUIRY = "product_inquiry"
    COMPLAINT_SUPPORT = "complaint_support"
    OTHER = "other"


class IntentClassification(BaseModel):
    """Schema kết quả phân loại ý định và trích xuất thông tin từ tin nhắn khách hàng."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    intent: IntentType = Field(
        ...,
        description=(
            "Ý định chính của khách hàng. Giá trị hợp lệ: "
            "'order_status' (tra cứu trạng thái đơn hàng), "
            "'return_warranty' (đổi trả & bảo hành sản phẩm), "
            "'cancel_or_modify_order' (hủy hoặc thay đổi thông tin đơn hàng), "
            "'product_inquiry' (tư vấn sản phẩm & khuyến mãi), "
            "'complaint_support' (khiếu nại dịch vụ & hỗ trợ trực tiếp), "
            "'other' (yêu cầu khác ngoài phạm vi trên)."
        ),
    )
    order_id: Optional[str] = Field(
        default=None,
        description=(
            "Mã đơn hàng trích xuất từ tin nhắn (ví dụ: NG-20261201, NG-20261213-0042). "
            "Để null nếu khách không cung cấp."
        ),
    )
    phone: Optional[str] = Field(
        default=None,
        description=(
            "Số điện thoại liên hệ trích xuất từ tin nhắn, chuẩn hóa về đầu 0 (10-11 chữ số). "
            "Để null nếu khách không cung cấp."
        ),
    )

    @field_validator("order_id", mode="before")
    @classmethod
    def normalize_order_id(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("order_id phải là chuỗi ký tự")

        cleaned = value.strip().lstrip("#").strip().upper()
        if not cleaned:
            return None
        if not ORDER_ID_PATTERN.fullmatch(cleaned):
            raise ValueError(
                "order_id không hợp lệ (chỉ gồm chữ cái, số, '-' hoặc '_', độ dài 2-32 ký tự)"
            )
        return cleaned

    @field_validator("phone", mode="before")
    @classmethod
    def normalize_phone(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("phone phải là chuỗi ký tự")

        cleaned = re.sub(r"[\s.\-()]+", "", value.strip())
        if not cleaned:
            return None

        if cleaned.startswith("+84"):
            cleaned = "0" + cleaned[3:]
        elif cleaned.startswith("84") and len(cleaned) == 11:
            cleaned = "0" + cleaned[2:]

        if not PHONE_PATTERN.fullmatch(cleaned):
            raise ValueError(
                "phone không hợp lệ (phải bắt đầu bằng 0 và gồm 10-11 chữ số)"
            )
        return cleaned
