import json
import re
import time
from types import SimpleNamespace
from typing import Any, Callable, Optional
import unicodedata

from pydantic import ValidationError

from src.agent import DEFAULT_MODEL, call_with_backoff, create_fitai_client
from src.schemas import IntentClassification, IntentType


INTENT_SCHEMA_JSON = json.dumps(
    IntentClassification.model_json_schema(),
    ensure_ascii=False,
)

CLASSIFIER_SYSTEM_PROMPT = (
    "Bạn là bộ phân loại ý định (Intent Classifier) cho hệ thống Helpdesk cửa hàng công nghệ NovaGear.\n"
    "Hãy phân tích tin nhắn khách hàng để xác định:\n"
    "- intent: chọn 1 trong 6 giá trị hợp lệ:\n"
    "  + 'order_status': hỏi trạng thái xử lý, tiến độ giao hàng, mã vận đơn.\n"
    "  + 'return_warranty': yêu cầu đổi trả sản phẩm lỗi hoặc hỏi bảo hành.\n"
    "  + 'cancel_or_modify_order': yêu cầu hủy đơn, đổi sản phẩm/phiên bản/địa chỉ/SĐT trong đơn đã đặt.\n"
    "  + 'product_inquiry': tư vấn sản phẩm, hỏi thông số, giá bán, tồn kho, khuyến mãi.\n"
    "  + 'complaint_support': khiếu nại giao sai/thiếu hàng, hư hỏng, sự cố thanh toán hoặc đòi gặp nhân viên.\n"
    "  + 'other': yêu cầu khác ngoài các nhóm trên.\n"
    "- order_id: mã đơn hàng dạng NG-... nếu khách có đề cập, ngược lại để null.\n"
    "- phone: số điện thoại liên hệ nếu có, ngược lại để null.\n\n"
    "QUY TẮC BẮT BUỘC: CHỈ trả về duy nhất một JSON object hợp lệ khớp đúng JSON Schema sau, "
    "không thêm giải thích hay markdown code fence:\n"
    f"{INTENT_SCHEMA_JSON}"
)


def _extract_json_payload(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return text[start : end + 1].strip()
    return text


def classify_intent(
    user_message: str,
    *,
    client: Any = None,
    model: str = DEFAULT_MODEL,
    max_validation_retries: int = 2,
    max_retries: int = 3,
    backoff_base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> IntentClassification:
    """Phân loại ý định ra JSON có kiểm chứng Pydantic + retry kèm lỗi/schema (mẫu s1_01)."""
    if max_validation_retries < 0:
        raise ValueError("max_validation_retries phải >= 0.")

    resolved_client = client if client is not None else create_fitai_client()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    last_error: Optional[Exception] = None
    for attempt in range(max_validation_retries + 1):
        response = call_with_backoff(
            lambda: resolved_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
            ),
            max_retries=max_retries,
            base_delay=backoff_base_delay,
            sleep_fn=sleep_fn,
        )
        raw_content = getattr(response.choices[0].message, "content", None) or ""
        payload = _extract_json_payload(str(raw_content))

        try:
            return IntentClassification.model_validate_json(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            if attempt >= max_validation_retries:
                break
            messages.append({"role": "assistant", "content": str(raw_content)})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Output trước đó không hợp lệ ({exc}). "
                        "Hãy sửa đúng lỗi trên và CHỈ trả về duy nhất một JSON object hợp lệ khớp JSON Schema:\n"
                        f"{INTENT_SCHEMA_JSON}"
                    ),
                }
            )

    raise ValueError(
        f"Không thể parse IntentClassification hợp lệ sau {max_validation_retries + 1} lần thử: {last_error}"
    ) from last_error


def _normalize_ascii(text: str) -> str:
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    without_accents = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return re.sub(r"\s+", " ", without_accents.lower()).strip()


def _heuristic_classify_json(text: str) -> str:
    order_match = re.search(r"\bNG-\d{8}(?:-\d{4})?\b", text, flags=re.IGNORECASE)
    order_id = order_match.group(0).upper() if order_match else None

    phone_match = re.search(r"(?<!\d)(?:\+84|0)(?:[\s.\-]*\d){9,10}(?!\d)", text)
    phone: Optional[str] = None
    if phone_match:
        try:
            phone = IntentClassification.normalize_phone(phone_match.group(0))
        except ValueError:
            phone = None

    norm = _normalize_ascii(text)
    if any(
        kw in norm
        for kw in ("huy don", "doi sang", "thay doi don", "doi dia chi", "sua don", "chinh sua don")
    ):
        intent = IntentType.CANCEL_OR_MODIFY_ORDER
    elif any(
        kw in norm
        for kw in ("bao hanh", "doi tra", "tra hang", "liet phim", "loi ky thuat", "hoan tien")
    ):
        intent = IntentType.RETURN_WARRANTY
    elif any(
        kw in norm
        for kw in ("khieu nai", "thieu hang", "giao sai", "hu hong", "gap nhan vien", "su co")
    ):
        intent = IntentType.COMPLAINT_SUPPORT
    elif order_id or any(
        kw in norm for kw in ("kiem tra don", "tra cuu don", "toi dau", "trang thai", "van don")
    ):
        intent = IntentType.ORDER_STATUS
    elif any(
        kw in norm
        for kw in (
            "tu van",
            "con hang",
            "ton kho",
            "gia",
            "chuot",
            "ban phim",
            "tai nghe",
            "man hinh",
            "cap sac",
            "cu sac",
            "khuyen mai",
            "freeship",
        )
    ):
        intent = IntentType.PRODUCT_INQUIRY
    else:
        intent = IntentType.OTHER

    return json.dumps(
        {
            "intent": intent.value,
            "order_id": order_id,
            "phone": phone,
        },
        ensure_ascii=False,
    )


class _OfflineClassifierCompletions:
    def __init__(self, responses: Optional[list[str]] = None) -> None:
        self._responses = list(responses) if responses is not None else None

    def create(self, **kwargs: Any) -> SimpleNamespace:
        if self._responses is not None:
            if not self._responses:
                raise AssertionError("Không còn mock response nào trong offline classifier.")
            content = self._responses.pop(0)
        else:
            messages = kwargs.get("messages") or []
            first_user_msg = next(
                (str(m.get("content", "")) for m in messages if m.get("role") == "user"),
                "",
            )
            content = _heuristic_classify_json(first_user_msg)

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=content,
                        tool_calls=None,
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=160, completion_tokens=28),
        )


def make_offline_classifier_client(responses: Optional[list[str]] = None) -> Any:
    """Tạo fake OpenAI client offline cho classify_intent."""
    completions = _OfflineClassifierCompletions(responses=responses)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))
