# Hệ thống Helpdesk AI — NovaGear

---

## 1. Giới thiệu doanh nghiệp hư cấu

- **Tên doanh nghiệp:** **NovaGear** — Cửa hàng bán lẻ trực tuyến chuyên thiết bị và phụ kiện công nghệ (bàn phím cơ, chuột gaming, tai nghe, màn hình, sạc/cáp), giao hàng toàn quốc.
- **Quy ước mã đơn hàng (`order_id`):** Dạng `NG-YYYYMMDD` hoặc `NG-YYYYMMDD-XXXX` (ví dụ: `NG-20261201`, `NG-20261213-0042`).
- **Mục tiêu dự án:** Xây dựng trợ lý Helpdesk hỗ trợ phân loại yêu cầu khách hàng và xử lý tự động sử dụng FIT-AI LLM API (`Qwen-27B`).

---

## 2. 5 loại yêu cầu khách hàng thường gửi

1. **Tra cứu trạng thái đơn hàng** (`order_status`)
   - **Mô tả:** Khách hỏi tiến độ xử lý, tình trạng vận chuyển, mã vận đơn hoặc thời gian giao hàng dự kiến.
   - **Thông tin thường kèm theo:** `order_id`, `phone`.
   - **Ví dụ:** `"Shop kiểm tra giúp mình đơn NG-20261201 tới đâu rồi ạ? SĐT 0901234567."`

2. **Đổi trả & Bảo hành sản phẩm** (`return_warranty`)
   - **Mô tả:** Khách yêu cầu đổi sản phẩm lỗi kỹ thuật, trả hàng hoàn tiền trong thời hạn quy định hoặc hỏi quy trình bảo hành.
   - **Thông tin thường kèm theo:** `order_id`, `phone`, mô tả lỗi sản phẩm.
   - **Ví dụ:** `"Bàn phím trong đơn NG-20261188 mới nhận bị liệt phím Space, mình muốn đổi cái mới hoặc gửi bảo hành."`

3. **Hủy hoặc thay đổi thông tin đơn hàng** (`cancel_or_modify_order`)
   - **Mô tả:** Khách muốn hủy đơn chưa giao, cập nhật địa chỉ/SĐT nhận hàng hoặc đổi phiên bản/màu sắc sản phẩm.
   - **Thông tin thường kèm theo:** `order_id`, `phone`, nội dung cần thay đổi/hủy.
   - **Ví dụ:** `"Hủy giúp mình đơn NG-20261205 với shop ơi, mình đặt nhầm switch. SĐT của mình là 0912345678."`

4. **Tư vấn sản phẩm & Khuyến mãi** (`product_inquiry`)
   - **Mô tả:** Khách hỏi thông số kỹ thuật, tình trạng còn hàng, so sánh sản phẩm, giá bán, chính sách giao hàng hoặc mã giảm giá.
   - **Thông tin thường kèm theo:** Tên sản phẩm, nhu cầu/ngân sách (thường chưa có `order_id`).
   - **Ví dụ:** `"Bên shop có mẫu chuột không dây nào dưới 1 triệu phù hợp tay nhỏ không? Hiện có mã freeship không ạ?"`

5. **Khiếu nại dịch vụ & Hỗ trợ trực tiếp** (`complaint_support`)
   - **Mô tả:** Khách phản ánh giao sai/thiếu hàng, hư hỏng khi vận chuyển, lỗi thanh toán, thái độ giao hàng hoặc yêu cầu gặp nhân viên hỗ trợ trực tiếp.
   - **Thông tin thường kèm theo:** `order_id` (nếu có), `phone`, nội dung sự cố.
   - **Ví dụ:** `"Mình nhận đơn NG-20261190 nhưng mở hộp ra thiếu dây cáp sạc, cho mình gặp nhân viên xử lý gấp."`

### Bảng tổng hợp

| STT | Loại yêu cầu | Mã `intent` | Thông tin thường trích xuất |
| --- | --- | --- | --- |
| 1 | Tra cứu trạng thái đơn hàng | `order_status` | `order_id`, `phone` |
| 2 | Đổi trả & Bảo hành sản phẩm | `return_warranty` | `order_id`, `phone` |
| 3 | Hủy hoặc thay đổi thông tin đơn hàng | `cancel_or_modify_order` | `order_id`, `phone` |
| 4 | Tư vấn sản phẩm & Khuyến mãi | `product_inquiry` | `phone` (tùy chọn, thường không có `order_id`) |
| 5 | Khiếu nại dịch vụ & Hỗ trợ trực tiếp | `complaint_support` | `order_id` (nếu có), `phone` |

---

## 3. Cấu hình môi trường LLM (FIT-AI)

- **Base URL:** `https://api-fit.hcmus.edu.vn/v1`
- **Model:** `Qwen-27B`
- **Biến môi trường:** `FITAI_API_KEY`

```bash
export FITAI_API_KEY="your-api-key"
```

> **Lưu ý bảo mật:** Không dán hoặc commit API key thật vào mã nguồn hay kho Git công khai; luôn đọc key từ biến môi trường `FITAI_API_KEY`.
