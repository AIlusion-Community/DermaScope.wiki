# 1.Cấu trúc tổng quát
* Loại mô hình: Vision-Language Model (VLM)
* Thành phần chính:
    * Vision encoder: ViT-G/14 trên CLIP, trích đặc trưng từ ảnh lâm sàng
    * Q-Former: module trung gian chuyển token ảnh đến ngôn ngữ (querying latent)
    * Language model: Vicuna-13B (hoặc LLaMA-2) sinh văn bản đặc điểm lâm sàng, chẩn đoán, danh sách bệnh gần đúng
# 2.QUY TRÌNH PHÁT TRIỂN VÀ VẬN HÀNH CỦA SKINGPT-4
## GIAI ĐOẠN 1: THU THẬP DỮ LIỆU
* **Tập dữ liệu Bước 1 (Step 1):**
    * Gồm 3.886 ảnh da từ các bộ SKINCON và Diverse Dermatology Images.
    * Mỗi ảnh được gán nhãn với các khái niệm lâm sàng như: mảng đỏ (erythema), vảy (scale), mụn mủ (pustule), sẹo (scar), v.v.
* **Tập dữ liệu Bước 2 (Step 2):**
    * Gồm 49.043 ảnh từ Dermnet và bộ dữ liệu nội bộ (in-house).
    * Mỗi ảnh đi kèm với mô tả và chẩn đoán chi tiết từ bác sĩ.
    * Ảnh được phân loại vào 15 nhóm bệnh da liễu (mụn, ung thư, nấm, chàm, lupus, herpes, v.v.).
## GIAI ĐOẠN 2: HUẤN LUYỆN MÔ HÌNH (TWO-STEP TRAINING)
* Bước 1: Huấn luyện nhận biết đặc điểm y học trong ảnh
    * Mục tiêu: Cho mô hình học cách mô tả đặc điểm hình ảnh bằng ngôn ngữ tự nhiên.
    * Ví dụ: Thấy được “vảy, hồng ban, nốt mụn nhỏ,...”
* Bước 2: Huấn luyện chẩn đoán bệnh từ ảnh
    * Mục tiêu: Dựa vào các đặc điểm đã học, mô hình học cách đưa ra chẩn đoán chính xác.
    * Dữ liệu gồm ảnh + mô tả chi tiết + tên bệnh.
    * Kết quả: Mô hình có thể mô tả ảnh lâm sàng bằng văn bản + suy luận bệnh chính xác.

**KIẾN TRÚC MÔ HÌNH SKINGPT-4**
    Thành phần | Vai trò chính
    ViT (Vision Transformer) | Trích xuất đặc trưng ảnh da
    Q-Former | Mã hóa ảnh có tính ngữ cảnh
    Alignment Layer | Kết nối giữa phần ảnh và phần ngôn ngữ
    Vicuna (LLM) | Sinh văn bản chẩn đoán và tư vấn dựa trên mô tả ảnh

## GIAI ĐOẠN 3: CHẨN ĐOÁN TƯƠNG TÁC
* Người dùng tải ảnh da lên hệ thống.
* Ảnh được xử lý → mô tả bằng văn bản các đặc điểm lâm sàng.
* Mô hình chẩn đoán loại bệnh.
* Đưa ra lời giải thích và gợi ý điều trị.
* Người dùng có thể hỏi – mô hình phản hồi lại (tương tác).
## GIAI ĐOẠN 4: ĐÁNH GIÁ LÂM SÀNG
* 150 ca bệnh thực tế được đưa vào kiểm thử.
* Các bác sĩ da liễu độc lập:
    * Đánh giá tính đúng/sai của chẩn đoán.
    * Đánh giá mô tả, lời khuyên và khả năng hỗ trợ bệnh nhân.
* Kết quả:
    * 78.76% chẩn đoán đúng hoặc liên quan.
    * 80% đánh giá là hữu ích, dễ hiểu.
    * 91.88% đồng ý rằng hỗ trợ chạy cục bộ giúp bảo vệ quyền riêng tư.

# 3.Pipeline chính (Giai đoạn 3)
<img width="1417" alt="image" src="https://github.com/user-attachments/assets/f8ea81b2-e524-41b0-a503-f556d445784b" />

1. **Tiếp nhận ảnh đầu vào (Input Acquisition)**: 
    * Người dùng (bệnh nhân hoặc bác sĩ) tải ảnh tổn thương da lên hệ thống (Ảnh có thể từ điện thoại, camera chuyên dụng, thiết bị y tế tích hợp)
2. **Trích xuất đặc trưng hình ảnh (Image Feature Extraction)**: 
    * Vision Transformer (ViT): phân chia ảnh thành các “patch”, trích xuất các đặc điểm cục bộ như màu sắc, hình dạng, kết cấu,...
    * Q-Former (Query Transformer): mã hóa đặc trưng ảnh và giữ ngữ cảnh toàn cục.

=> Tạo ra embedding ảnh có ý nghĩa y học.

3. **Liên kết hình ảnh và ngôn ngữ (Multimodal Alignment)**
    * **Linear Projection Layer (Alignment Layer)**: ánh xạ embedding ảnh sang không gian ngôn ngữ.
    * Tích hợp vào mô hình MiniGPT-4 thông qua lớp kết nối này.

4. **Sinh mô tả & phân tích ảnh (Image-to-Text Medical Reasoning)**: Mô hình ngôn ngữ lớn Vicuna (dựa trên LLaMA) được dùng để:
    * Mô tả tổn thương: màu sắc, kích thước, dạng tổn thương.
    * Gợi ý nguyên nhân có thể (UV, vi khuẩn, dị ứng,...).
    * Phân loại nhóm bệnh (eczema, ung thư da, mụn,...).
    * Sinh báo cáo y tế tự nhiên.

5. **Chẩn đoán bệnh (Diagnosis Generation)**: Sử dụng đầu ra từ mô tả lâm sàng để:
    *Gán nhãn bệnh cụ thể.
    *Gợi ý tên bệnh lý.
    *Đưa ra mức độ nghiêm trọng.

==> Tận dụng dữ liệu từ bước 2 của quy trình huấn luyện, đã gắn nhãn cụ thể từ bác sĩ.

6. **Tư vấn điều trị & hội thoại tương tác (Interactive Dialogue)**
    * Người dùng có thể đặt câu hỏi:
    "Tôi nên dùng thuốc gì?"
    "Nguyên nhân là gì?"
    "Tình trạng này có nguy hiểm không?"
    * Hệ thống phản hồi tự nhiên và liên tục.
    * Công nghệ:
        * Natural Language Understanding (NLU) từ Vicuna.
        * Giữ trạng thái hội thoại, cho phép đa lượt hội thoại y tế.
7. **Triển khai & quyền riêng tư (Local Deployment & Privacy)**: 
    * Hệ thống có thể triển khai:
        * Cục bộ (on-premise) tại bệnh viện, thiết bị cá nhân.
        * Không cần kết nối Internet hoặc API tới dịch vụ đám mây.
    * Đảm bảo:
        * Không rò rỉ ảnh bệnh nhân.
        * Không vi phạm quy định GDPR/HIPAA.
8. **Giao diện người dùng (User Interface)**
# 4.Chuẩn bị dữ liệu
* a. Nguồn dữ liệu chính:
    * Tổng số ảnh: ~52.929 ảnh (công khai + private)
* Nguồn công khai:
    * DermNet, ISIC, Fitzpatrick17k, HAM10000
* Nguồn private: thu thập từ các bệnh viện hợp tác, có bác sĩ gắn nhãn
