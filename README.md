# BreastVision-XAI V4 (BUS-VERIFY) – ứng dụng Streamlit

## Cài đặt và chạy
1. Python 3.10–3.12. `pip install -r requirements.txt` (bắt buộc `scikit-learn==1.6.1`: mô hình risk đã lưu và kết quả nested CV chỉ tái lập với scikit-learn ≤ 1.6).
2. Đặt thư mục `deploy/` (từ `BreastVision_V4_deploy.zip`: model.pt, deploy_config.json, alert_policy.locked.json, risk/) cạnh `app.py`. (Gói này đã kèm sẵn bản sao trong thư mục `deploy/`.)
3. `streamlit run app.py`. Chạy ngoại tuyến trên CPU; ảnh chỉ xử lý trong bộ nhớ.

## Trạng thái kiểm thử (trung thực)
- Đã kiểm thử: nạp gói risk + chính sách khóa, `analyze_array`, bảng ba vùng, bảng đóng góp, lớp phủ mặt nạ/bằng chứng (với bộ dự đoán GIẢ chỉ để thử luồng code; thử bằng `test_flow.py`).
- CHƯA kiểm thử: nạp `model.pt` bằng PyTorch và chạy giao diện Streamlit trên trình duyệt (môi trường soạn không có torch/streamlit). Cần chạy thử trên máy bạn, chụp ảnh giao diện và đo thời gian suy luận CPU để đưa vào báo cáo.
- Chưa có Grad-CAM trong giao diện; hiện hiển thị bản đồ bằng chứng của chính mô hình.

## Kiểm tra logic (trước khi dùng)
- `python test_logic.py` (đặt biến `PUBLISHED=<thư mục kết quả thực nghiệm>` để đối chiếu thêm với 3 tệp dự đoán đã công bố): kiểm tra nhiệt độ/ngưỡng khóa, thứ tự ưu tiên trạng thái, kiểm tra đầu vào, tính nhất quán. Bộ dự đoán trong bài thử là GIẢ (chỉ để thử logic).
- `python evaluate_input_check.py <thư mục ảnh hợp lệ>`: đo tỉ lệ gắn cờ nhầm của bộ kiểm tra đầu vào trên ảnh BUS-BRA/BUSI của bạn. Ngưỡng của bộ kiểm tra chưa được hiệu chỉnh trên toàn bộ dữ liệu, chỉ mới thử trên 9 ảnh siêu âm thật và các ảnh lỗi giả lập.

## Đánh giá ngoài có nhãn
`python evaluate_external.py <thư mục ảnh> <nhan.csv>`: chạy mọi ảnh (kể cả ảnh bị gắn cờ ngoài phạm vi), báo cáo độ chính xác, độ nhạy, độ đặc hiệu, AUROC và tỉ lệ lỗi theo từng trạng thái cảnh báo. Không đổi nhiệt độ/ngưỡng đã khóa, không loại ảnh theo kết quả dự đoán. Bộ thử của công cụ này chỉ dùng bộ dự đoán giả để kiểm tra luồng code; chưa chạy với mô hình thật.
