# BreastVision-XAI V4 (BUS-VERIFY) – ứng dụng Streamlit

## Cài đặt và chạy
1. Python 3.10–3.12. `pip install -r requirements.txt` (bắt buộc `scikit-learn==1.6.1`: mô hình risk đã lưu và kết quả nested CV chỉ tái lập với scikit-learn ≤ 1.6).
2. Đặt thư mục `deploy/` (từ `BreastVision_V4_deploy.zip`: model.pt, deploy_config.json, alert_policy.locked.json, risk/) cạnh `app.py`. (Gói này đã kèm sẵn bản sao trong thư mục `deploy/`.)
3. `streamlit run app.py`. Chạy ngoại tuyến trên CPU; ảnh chỉ xử lý trong bộ nhớ.

## Trạng thái kiểm thử (trung thực)
- Đã kiểm thử: nạp gói risk + chính sách khóa, `analyze_array`, bảng ba vùng, bảng đóng góp, lớp phủ mặt nạ/bằng chứng (với bộ dự đoán GIẢ chỉ để thử luồng code; thử bằng `test_flow.py`).
- CHƯA kiểm thử: nạp `model.pt` bằng PyTorch và chạy giao diện Streamlit trên trình duyệt (môi trường soạn không có torch/streamlit). Cần chạy thử trên máy bạn, chụp ảnh giao diện và đo thời gian suy luận CPU để đưa vào báo cáo.
- Chưa có Grad-CAM trong giao diện; hiện hiển thị bản đồ bằng chứng của chính mô hình.
