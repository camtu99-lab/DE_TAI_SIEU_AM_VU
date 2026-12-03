"""Kiểm tra nhất quán giữa xác suất, nhãn, điểm nguy cơ, trạng thái và kết luận hiển thị. Trả danh sách lỗi (rỗng = nhất quán)."""
import numpy as np
from . import selective_prediction as SP


def check_output(out, policy):
    errs = []
    if 'reference_mode' not in out or 'threshold' not in out:
        return ['thiếu trường reference_mode/threshold: tệp src/pipeline.py trong repo là bản CŨ, cần chép đủ thư mục src mới']
    p = out.get('p_malignant'); thr = out.get('threshold'); lab = out.get('label'); r = out.get('risk'); st = out.get('status')
    if p is None or not np.isfinite(p) or not (0.0 <= p <= 1.0):
        errs.append('xác suất ác tính ngoài [0,1] hoặc không hợp lệ')
    else:
        if thr is not None and lab != ('malignant' if p >= thr else 'benign'):
            errs.append('nhãn dự đoán không khớp quy tắc xác suất >= ngưỡng quyết định đã khóa')
        row = out.get('row') or {}
        if 'p_mal' in row and abs(float(row['p_mal']) - p) > 1e-9:
            errs.append('xác suất hiển thị khác xác suất mô hình tính')
        if 'pred' in row and int(row['pred']) != int(lab == 'malignant'):
            errs.append('nhãn khác cột pred của hàng đặc trưng')
    if r is not None:
        if not np.isfinite(r) or not (0.0 <= r <= 1.0):
            errs.append('điểm nguy cơ ngoài [0,1]')
        oos = bool(out.get('oos_reasons'))
        exp = SP.decide_status(float(r), policy['t_review'], policy['t_high'], in_scope=not oos)
        if st != exp:
            errs.append(f'trạng thái cảnh báo ({st}) không khớp quy tắc ưu tiên/ngưỡng đã khóa ({exp})')
        if bool(out.get('reference_mode')) != oos:
            errs.append('chế độ tham khảo không khớp tình trạng ngoài phạm vi')
        if st == SP.STATUS_OOS and not oos:
            errs.append('trạng thái ngoài phạm vi nhưng không có lý do')
    return errs
