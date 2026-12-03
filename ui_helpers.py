"""Hàm hỗ trợ giao diện BUS-VERIFY (thuần numpy/cv2/pandas, không cần torch để kiểm thử)."""
import numpy as np, pandas as pd, cv2

REGION_VI = {'lesion': 'Vùng tổn thương', 'peri': 'Vùng quanh tổn thương', 'bg': 'Vùng nền'}


def overlay_mask(img, mask, color=(0, 200, 255)):
    out = img.copy()
    if mask is None or not np.asarray(mask).any():
        return out
    m = (np.asarray(mask) > 0).astype(np.uint8)
    tint = out.copy(); tint[m > 0] = color
    out = cv2.addWeighted(out, 0.75, tint, 0.25, 0)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, 2)
    return out


def overlay_evidence(img, evidence, alpha=0.45):
    if evidence is None:
        return img.copy()
    e = np.squeeze(np.asarray(evidence, np.float32))
    e = cv2.resize(e, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    e = (e - e.min()) / (e.max() - e.min() + 1e-8)
    heat = cv2.applyColorMap((e * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return cv2.addWeighted(img, 1 - alpha, heat, alpha, 0)


def cf_region_table(records):
    """Tổng hợp bản ghi phản thực thành bảng ba vùng + đối chứng. Trả DataFrame rỗng nếu không có bản ghi."""
    if not records:
        return pd.DataFrame()
    r = pd.DataFrame(records)
    rows = []
    for key, name in (('lesion', REGION_VI['lesion']), ('peri', REGION_VI['peri']), ('bg', REGION_VI['bg'])):
        s = r[(r.group == 'region') & (r.region == key)]
        if len(s):
            rows.append(dict(Vùng=name, Loại='Can thiệp vùng thật', **{'Độ nhạy |Δlogit|': s.absdz.mean(), 'Tỉ lệ đổi nhãn': s.flip.mean(), 'Số phép thử': len(s)}))
    for grp, name in (('matched', 'Đối chứng tương đồng (diện tích, cường độ)'), ('random', 'Đối chứng ngẫu nhiên')):
        s = r[r.group == grp]
        if len(s):
            rows.append(dict(Vùng=name, Loại='Vùng đối chứng', **{'Độ nhạy |Δlogit|': s.absdz.mean(), 'Tỉ lệ đổi nhãn': s.flip.mean(), 'Số phép thử': len(s)}))
    return pd.DataFrame(rows)


FEATURE_VI = {'p_mal': 'Xác suất ác tính', 'margin_abs': 'Biên logit', 'conf': 'Độ tin cậy', 'thr_margin': 'Cách ngưỡng quyết định',
              'view_js': 'Bất đồng giữa góc nhìn (JS)', 'view_dz_sd': 'Dao động logit giữa góc nhìn', 'prediction_stability': 'Ổn định dự đoán',
              'view_dz_absmax': 'Biến động logit lớn nhất', 'mask_consistency': 'Nhất quán mặt nạ', 'evidence_stability': 'Ổn định bản đồ bằng chứng',
              'lesion_sens': 'Độ nhạy vùng tổn thương', 'peri_sens': 'Độ nhạy vùng quanh', 'bg_sens': 'Độ nhạy vùng nền', 'lesion_dir': 'Hướng thay đổi (tổn thương)',
              'lesion_bg_contrast': 'Tương phản tổn thương–nền', 'lesion_peri_contrast': 'Tương phản tổn thương–quanh', 'cf_specificity': 'Độ đặc hiệu so với đối chứng',
              'cf_z': 'Z so với đối chứng', 'cf_flip_rate': 'Tỉ lệ đổi nhãn', 'cf_consistency': 'Nhất quán phản thực', 'lesion_flip': 'Đổi nhãn khi can thiệp tổn thương',
              'bg_flip': 'Đổi nhãn khi can thiệp nền', 'ev_faithfulness': 'Faithfulness bản đồ bằng chứng', 'cf_missing': 'Thiếu đặc trưng phản thực'}


def contribution_table(contrib, top=8):
    if contrib is None:
        return pd.DataFrame()
    c = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:top]
    return pd.DataFrame({'Yếu tố': [FEATURE_VI.get(k, k) for k in c.index], 'Đóng góp vào logit nguy cơ': c.values,
                         'Chiều tác động': ['làm TĂNG nguy cơ sai' if v > 0 else 'làm GIẢM nguy cơ sai' for v in c.values]})


from src import input_check as _IC
OOS_VI = {**_IC.REASON_VI, 'mask_empty': 'Không phân vùng được tổn thương', 'mask_too_large': 'Mặt nạ chiếm diện tích quá lớn',
          'mask_fragmented': 'Mặt nạ bị chia thành quá nhiều mảnh', 'no_segmentation': 'Không có kết quả phân vùng',
          'image_statistics_out_of_range': 'Thống kê ảnh nằm ngoài phạm vi dữ liệu đã kiểm định (độ sáng, độ nét, màu...)'}


def perturbation_check(img, predict_fn, T, thr, seed=0):
    """Hai biến đổi nhẹ bảo toàn nhãn để hiển thị trong thẻ 'Kiểm chứng phản thực (XAI)': tăng sáng +10% và nhiễu Gauss nhẹ (σ = 0.01 trên thang 0-1).
    Chạy THẬT qua mô hình (không có số mẫu). Trả list dict(name, image, p_mal)."""
    from src import uncertainty as UN
    x = img.astype(np.float32)
    bright = np.clip(x * 1.10, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(int(seed))
    noisy = np.clip(x + 255.0 * 0.01 * rng.standard_normal(x.shape), 0, 255).astype(np.uint8)
    L = np.asarray(predict_fn(np.stack([bright, noisy]))['logits'], np.float64)
    P = UN.softmax(L, T)
    return [dict(name='Tăng sáng (+10%)', image=bright, p_mal=float(P[0, 1])),
            dict(name='Nhiễu nhẹ (σ = 0.01)', image=noisy, p_mal=float(P[1, 1]))]
