"""Kiểm tra ảnh đầu vào TRƯỚC khi đưa vào mô hình (chạy trên ảnh gốc của người dùng).
Không dùng ground-truth, không thay đổi mô hình, nhiệt độ hay ngưỡng đã khóa; chỉ phát hiện đầu vào khó hợp lệ với phạm vi đã kiểm định.
Hai mức:
  invalid : không thể phân tích (ảnh hỏng, quá nhỏ, trống)            -> KHÔNG chạy mô hình
  oos     : phân tích được nhưng ngoài phạm vi đã kiểm định           -> chạy ở CHẾ ĐỘ THAM KHẢO, trạng thái 'Đầu vào ngoài phạm vi'
Ngưỡng dưới đây là ngưỡng bảo thủ, chọn theo hình học/thống kê chung của ảnh B-mode, CHƯA hiệu chỉnh trên toàn bộ BUS-BRA/BUSI;
dùng evaluate_input_check.py để đo tỉ lệ gắn cờ nhầm trên thư mục ảnh hợp lệ trước khi dựa vào."""
import numpy as np, cv2

VERSION = 3   # tăng khi thay đổi giao diện hàm; app.py kiểm tra để phát hiện repo trộn tệp cũ/mới

MIN_SIDE_INVALID = 64        # < 64 px: không thể phân tích
MIN_SIDE_OOS = 160           # < 160 px: độ phân giải thấp hơn nhiều so với ảnh trong bộ dữ liệu
ASPECT_OOS = (0.45, 2.2)     # tỉ lệ rộng/cao ngoài khoảng này: bất thường
COLOR_FRAC_OOS = 0.12        # tỉ lệ điểm ảnh có màu rõ rệt (siêu âm B-mode thuần xám; Doppler/ảnh chụp thì không)
SEAM_BAND = (0.42, 0.58)     # đường nối hai khung ghép đều nhau thường nằm gần giữa ảnh
SEAM_THRESH = 0.50           # tỉ lệ hàng có cạnh dọc mạnh bất thường tại cùng một cột
SEP_FRAC = 0.88              # tỉ lệ chiều dài đường kẻ phân khung tối thiểu
SEP_CONTRAST = 28.0          # độ tương phản (mức xám) của đường kẻ so với hai bên
CONTENT_STD_MIN = 6.0

REASON_VI = {
    'corrupt': 'Ảnh hỏng hoặc không đọc được',
    'too_small': 'Ảnh quá nhỏ để phân tích',
    'blank': 'Ảnh gần như đồng nhất (trống)',
    'low_resolution': 'Độ phân giải thấp hơn nhiều so với ảnh trong bộ dữ liệu kiểm định',
    'unusual_aspect': 'Tỉ lệ khung hình bất thường (có thể là ảnh ghép hoặc ảnh cắt dở)',
    'color_image': 'Ảnh có nhiều màu (không phải siêu âm B-mode thuần xám: có thể là Doppler, đàn hồi hoặc ảnh chụp)',
    'multi_panel_vertical': 'Có vạch phân chia dọc: ảnh có vẻ ghép nhiều khung hình',
    'multi_panel_horizontal': 'Có vạch phân chia ngang: ảnh có vẻ ghép nhiều khung hình',
}
INVALID = {'corrupt', 'too_small', 'blank'}


def _content_box(gray):
    """Hộp bao vùng có nội dung (bỏ viền đen/đệm)."""
    m = gray > 12
    if m.mean() < 0.02:
        return 0, gray.shape[0], 0, gray.shape[1]
    ys, xs = np.where(m)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def _separator(g, axis):
    """Tìm đường kẻ phân khung chạy suốt chiều cao (axis=1: đường dọc) hoặc chiều rộng (axis=0: đường ngang) trong dải 20%-80% ở giữa."""
    a = g if axis == 1 else g.T                          # a: (dài, ngang); tìm cột
    H, W = a.shape
    if W < 40 or H < 40:
        return False, 0.0
    lo, hi = int(0.2 * W), int(0.8 * W)
    best = 0.0
    k = max(3, W // 60)                                   # độ rộng lân cận so sánh
    for x in range(max(lo, k + 1), min(hi, W - k - 1)):
        col = a[:, x].astype(np.float32)
        left = a[:, x - k - 1:x - 1].mean(1); right = a[:, x + 2:x + k + 2].mean(1)
        nb = 0.5 * (left + right)
        dark = (col < nb - SEP_CONTRAST) ; bright = (col > nb + SEP_CONTRAST)
        frac = max(dark.mean(), bright.mean())
        best = max(best, float(frac))
    return best >= SEP_FRAC, best


def center_seam_score(gray):
    """Điểm đường nối ở giữa ảnh: tỉ lệ hàng (12%-88% chiều cao) có cạnh dọc mạnh bất thường (> 3 lần mức biến thiên thông thường của chính hàng đó) tại cùng một cột trong dải 42%-58% chiều rộng.
    Ngưỡng 0.50 rút ra từ 2 ảnh hai khung thật (điểm 0,60 và 0,82) và ~120 ảnh đơn (tối đa 0,41); mẫu rất nhỏ, CẦN đo lại bằng evaluate_input_check.py."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0); H, W = g.shape
    if H < 40 or W < 60:
        return 0.0
    a = g[int(.12 * H):int(.88 * H)]; D = np.abs(a[:, 4:] - a[:, :-4]); ratio = D / (np.median(D, 1, keepdims=True) + 1.0)
    cons = (ratio > 3.0).mean(0); lo, hi = int(SEAM_BAND[0] * W), int(SEAM_BAND[1] * W)
    return float(cons[lo:hi].max()) if hi > lo else 0.0


def standardize_external(rgb):
    """Chuẩn hóa tuỳ chọn cho ảnh chụp từ video/màn hình máy siêu âm: (1) chuyển xám (bộ dữ liệu phát triển là ảnh xám), (2) cắt viền đen quanh vùng ảnh.
    KHÔNG làm sạch chữ chú thích hay dấu đo; KHÔNG nằm trong quy trình đã kiểm định, nên mọi kết quả sau chuẩn hóa phải được nêu rõ trong báo cáo."""
    a = np.asarray(rgb)
    g = cv2.cvtColor(a[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
    m = cv2.GaussianBlur(g, (0, 0), 2) > 18
    cols = np.where(m.mean(0) > 0.35)[0]; rows = np.where(m.mean(1) > 0.35)[0]
    if len(cols) and len(rows):
        c = g[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        if c.size >= 0.35 * g.size:
            g = c
    return np.stack([g] * 3, -1)


def check_image(rgb):
    """rgb: uint8 HxWx3 (hoặc None/hỏng). Trả dict(invalid=[...], oos=[...], metrics={...}). Không ném ngoại lệ."""
    out = dict(invalid=[], oos=[], metrics={})
    try:
        a = np.asarray(rgb)
        if a.ndim == 2:
            a = np.stack([a] * 3, -1)
        if a.ndim != 3 or a.shape[2] < 3 or a.size == 0 or not np.isfinite(a.astype(np.float32)).all():
            raise ValueError
        a = a[..., :3]
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
    except Exception:
        out['invalid'].append('corrupt'); return out
    H, W = a.shape[:2]; out['metrics'].update(height=int(H), width=int(W))
    if min(H, W) < MIN_SIDE_INVALID:
        out['invalid'].append('too_small'); return out
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    y0, y1, x0, x1 = _content_box(gray)
    g = gray[y0:y1, x0:x1]
    if g.size == 0 or float(g.std()) < CONTENT_STD_MIN:
        out['invalid'].append('blank'); return out
    out['metrics']['content_std'] = float(g.std())
    if min(H, W) < MIN_SIDE_OOS:
        out['oos'].append('low_resolution')
    asp = (x1 - x0) / max(y1 - y0, 1); out['metrics']['aspect'] = float(asp)
    if not (ASPECT_OOS[0] <= asp <= ASPECT_OOS[1]):
        out['oos'].append('unusual_aspect')
    hsv = cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
    colored = (hsv[..., 1] > 70) & (hsv[..., 2] > 60)
    out['metrics']['color_frac'] = float(colored.mean())
    if colored.mean() > COLOR_FRAC_OOS:
        out['oos'].append('color_image')
    sc = center_seam_score(gray); out['metrics']['center_seam'] = sc
    gs = cv2.GaussianBlur(g, (0, 0), 1.2)                # làm mịn speckle trước khi tìm đường kẻ
    v, sv = _separator(gs, 1); h, sh = _separator(gs, 0)
    out['metrics'].update(sep_vertical=sv, sep_horizontal=sh)
    if v or sc >= SEAM_THRESH:
        out['oos'].append('multi_panel_vertical')
    if h:
        out['oos'].append('multi_panel_horizontal')
    return out
