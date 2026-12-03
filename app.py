"""BreastVision-XAI V4 (BUS-VERIFY) — ứng dụng Streamlit chạy ngoại tuyến.
Quy trình thống nhất: nhận diện (phân loại + phân vùng) -> kiểm chứng (phản thực 3 vùng) -> cảnh báo (điểm nguy cơ dự đoán sai).
Chạy:  streamlit run app.py        Cần thư mục deploy/ (model.pt, deploy_config.json, alert_policy.locked.json, risk/) cạnh app.py.
Ứng dụng không ghi ảnh ra đĩa; chạy cục bộ thì không truyền ảnh ra ngoài."""
import os, sys, io, time, platform
import numpy as np
import streamlit as st
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src import pipeline as PL, failure_risk as FR, selective_prediction as SP, consistency as CS
from src.preprocessing import InvalidImageError
import ui_helpers as UI

DEPLOY = os.environ.get('BUSVERIFY_DEPLOY', os.path.join(ROOT, 'deploy'))
MAX_MB = 15
st.set_page_config(page_title='BreastVision-XAI V4 (BUS-VERIFY)', page_icon='🩺', layout='wide', initial_sidebar_state='collapsed')


@st.cache_resource(show_spinner='Đang nạp mô hình (lần đầu)...')
def load_all():
    import torch
    from src import inference as INF
    bundle = PL.Bundle(DEPLOY)
    device = torch.device('cpu')
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    predictor = INF.load_predictor(os.path.join(DEPLOY, bundle.cfg.get('checkpoint', 'model.pt')), device)
    return bundle, predictor


STATUS_STYLE = {SP.STATUS_NONE: ('success', 'Chưa có dấu hiệu nguy cơ dự đoán sai theo ngưỡng đã khóa. Đây KHÔNG phải xác nhận kết quả đúng.'),
                SP.STATUS_REVIEW: ('warning', 'Nên xem xét lại kết quả này.'),
                SP.STATUS_HIGH: ('error', 'Nguy cơ mô hình dự đoán sai cao: cần người có chuyên môn xem xét.'),
                SP.STATUS_OOS: ('warning', 'Ảnh nằm ngoài phạm vi dữ liệu đã kiểm định: kết quả không đáng tin để diễn giải.')}

import dashboard as DB
if not (hasattr(PL, 'IC') and hasattr(CS, 'check_output') and getattr(PL.IC, 'VERSION', 0) >= 3 and hasattr(PL.IC, 'standardize_external')):
    st.error('Repo đang trộn tệp cũ và mới: trong thư mục src/ còn tệp cũ (thường là src/input_check.py hoặc src/pipeline.py). Hãy XÓA thư mục src/ cũ rồi chép toàn bộ thư mục src/ từ gói mới, sau đó Reboot app.'); st.stop()

FOOTER_MD = ('**Giới hạn sử dụng**\n\n- Chỉ dùng cho ảnh siêu âm vú dạng B-mode.\n- Không thay thế bác sĩ; không dùng để quyết định lâm sàng.\n'
             '- Hệ thống đã kiểm tra trên BUS-BRA và BUSI; hiệu năng trên thiết bị khác chưa được kiểm định.\n'
             '- Phát hiện lỗi chưa chứng minh vượt trội độ tin cậy softmax có ý nghĩa thống kê.\n'
             '- Không có trạng thái "an toàn" hay "không mắc ung thư".\n\n'
             '**Bảo mật**\n\nỨng dụng không ghi ảnh ra đĩa. **Khi chạy cục bộ**: ảnh chỉ xử lý trong bộ nhớ, không truyền đi, chạy ngoại tuyến.  \n'
             '**Bản online (Streamlit Cloud)**: ảnh được gửi tới máy chủ của dịch vụ nên chỉ dùng để trình diễn với ảnh từ bộ dữ liệu công khai, không tải ảnh bệnh nhân thật.\n\n'
             f'**Máy chạy**\n\n{platform.system()} {platform.machine()} · CPU: {os.cpu_count()} luồng · Thiết bị suy luận: CPU')

try:
    bundle, predictor = load_all()
except FR.RiskModelMissing as e:
    st.error(f'Thiếu hoặc hỏng gói triển khai: {e}'); st.stop()
except Exception as e:
    st.error(f'Không nạp được mô hình: {e}'); st.stop()
if not bundle.risk_enabled:
    st.error(f'Điểm nguy cơ bị tắt: {bundle.risk_error}. Ứng dụng không tạo điểm giả.'); st.stop()


def input_slot(box):
    up = box.file_uploader('Tải ảnh siêu âm (PNG/JPG)', type=['png', 'jpg', 'jpeg'], label_visibility='collapsed')
    rgb = None
    if up is not None:
        if up.size > MAX_MB * 1024 * 1024:
            box.error(f'Tệp lớn hơn {MAX_MB} MB.')
        else:
            try:
                rgb = np.array(Image.open(io.BytesIO(up.getvalue())).convert('RGB'))
            except Exception:
                box.error('Không đọc được ảnh (tệp hỏng hoặc không phải ảnh).')
    if rgb is not None:
        frame = box.container(key='inimg'); frame.image(rgb, width='stretch')
        box.markdown(DB.input_meta(up.name, rgb, up.size), unsafe_allow_html=True)
        if box.button('Phân tích bằng AI', type='primary', width='stretch', key='analyze'):
            try:
                with st.spinner('Đang phân loại, kiểm chứng phản thực và ước lượng nguy cơ...'):
                    use_std = bool(st.session_state.get('standardize', False))
                    from src import input_check as _IC
                    res = PL.analyze_array(_IC.standardize_external(rgb) if use_std else rgb, predictor, bundle, with_cf=True); res['standardized'] = use_std
                    errs = CS.check_output(res, bundle.policy)
                    if errs:                                   # không bao giờ hiển thị kết quả không nhất quán
                        raise RuntimeError('Kết quả không nhất quán: ' + '; '.join(errs))
                    try:                                       # 2 biến đổi nhẹ cho thẻ "Kiểm chứng phản thực (XAI)"; lỗi ở đây không làm mất kết quả chính
                        res['perturb'] = UI.perturbation_check(res['image'], predictor, bundle.cfg['temperature'], bundle.cfg['threshold'], seed=int(bundle.cfg.get('seed', 0)))
                    except Exception:
                        res['perturb'] = None
                    st.session_state['out'] = res; st.session_state['name'] = up.name
            except InvalidImageError as e:
                box.error(f'Ảnh không hợp lệ: {e}'); st.session_state.pop('out', None)
            except Exception as e:
                box.error(f'Lỗi khi phân tích: {e}'); st.session_state.pop('out', None)
    with box.expander('Hướng dẫn và tùy chọn nâng cao'):
        st.markdown(DB.GUIDE)
        st.toggle('Chuẩn hóa ảnh ngoài (chuyển xám + cắt viền đen)', key='standardize', help='Mặc định tắt. Dùng cho ảnh chụp từ video/màn hình máy siêu âm khác. Kết quả cần được ghi rõ là đã chuẩn hóa.')
        st.toggle('Chế độ đánh giá ngoài (nghiên cứu): hiện điểm nguy cơ cả khi ảnh ngoài phạm vi', key='research', help='Mặc định tắt. Điểm hiển thị chỉ để thống kê, không đáng tin với ảnh ngoài phạm vi.')
    if rgb is None:
        st.session_state.pop('out', None)
        box.caption('Chỉ dùng ảnh siêu âm vú B-mode, tối đa 15 MB.')


DB.page(lambda: st.session_state.get('out'), bundle.policy, input_slot, f"Phiên bản {bundle.cfg.get('version')}", footer_md=FOOTER_MD)
