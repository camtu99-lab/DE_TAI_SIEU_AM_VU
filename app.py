"""BreastVision-XAI V4 (BUS-VERIFY) — ứng dụng Streamlit chạy ngoại tuyến.
Quy trình thống nhất: nhận diện (phân loại + phân vùng) -> kiểm chứng (phản thực 3 vùng) -> cảnh báo (điểm nguy cơ dự đoán sai).
Chạy:  streamlit run app.py        Cần thư mục deploy/ (model.pt, deploy_config.json, alert_policy.locked.json, risk/) cạnh app.py.
Ảnh người dùng chỉ xử lý trong bộ nhớ: không ghi đĩa, không gửi ra ngoài."""
import os, sys, io, time, platform
import numpy as np
import streamlit as st
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src import pipeline as PL, failure_risk as FR, selective_prediction as SP
from src.preprocessing import InvalidImageError
import ui_helpers as UI

DEPLOY = os.environ.get('BUSVERIFY_DEPLOY', os.path.join(ROOT, 'deploy'))
MAX_MB = 15
st.set_page_config(page_title='BreastVision-XAI V4 (BUS-VERIFY)', page_icon='🩺', layout='wide')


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

st.title('BreastVision-XAI V4 (BUS-VERIFY)')
st.caption('Không chỉ đưa ra dự đoán, mà còn kiểm chứng bằng chứng và cảnh báo khi dự đoán có nguy cơ sai. Công cụ nghiên cứu và giáo dục, không dùng để chẩn đoán.')

with st.sidebar:
    st.header('Giới hạn sử dụng')
    st.markdown('- Chỉ dùng cho ảnh siêu âm vú dạng B-mode.\n- Không thay thế bác sĩ; không dùng để quyết định lâm sàng.\n'
                '- Hệ thống đã kiểm tra trên BUS-BRA và BUSI; hiệu năng trên thiết bị khác chưa được kiểm định.\n'
                '- Phát hiện lỗi chưa chứng minh vượt trội độ tin cậy softmax có ý nghĩa thống kê.\n'
                '- Không có trạng thái "an toàn" hay "không mắc ung thư".')
    st.header('Bảo mật')
    st.markdown('Ảnh chỉ xử lý trong bộ nhớ, không lưu và không truyền đi. Ứng dụng chạy ngoại tuyến.')
    st.header('Máy chạy')
    st.text(f'{platform.system()} {platform.machine()}\nCPU: {os.cpu_count()} luồng\nThiết bị suy luận: CPU')

try:
    bundle, predictor = load_all()
except FR.RiskModelMissing as e:
    st.error(f'Thiếu hoặc hỏng gói triển khai: {e}'); st.stop()
except Exception as e:
    st.error(f'Không nạp được mô hình: {e}'); st.stop()

if not bundle.risk_enabled:
    st.error(f'Điểm nguy cơ bị tắt: {bundle.risk_error}. Ứng dụng không tạo điểm giả.'); st.stop()

up = st.file_uploader('Tải ảnh siêu âm (PNG/JPG)', type=['png', 'jpg', 'jpeg'])
if up is None:
    st.info('Chọn một ảnh để bắt đầu.'); st.stop()
if up.size > MAX_MB * 1024 * 1024:
    st.error(f'Tệp lớn hơn {MAX_MB} MB.'); st.stop()
try:
    rgb = np.array(Image.open(io.BytesIO(up.getvalue())).convert('RGB'))
except Exception:
    st.error('Không đọc được ảnh (tệp hỏng hoặc không phải ảnh).'); st.stop()

if st.button('Phân tích', type='primary'):
    try:
        with st.spinner('Đang phân loại, kiểm chứng phản thực và ước lượng nguy cơ...'):
            st.session_state['out'] = PL.analyze_array(rgb, predictor, bundle, with_cf=True)
    except InvalidImageError as e:
        st.error(f'Ảnh không hợp lệ: {e}'); st.session_state.pop('out', None)
    except Exception as e:
        st.error(f'Lỗi khi phân tích: {e}'); st.session_state.pop('out', None)

out = st.session_state.get('out')
if out is None:
    st.image(rgb, caption='Ảnh đã tải', width=360); st.stop()

img, ex = out['image'], out['extra']
st.subheader('1. Nhận diện: phân loại và phân vùng')
c1, c2, c3 = st.columns(3)
c1.image(img, caption='Ảnh đầu vào (đã căn vuông 256×256)', use_container_width=True)
c2.image(UI.overlay_mask(img, ex.get('mask')), caption='Vùng tổn thương do mô hình phân vùng', use_container_width=True)
c3.image(UI.overlay_evidence(img, ex.get('evidence')), caption='Bản đồ bằng chứng (nơi mô hình dựa vào)', use_container_width=True)

m1, m2 = st.columns(2)
m1.metric('Xác suất mô hình dự đoán tổn thương ÁC TÍNH', f"{out['p_malignant']*100:.1f}%",
          'dự đoán: ác tính' if out['label'] == 'malignant' else 'dự đoán: lành tính', delta_color='off')
m1.caption(f"Ngưỡng quyết định đã khóa: {bundle.cfg['threshold']:.2f}")
m2.metric('Điểm nguy cơ mô hình dự đoán SAI', f"{out['risk']*100:.1f}%")
m2.caption('Hai đại lượng này khác nhau: điểm nguy cơ KHÔNG phải xác suất ác tính.')

st.subheader('2. Kiểm chứng bằng chứng (can thiệp phản thực trên ba vùng)')
tab = UI.cf_region_table(ex.get('cf_records'))
if tab.empty:
    st.warning('Không thực hiện được kiểm chứng phản thực (không có mặt nạ hợp lệ).')
else:
    st.dataframe(tab.style.format({'Độ nhạy |Δlogit|': '{:.3f}', 'Tỉ lệ đổi nhãn': '{:.0%}'}), hide_index=True, use_container_width=True)
    st.caption('Nếu dự đoán thật sự dựa vào tổn thương thì làm mờ/thay thế vùng tổn thương phải làm logit thay đổi nhiều hơn so với vùng đối chứng tương đồng. Đây là phép khảo sát, chưa phải bằng chứng nhân quả.')

st.subheader('3. Cảnh báo')
level, msg = STATUS_STYLE[out['status']]
getattr(st, level)(f"**{out['status']}**. {msg}")
if out.get('oos_reasons'):
    st.write('Lý do ngoài phạm vi: ' + '; '.join(UI.OOS_VI.get(r, r) for r in out['oos_reasons']))
st.caption(f"Ngưỡng đã khóa: xem xét lại ≥ {bundle.policy['t_review']:.3f}, nguy cơ cao ≥ {bundle.policy['t_high']:.3f}. "
           'Chính sách này chọn ngưỡng cố định theo từng ảnh, khác với việc chọn 20% ảnh nguy cơ cao nhất khi đánh giá nghiên cứu.')
ct = UI.contribution_table(out.get('contributions'))
if not ct.empty:
    st.markdown('**Những yếu tố liên quan nhiều nhất đến điểm nguy cơ**')
    st.dataframe(ct.style.format({'Đóng góp vào logit nguy cơ': '{:+.2f}'}), hide_index=True, use_container_width=True)
    st.caption('Đóng góp của mô hình tuyến tính vào điểm nguy cơ; đây là mô tả mối liên quan, không phải nguyên nhân.')
st.caption(f"Thời gian suy luận trên CPU: {out['inference_seconds']:.1f} giây. Phiên bản {bundle.cfg.get('version')}.")
