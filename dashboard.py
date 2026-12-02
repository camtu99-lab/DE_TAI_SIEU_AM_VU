"""Giao diện bảng điều khiển BUS-VERIFY (tiếng Việt). Mọi con số lấy từ kết quả phân tích thực tế, không có số mẫu."""
import numpy as np, pandas as pd, cv2, streamlit as st
from src import selective_prediction as SP
import ui_helpers as UI

CSS = """
<style>
.block-container{padding-top:1rem;max-width:1500px}
.hero{background:linear-gradient(100deg,#e8f1fb 0%,#f4f9ff 60%,#e6f6f6 100%);border-radius:14px;padding:20px 28px;margin-bottom:14px}
.hero h1{margin:0;font-size:2rem;color:#17325c}.hero p{margin:4px 0 0;font-size:1.15rem;font-style:italic;color:#27507f}
.card{background:#fff;border:1px solid #e3e9f2;border-radius:14px;padding:14px 18px;box-shadow:0 1px 4px rgba(30,60,110,.06);margin-bottom:12px}
.card h3{margin:0 0 8px;font-size:1.1rem;color:#17325c}
.pill{border-radius:10px;padding:8px 14px;font-weight:700;font-size:1.25rem;display:inline-block}
.pill.b{background:#e3f6ea;color:#1c6b3a}.pill.m{background:#fdeaea;color:#a12020}
.bar{height:10px;border-radius:6px;background:#e9eef5;position:relative;margin:2px 0 8px}.bar>i{display:block;height:10px;border-radius:6px}
.st{display:flex;gap:10px;align-items:center;border:1px solid #e3e9f2;border-radius:10px;padding:7px 10px;margin-bottom:6px;font-size:.88rem}
.st.on{border:2px solid #f0a020;background:#fff6e6}.st small{display:block;color:#667}
.flow{display:flex;gap:14px;align-items:stretch}.flow>div{flex:1;border-radius:12px;padding:10px 16px}
.f1{background:#e8f0fb}.f2{background:#e6f6f4}.f3{background:#fdf1de}
</style>"""

STATUS_INFO = [(SP.STATUS_NONE, 'Chưa thấy dấu hiệu nguy cơ sai theo ngưỡng đã khóa (không phải xác nhận đúng)', '#2e9d57'),
               (SP.STATUS_REVIEW, 'Có dấu hiệu bất định, nên xem xét lại', '#f0a020'),
               (SP.STATUS_HIGH, 'Nguy cơ mô hình dự đoán sai cao, cần thận trọng', '#d63a3a'),
               (SP.STATUS_OOS, 'Ảnh khác biệt so với dữ liệu đã kiểm định', '#7a4bd1')]


def gauge(risk, color, level):
    c = 2 * np.pi * 52; d = c * float(np.clip(risk, 0, 1))
    return (f'<div style="text-align:center"><svg width="170" height="170" viewBox="0 0 140 140"><circle cx="70" cy="70" r="52" fill="none" stroke="#e9eef5" stroke-width="14"/>'
            f'<circle cx="70" cy="70" r="52" fill="none" stroke="{color}" stroke-width="14" stroke-linecap="round" stroke-dasharray="{d:.1f} {c:.1f}" transform="rotate(-90 70 70)"/>'
            f'<text x="70" y="68" text-anchor="middle" font-size="28" font-weight="700" fill="#17325c">{risk:.2f}</text>'
            f'<text x="70" y="88" text-anchor="middle" font-size="11" fill="#556">nguy cơ {level}</text></svg></div>')


def evidence_in_lesion(ev, mask):
    if ev is None or mask is None or not np.asarray(mask).any():
        return None
    e = np.squeeze(np.asarray(ev, np.float32)); e = cv2.resize(e, (256, 256)); e = np.clip(e, 0, None)
    m = cv2.resize((np.asarray(mask) > 0).astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    return float(e[m].sum() / (e.sum() + 1e-12))


def report_text(out, ev_share, t):
    return '\n'.join(['BreastVision-XAI V4 (BUS-VERIFY) - tóm tắt kết quả (công cụ nghiên cứu, không dùng để chẩn đoán)',
                      f"Dự đoán: {'ác tính' if out['label']=='malignant' else 'lành tính'}; xác suất ác tính {out['p_malignant']*100:.1f}%",
                      f"Điểm nguy cơ dự đoán sai: {out['risk']:.3f}; trạng thái: {out['status']}",
                      f"Ngưỡng đã khóa: xem xét lại >= {t['t_review']:.3f}; nguy cơ cao >= {t['t_high']:.3f}",
                      f"Tỉ lệ bằng chứng trong vùng phân vùng: {ev_share*100:.1f}%" if ev_share is not None else 'Không có mặt nạ phân vùng',
                      f"Thời gian suy luận CPU: {out['inference_seconds']:.1f} giây"])


def render_results(out, policy, version=''):
    st.markdown(CSS, unsafe_allow_html=True)
    img, ex = out['image'], out['extra']; mal = out['label'] == 'malignant'; p = out['p_malignant']
    status = out['status']; risk = out['risk']
    level = 'thấp' if risk < policy['t_review'] else ('trung bình' if risk < policy['t_high'] else 'cao')
    color = next(c for s, _, c in STATUS_INFO if s == status)
    ev_share = evidence_in_lesion(ex.get('evidence'), ex.get('mask'))

    a, b = st.columns([1.55, 1.1])
    with a:
        st.markdown('<div class="card"><h3>Kết quả phân tích AI</h3>', unsafe_allow_html=True)
        k1, k2 = st.columns([1, 1])
        with k1:
            st.markdown('**Phân loại tổn thương**')
            st.markdown(f'<span class="pill {"m" if mal else "b"}">{"Ác tính" if mal else "Lành tính"}</span> <small>(dự đoán của mô hình)</small>', unsafe_allow_html=True)
            st.markdown('**Xác suất mô hình dự đoán**')
            for nm, v, col in (('Lành tính', 1 - p, '#2f6fd0'), ('Ác tính', p, '#19b5b0')):
                st.markdown(f'{nm}: **{v:.2f}** ({v*100:.1f}%)<div class="bar"><i style="width:{v*100:.1f}%;background:{col}"></i></div>', unsafe_allow_html=True)
            st.info(f"**Kết luận:** mô hình dự đoán {'ác tính' if mal else 'lành tính'}. Điểm nguy cơ dự đoán sai là {risk:.2f} ({level}), trạng thái: {status}. Đây là hai đại lượng khác nhau.")
        with k2:
            st.markdown('**Kết quả phân vùng tổn thương**')
            st.image(UI.overlay_mask(img, ex.get('mask')), width='stretch')
            if not np.asarray(ex.get('mask', 0)).any():
                st.warning('Mô hình không phân vùng được tổn thương trên ảnh này.')
        st.markdown('</div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="card"><h3>Nguy cơ dự đoán sai</h3>', unsafe_allow_html=True)
        g, s = st.columns([1, 1.5])
        g.markdown(gauge(risk, color, level), unsafe_allow_html=True)
        s.markdown(''.join(f'<div class="st {"on" if st_==status else ""}"><span style="color:{c}">●</span><div><b>{st_}</b><small>{d}</small></div></div>' for st_, d, c in STATUS_INFO), unsafe_allow_html=True)
        if out.get('oos_reasons'):
            st.caption('Lý do ngoài phạm vi: ' + '; '.join(UI.OOS_VI.get(r, r) for r in out['oos_reasons']))
        st.caption(f"Ngưỡng đã khóa: xem xét lại ≥ {policy['t_review']:.3f}; nguy cơ cao ≥ {policy['t_high']:.3f}.")
        st.markdown('</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns([1, 1.25, 1, 1])
    with c1:
        st.markdown('<div class="card"><h3>Bản đồ bằng chứng</h3>', unsafe_allow_html=True)
        st.image(UI.overlay_evidence(img, ex.get('evidence')), width='stretch')
        st.metric('Tỉ lệ bằng chứng nằm trong vùng phân vùng', f'{ev_share*100:.1f}%' if ev_share is not None else 'không có')
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card"><h3>Kiểm chứng phản thực</h3>', unsafe_allow_html=True)
        tab = UI.cf_region_table(ex.get('cf_records'))
        if tab.empty:
            st.warning('Không thực hiện được kiểm chứng phản thực (không có mặt nạ hợp lệ).')
        else:
            st.dataframe(tab.style.format({'Độ nhạy |Δlogit|': '{:.3f}', 'Tỉ lệ đổi nhãn': '{:.0%}'}), hide_index=True, width='stretch')
            les = tab[tab['Vùng'] == UI.REGION_VI['lesion']]
            if len(les):
                st.caption('Đảo nhãn khi can thiệp tổn thương: ' + ('có' if les['Tỉ lệ đổi nhãn'].iloc[0] > 0 else 'không') + '. Đây là phép khảo sát, chưa phải bằng chứng nhân quả.')
        st.markdown('</div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="card"><h3>Độ ổn định</h3>', unsafe_allow_html=True)
        vp = np.asarray(ex.get('view_probs'))
        if vp.ndim == 2 and vp.shape[1] == 2:
            df = pd.DataFrame({'Lành tính': vp[:, 0], 'Ác tính': vp[:, 1]}, index=range(1, len(vp) + 1)); df.index.name = 'Góc nhìn (TTA)'
            st.line_chart(df, height=190, y_label='Xác suất')
            st.caption(f'Ác tính: TB {vp[:,1].mean():.2f} ± {vp[:,1].std():.2f} qua {len(vp)} góc nhìn.')
        st.markdown('</div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="card"><h3>Tóm tắt kết quả</h3>', unsafe_allow_html=True)
        st.markdown(f"- Dự đoán: **{'ác tính' if mal else 'lành tính'}** ({(p if mal else 1-p)*100:.1f}%)\n- Nguy cơ dự đoán sai: **{risk:.2f}** ({status})\n"
                    f"- Bằng chứng trong vùng phân vùng: **{ev_share*100:.1f}%**\n" if ev_share is not None else
                    f"- Dự đoán: **{'ác tính' if mal else 'lành tính'}**\n- Nguy cơ dự đoán sai: **{risk:.2f}** ({status})\n")
        st.download_button('Tải bản tóm tắt (.txt)', report_text(out, ev_share, policy), file_name='tom_tat_BUS-VERIFY.txt')
        st.caption(f"CPU: {out['inference_seconds']:.1f} giây. {version}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="flow"><div class="f1"><b>1. Nhận diện</b><br>Phân loại và phân vùng tổn thương trên ảnh siêu âm.</div>'
                '<div class="f2"><b>2. Kiểm chứng</b><br>Can thiệp phản thực trên tổn thương, vùng quanh, vùng nền và so với vùng đối chứng.</div>'
                '<div class="f3"><b>3. Cảnh báo</b><br>Ước lượng nguy cơ mô hình dự đoán sai và đưa ra trạng thái cảnh báo.</div></div></div>', unsafe_allow_html=True)
