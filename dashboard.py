"""Giao diện bảng điều khiển BUS-VERIFY (tiếng Việt). Mọi con số lấy từ kết quả phân tích thực tế, không có số mẫu."""
import numpy as np, pandas as pd, cv2, streamlit as st
from src import selective_prediction as SP
import ui_helpers as UI

CSS = """
<style>
html{scroll-behavior:smooth}
.block-container{padding-top:3.4rem;max-width:1500px}
html{font-size:15px}
.stMarkdown p,.stMarkdown li{font-size:.93rem}
div[data-testid="stMetricValue"]{font-size:1.6rem}
header[data-testid="stHeader"]{background:transparent}
.topbar{display:flex;align-items:center;gap:26px;padding:8px 6px 10px;border-bottom:1px solid #e3e9f2;margin-bottom:10px;flex-wrap:wrap}
.topbar .logo{font-size:1.45rem;font-weight:800;color:#17325c}.topbar .logo span{color:#6a5acd}
.topbar a{color:#27507f;text-decoration:none;font-weight:600;padding:7px 14px;border-radius:9px}.topbar a.on{background:#1f6fe0;color:#fff}
.topbar .right{margin-left:auto}.topbar .right a{background:#1f4fa8;color:#fff}
.hero{background:linear-gradient(100deg,#dfeaf9 0%,#eef5ff 55%,#dff3f3 100%);border-radius:14px;padding:26px 34px;margin-bottom:14px;position:relative;overflow:hidden}
.hero h1{margin:0;font-size:2.1rem;color:#17325c}.hero p{margin:6px 0 0;font-size:1.2rem;font-style:italic;color:#27507f}
.hero svg{position:absolute;right:30px;top:14px;opacity:.55}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px!important;border:1px solid #e3e9f2!important;box-shadow:0 1px 5px rgba(30,60,110,.07);background:#fff}
.ct{font-size:1.08rem;font-weight:700;color:#17325c;margin:0 0 6px}
.pill{border-radius:10px;padding:8px 14px;font-weight:700;font-size:1.25rem;display:inline-block}
.pill.b{background:#e3f6ea;color:#1c6b3a}.pill.m{background:#fdeaea;color:#a12020}.pill.ref{background:#eceff3;color:#556070}
.bar{height:10px;border-radius:6px;background:#e9eef5;margin:2px 0 8px}.bar>i{display:block;height:10px;border-radius:6px}
.st{display:flex;gap:10px;align-items:center;border:1px solid #e3e9f2;border-radius:10px;padding:6px 10px;margin-bottom:6px;font-size:.84rem}
.st.on{border:2px solid #f0a020;background:#fff6e6}.st small{display:block;color:#667;font-size:.74rem;line-height:1.25}
.ok{background:#e8f6ed;color:#1c6b3a;border-radius:8px;padding:6px 10px;font-size:.85rem}
.flow{display:flex;gap:14px;align-items:stretch}.flow>div{flex:1;border-radius:12px;padding:10px 16px}
.f1{background:#e8f0fb}.f2{background:#e6f6f4}.f3{background:#fdf1de}
.ph{min-height:300px;display:flex;align-items:center;justify-content:center;color:#8a97aa;text-align:center;padding:40px 10px;border:1px dashed #c9d3e2;border-radius:10px}
</style>"""

TOPBAR = """<div class="topbar"><div class="logo"><span>&#127895;</span> BreastVision-XAI</div>
<a class="on" href="#trang-chu">Trang chủ</a><a href="#phan-tich">Phân tích ảnh</a><a href="#do-tin-cay">Độ tin cậy AI</a><a href="#phuong-phap">Phương pháp</a><a href="#bao-cao">Báo cáo</a>
<div class="right"><a href="#phan-tich">Tải ảnh lên</a></div></div>
<div id="trang-chu"></div><div class="hero"><svg width="260" height="80" viewBox="0 0 260 80"><polyline points="0,40 60,40 75,10 95,70 110,40 260,40" fill="none" stroke="#5b8bd6" stroke-width="3"/></svg>
<h1>Hệ thống AI phân tích ảnh siêu âm vú</h1><p>Không chỉ dự đoán – Kiểm chứng trước khi tin tưởng</p></div>"""

STATUS_INFO = [(SP.STATUS_NONE, 'Chưa thấy dấu hiệu nguy cơ sai theo ngưỡng đã khóa (không phải xác nhận đúng)', '#2e9d57'),
               (SP.STATUS_REVIEW, 'Có dấu hiệu bất định, nên xem xét lại', '#f0a020'),
               (SP.STATUS_HIGH, 'Nguy cơ mô hình dự đoán sai cao, cần thận trọng', '#d63a3a'),
               (SP.STATUS_OOS, 'Ảnh khác biệt so với dữ liệu đã kiểm định', '#7a4bd1')]


def gauge(risk, color, level, na=False, untrusted=False):
    c = 2 * np.pi * 52
    if untrusted:
        dd = c * float(np.clip(risk, 0, 1))
        return (f'<div style="text-align:center"><svg width="170" height="170" viewBox="0 0 140 140"><circle cx="70" cy="70" r="52" fill="none" stroke="#e3e7ee" stroke-width="14"/>'
                f'<circle cx="70" cy="70" r="52" fill="none" stroke="#aab4c3" stroke-width="14" stroke-linecap="round" stroke-dasharray="{dd:.1f} {c:.1f}" transform="rotate(-90 70 70)"/>'
                f'<text x="70" y="66" text-anchor="middle" font-size="26" font-weight="700" fill="#7a8699">{risk:.2f}</text>'
                '<text x="70" y="84" text-anchor="middle" font-size="9.5" fill="#a35d00">giá trị nội bộ,</text><text x="70" y="96" text-anchor="middle" font-size="9.5" fill="#a35d00">KHÔNG đáng tin (ngoài phạm vi)</text></svg></div>')
    if na:
        return ('<div style="text-align:center"><svg width="170" height="170" viewBox="0 0 140 140"><circle cx="70" cy="70" r="52" fill="none" stroke="#e3e7ee" stroke-width="14"/>'
                '<text x="70" y="68" text-anchor="middle" font-size="30" font-weight="700" fill="#8a97aa">—</text>'
                '<text x="70" y="88" text-anchor="middle" font-size="10.5" fill="#667">chưa đủ cơ sở đánh giá</text></svg></div>')
    d = c * float(np.clip(risk, 0, 1))
    return (f'<div style="text-align:center"><svg width="170" height="170" viewBox="0 0 140 140"><circle cx="70" cy="70" r="52" fill="none" stroke="#e9eef5" stroke-width="14"/>'
            f'<circle cx="70" cy="70" r="52" fill="none" stroke="{color}" stroke-width="14" stroke-linecap="round" stroke-dasharray="{d:.1f} {c:.1f}" transform="rotate(-90 70 70)"/>'
            f'<text x="70" y="68" text-anchor="middle" font-size="28" font-weight="700" fill="#17325c">{risk:.2f}</text>'
            f'<text x="70" y="88" text-anchor="middle" font-size="11" fill="#556">nguy cơ ({level})</text></svg></div>')


def evidence_in_lesion(ev, mask):
    if ev is None or mask is None or not np.asarray(mask).any():
        return None
    e = np.squeeze(np.asarray(ev, np.float32)); e = cv2.resize(e, (256, 256)); e = np.clip(e, 0, None)
    m = cv2.resize((np.asarray(mask) > 0).astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    return float(e[m].sum() / (e.sum() + 1e-12))


def risk_level(risk, policy):
    return 'thấp' if risk < policy['t_review'] else ('trung bình' if risk < policy['t_high'] else 'cao')


def cf_example(out):
    """Ảnh phản thực minh họa: làm mờ vùng tổn thương dự đoán bằng đúng phép 'blur' của bộ kiểm chứng. Trả (ảnh, dp, dz, flip) hoặc None."""
    from src import counterfactual_verifier as CF
    ex = out['extra']; m = ex.get('mask')
    if m is None or not np.asarray(m).any():
        return None
    img2 = CF.apply_op(out['image'], np.asarray(m) > 0, 'blur', np.random.default_rng(0))
    r = pd.DataFrame(ex.get('cf_records') or [])
    if len(r):
        s = r[(r.group == 'region') & (r.region == 'lesion') & (r.op == 'blur')]
        if len(s):
            return img2, float(s.dp.iloc[0]), float(s.dz.iloc[0]), bool(s.flip.iloc[0])
    return img2, None, None, None


def pdf_report(out, policy):
    import io, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ex = out['extra']; ev = evidence_in_lesion(ex.get('evidence'), ex.get('mask')); mal = out['label'] == 'malignant'
    fig = plt.figure(figsize=(8.27, 11.69)); fig.suptitle('BreastVision-XAI V4 (BUS-VERIFY) - Báo cáo phân tích', fontsize=15, fontweight='bold', y=0.97)
    for k, (im, t) in enumerate([(out['image'], 'Ảnh đầu vào'), (UI.overlay_mask(out['image'], ex.get('mask')), 'Vùng tổn thương'), (UI.overlay_evidence(out['image'], ex.get('evidence')), 'Bản đồ bằng chứng')]):
        ax = fig.add_axes([0.05 + k * 0.31, 0.62, 0.29, 0.25]); ax.imshow(im); ax.set_title(t, fontsize=10); ax.axis('off')
    ref = bool(out.get('reference_mode'))
    lines = [f"{'KẾT QUẢ THAM KHẢO' if ref else 'Dự đoán của mô hình'}: {'ÁC TÍNH' if mal else 'LÀNH TÍNH'} (xác suất ác tính {out['p_malignant']*100:.1f}%; ngưỡng quyết định đã khóa {out['threshold']:.3f})",
             ('Điểm nguy cơ dự đoán sai: không đánh giá (đầu vào ngoài phạm vi đã kiểm định, chưa đủ cơ sở đánh giá độ tin cậy)' if ref else f"Điểm nguy cơ mô hình dự đoán SAI: {out['risk']:.3f} ({risk_level(out['risk'], policy)})"), f"Trạng thái cảnh báo: {out['status']}",
             f"Ngưỡng đã khóa: xem xét lại >= {policy['t_review']:.3f}; nguy cơ cao >= {policy['t_high']:.3f}",
             f"Tỉ lệ bằng chứng nằm trong vùng phân vùng: {ev*100:.1f}%" if ev is not None else 'Không có mặt nạ phân vùng.',
             f"Thời gian suy luận trên CPU: {out['inference_seconds']:.1f} giây", '',
             'Lưu ý: xác suất ác tính và điểm nguy cơ sai là hai đại lượng khác nhau.', 'Công cụ nghiên cứu, không dùng để chẩn đoán, không thay thế bác sĩ.']
    fig.text(0.06, 0.56, '\n'.join(lines), va='top', fontsize=10.5, linespacing=1.9)
    b = io.BytesIO(); fig.savefig(b, format='pdf'); plt.close(fig); return b.getvalue()



H1, H2 = 760, 470

GUIDE = ("**Hướng dẫn:** chỉ tải **một** ảnh siêu âm vú B-mode (một khung hình). Không tải ảnh ghép nhiều khung, ảnh Doppler/đàn hồi (nhiều màu), "
         "ảnh chụp màn hình/điện thoại hoặc ảnh quá nhỏ. Ảnh ngoài phạm vi chỉ cho **kết quả tham khảo**.")


def crop_valid(img, valid, pad=2):
    """Cắt bỏ viền đen do căn vuông (letterbox) để ảnh hiển thị đúng khung ảnh gốc."""
    v = np.asarray(valid) if valid is not None else None
    if v is None or not v.any():
        return img
    ys, xs = np.where(v); y0, y1 = max(ys.min() - pad, 0), min(ys.max() + 1 + pad, img.shape[0]); x0, x1 = max(xs.min() - pad, 0), min(xs.max() + 1 + pad, img.shape[1])
    return img[y0:y1, x0:x1]


def bar(nm, v, col, thr=None):
    tick = f'<i style="position:absolute;left:{thr*100:.1f}%;top:-3px;width:2px;height:16px;background:#c0392b"></i>' if thr is not None else ''
    return f'{nm}: **{v:.2f}** ({v*100:.1f}%)<div class="bar" style="position:relative"><i style="width:{v*100:.1f}%;background:{col}"></i>{tick}</div>'


def page(out_getter, policy, input_slot, version=''):
    """Dựng cả trang. input_slot(container) vẽ thẻ 'Ảnh siêu âm đầu vào'. out_getter() trả kết quả phân tích hoặc None."""
    st.markdown(CSS, unsafe_allow_html=True); st.markdown(TOPBAR, unsafe_allow_html=True)
    st.markdown('<div id="phan-tich"></div>', unsafe_allow_html=True)
    banner = st.container()
    cA, cB, cC = st.columns([1, 1.5, 1.05])
    with cA:
        box = st.container(border=True, height=H1); box.markdown('<div class="ct">Ảnh siêu âm đầu vào</div>', unsafe_allow_html=True); input_slot(box)
        box.info(GUIDE)
    out = out_getter()
    if out is not None and out.get('standardized'):
        banner.warning('**Ảnh đã được chuẩn hóa trước khi phân tích** (chuyển xám và cắt viền đen). Đây là bước tiền xử lý NGOÀI quy trình đã kiểm định; kết quả chưa được kiểm chứng trên ảnh ngoài và phải nêu rõ trong báo cáo.')
    if out is None:
        with cB:
            with st.container(border=True, height=H1):
                st.markdown('<div class="ct">Kết quả phân tích AI</div><div class="ph">Tải một ảnh siêu âm đơn và bấm “Phân tích ngay” để xem kết quả.</div>', unsafe_allow_html=True)
        with cC:
            with st.container(border=True, height=H1):
                st.markdown('<div class="ct">Nguy cơ dự đoán sai</div><div class="ph">Chưa có kết quả.</div>', unsafe_allow_html=True)
        return
    img, ex = out['image'], out['extra']; mal = out['label'] == 'malignant'; p = out['p_malignant']; thr = out['threshold']
    status = out['status']; risk = out['risk']; ref = bool(out.get('reference_mode')); valid = ex.get('valid')
    level = risk_level(risk, policy); color = next(c for s_, _, c in STATUS_INFO if s_ == status)
    ev_share = evidence_in_lesion(ex.get('evidence'), ex.get('mask'))
    no_mask = not np.asarray(ex.get('mask', 0)).any()
    reasons = '; '.join(UI.OOS_VI.get(r, r) for r in out.get('oos_reasons', []))
    with cB:
        with st.container(border=True, height=H1):
            st.markdown('<div class="ct">Kết quả phân tích AI' + (' <span style="color:#b26a00;font-size:.85rem">(chế độ tham khảo)</span>' if ref else '') + '</div>', unsafe_allow_html=True)
            if ref:
                st.warning('**Đầu vào ngoài phạm vi đã kiểm định.** Chưa đủ cơ sở đánh giá độ tin cậy; kết quả phân loại dưới đây chỉ mang tính tham khảo.' + (f' Lý do: {reasons}.' if reasons else ''))
            k1, k2 = st.columns(2)
            with k1:
                st.markdown('**Kết quả tham khảo**' if ref else '**Phân loại tổn thương**')
                cls = 'ref' if ref else ('m' if mal else 'b')
                st.markdown(f'<span class="pill {cls}">{"Ác tính" if mal else "Lành tính"}</span> <small>{"(tham khảo)" if ref else "(dự đoán chính)"}</small>', unsafe_allow_html=True)
                st.markdown('**Xác suất mô hình tính được**')
                st.markdown(bar('Lành tính', 1 - p, '#2f6fd0'), unsafe_allow_html=True)
                st.markdown(bar('Ác tính', p, '#19b5b0', thr), unsafe_allow_html=True)
                st.caption(f"Vạch đỏ: ngưỡng quyết định đã khóa {thr:.3f}. Dự đoán ác tính khi xác suất ác tính ≥ {thr:.3f}. Xác suất đã hiệu chuẩn nhiệt độ (T = {out['temperature']:.2f}), không bị chỉnh thêm.")
                if ref:
                    st.info('**Kết luận:** chỉ để tham khảo; chưa đủ cơ sở đánh giá độ tin cậy của kết quả này.')
                else:
                    st.info(f"**Kết luận:** mô hình dự đoán {'ác tính' if mal else 'lành tính'}; nguy cơ mô hình dự đoán sai ở mức {level} ({risk:.2f}). Hai đại lượng này khác nhau.")
            with k2:
                st.markdown('**Kết quả phân vùng tổn thương**')
                st.image(crop_valid(UI.overlay_mask(img, ex.get('mask')), valid), width='stretch')
                if no_mask:
                    st.warning('Mô hình không phân vùng được tổn thương trên ảnh này.')
                else:
                    st.caption('Vùng tô: tổn thương do mô hình phân vùng.')
    with cC:
        with st.container(border=True, height=H1):
            st.markdown('<div id="do-tin-cay"></div><div class="ct">Nguy cơ dự đoán sai</div>', unsafe_allow_html=True)
            research = bool(st.session_state.get('research', False))
            st.markdown(gauge(risk, color, level, na=ref and not research, untrusted=ref and research), unsafe_allow_html=True)
            st.markdown(''.join(f'<div class="st {"on" if st_==status else ""}"><span style="color:{c}">●</span><div><b>{st_}</b><small>{d}</small></div></div>' for st_, d, c in STATUS_INFO), unsafe_allow_html=True)
            if ref and research:
                st.caption('Chế độ đánh giá ngoài (nghiên cứu): điểm hiển thị để phục vụ thống kê, KHÔNG dùng để kết luận độ tin cậy vì ảnh ngoài phạm vi đã kiểm định.')
            elif ref:
                st.caption('Ảnh ngoài phạm vi: không dùng điểm nguy cơ để kết luận độ tin cậy.')
            st.caption(f"Ngưỡng đã khóa: xem xét lại ≥ {policy['t_review']:.3f}; nguy cơ cao ≥ {policy['t_high']:.3f}.")
            gi = out.get('gate')
            if ref and gi:
                with st.expander('Vì sao ảnh bị coi là ngoài phạm vi?'):
                    st.markdown(f"Khoảng cách thống kê của ảnh: **{gi['score']:.2f}** (ngưỡng đã khóa **{gi['threshold']:.2f}**, phân vị {gi['quantile']*100:.1f}% của ảnh phát triển).")
                    gt = pd.DataFrame({'Chỉ số ảnh': gi['names'], 'Ảnh này': gi['values'], 'TB ảnh phát triển': gi['mean'], 'Lệch (độ lệch chuẩn)': gi['z']})
                    st.dataframe(gt.style.format({'Ảnh này': '{:.3f}', 'TB ảnh phát triển': '{:.3f}', 'Lệch (độ lệch chuẩn)': '{:+.1f}'}), hide_index=True, width='stretch')
                    st.caption('Cổng này chỉ so thống kê thô của ảnh (độ sáng, độ nét, viền đen, màu) với ảnh phát triển (BUS-BRA gần như thuần xám). Ảnh chụp từ video máy siêu âm thường có nhiễu màu hoặc dấu đo màu và viền đen, nên lệch dù vẫn là ảnh vú hợp lệ. Độ lệch hiển thị tối đa ±99.')

    c1, c2, c3, c4 = st.columns([1, 1.35, 1.1, 1])
    with c1:
        with st.container(border=True, height=H2):
            st.markdown('<div class="ct">Bản đồ bằng chứng</div>', unsafe_allow_html=True)
            st.image(crop_valid(UI.overlay_evidence(img, ex.get('evidence')), valid), width='stretch')
            st.metric('Bằng chứng nằm trong vùng phân vùng', f'{ev_share*100:.1f}%' if ev_share is not None else 'không có')
    ex_cf = cf_example(out)
    with c2:
        with st.container(border=True, height=H2):
            st.markdown('<div class="ct">Kiểm chứng phản thực</div>', unsafe_allow_html=True)
            if ex_cf is None:
                st.warning('Không thực hiện được kiểm chứng phản thực (không có mặt nạ hợp lệ).')
            else:
                a, b = st.columns(2)
                a.image(crop_valid(img, valid), caption=f"Ảnh gốc ({'ác tính' if mal else 'lành tính'}{', tham khảo' if ref else ''})", width='stretch')
                b.image(crop_valid(ex_cf[0], valid), caption='Ảnh phản thực (làm mờ tổn thương)', width='stretch')
                if ex_cf[1] is not None:
                    st.markdown(f"Đảo nhãn: **{'Có' if ex_cf[3] else 'Không'}** · Δ xác suất: **{ex_cf[1]:+.3f}** · Δ logit: **{ex_cf[2]:+.3f}**")
            tab = UI.cf_region_table(ex.get('cf_records'))
            if not tab.empty:
                with st.expander('Chi tiết ba vùng và vùng đối chứng'):
                    st.dataframe(tab.style.format({'Độ nhạy |Δlogit|': '{:.3f}', 'Tỉ lệ đổi nhãn': '{:.0%}'}), hide_index=True, width='stretch')
                    st.caption('So tác động can thiệp vùng thật với vùng đối chứng; chưa phải bằng chứng nhân quả.')
    with c3:
        with st.container(border=True, height=H2):
            st.markdown('<div class="ct">Độ ổn định</div>', unsafe_allow_html=True)
            vp = np.asarray(ex.get('view_probs'))
            if vp.ndim == 2 and vp.shape[1] == 2:
                df = pd.DataFrame({'Lành tính': vp[:, 0], 'Ác tính': vp[:, 1]}, index=range(1, len(vp) + 1)); df.index.name = 'Góc nhìn (TTA)'
                st.line_chart(df, height=200, y_label='Xác suất')
                st.caption(f'Ác tính: TB {vp[:,1].mean():.2f} ± {vp[:,1].std():.2f} qua {len(vp)} góc nhìn.')
            stab = out['row'].get('prediction_stability')
            if stab is not None and np.isfinite(stab):
                st.metric('Độ ổn định dự đoán', f'{float(stab):.2f}')
    with c4:
        with st.container(border=True, height=H2):
            st.markdown('<div id="bao-cao"></div><div class="ct">Báo cáo kết quả</div>', unsafe_allow_html=True)
            if ref:
                lines = (f"✔ Kết quả **tham khảo**: {'ác tính' if mal else 'lành tính'} (xác suất ác tính {p*100:.1f}%)  \n"
                         f"✔ Trạng thái: **{status}**  \n✔ Độ tin cậy: **chưa đủ cơ sở đánh giá**  \n")
            else:
                lines = (f"✔ Dự đoán: **{'ác tính' if mal else 'lành tính'}** (xác suất ác tính {p*100:.1f}%)  \n✔ Nguy cơ dự đoán sai: **{risk:.2f}** ({level})  \n✔ Trạng thái: **{status}**  \n")
            lines += (f"✔ Bằng chứng trong vùng phân vùng: **{ev_share*100:.1f}%**  \n" if ev_share is not None else '')
            lines += (f"✔ Kiểm chứng phản thực: **{'có đảo nhãn' if ex_cf[3] else 'không đảo nhãn'}**" if ex_cf and ex_cf[3] is not None else '')
            st.markdown(lines)
            st.download_button('Xuất báo cáo (PDF)', pdf_report(out, policy), file_name='bao_cao_BUS-VERIFY.pdf', mime='application/pdf', type='primary', width='stretch')
            st.caption(f"CPU: {out['inference_seconds']:.1f} giây. {version}")

    st.markdown('<div id="phuong-phap"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="flow"><div class="f1"><b>1. Nhận diện</b><br>Phân loại và phân vùng tổn thương trên ảnh siêu âm.</div>'
                    '<div class="f2"><b>2. Kiểm chứng</b><br>Can thiệp phản thực trên tổn thương, vùng quanh, vùng nền và so với vùng đối chứng.</div>'
                    '<div class="f3"><b>3. Cảnh báo</b><br>Ước lượng nguy cơ mô hình dự đoán sai và đưa ra trạng thái cảnh báo.</div></div>', unsafe_allow_html=True)
