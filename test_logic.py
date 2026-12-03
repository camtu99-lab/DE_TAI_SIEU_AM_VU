"""Kiểm thử logic phân loại - hiệu chuẩn - cảnh báo - kiểm tra đầu vào. Dùng bộ dự đoán GIẢ có logit xác định (chỉ để kiểm thử logic, KHÔNG phải mô hình thật).
Chạy: python test_logic.py  (cần deploy/ và ảnh thử trong test_data/ hoặc tạo bằng make_test_images.py)"""
import sys, os, warnings, json, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import pipeline as PL, selective_prediction as SP, consistency as CS, input_check as IC, uncertainty as UN, preprocessing as PP
B = PL.Bundle(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'deploy')); cfg = B.cfg; pol = B.policy
T, THR = cfg['temperature'], cfg['threshold']; fails = []
def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name); (None if cond else fails.append(name))

def fake(images):
    images = np.asarray(images); B_ = len(images); g = images.reshape(B_, -1).mean(1)
    z = (g - 70) / 12.0 + np.array([np.sin(float(x)) for x in g])       # logit lớp ác tính - lành tính, phụ thuộc ảnh
    logits = np.stack([-z / 2, z / 2], 1)
    yy, xx = np.mgrid[:256, :256]; seg = np.exp(-(((yy - 128) ** 2 + (xx - 128) ** 2) / (2 * 40 ** 2))).astype(np.float32)
    ev = np.exp(-(((yy - 120) ** 2 + (xx - 130) ** 2) / (2 * 30 ** 2))).astype(np.float32); ev /= ev.sum()
    return dict(logits=logits, seg_prob=np.stack([seg] * B_), evidence=np.stack([ev] * B_))

# 1. nhiệt độ và ngưỡng khóa
ok('T và ngưỡng đúng giá trị khóa của thực nghiệm', abs(T - 4.7934174903266475) < 1e-12 and abs(THR - 0.45263280407647427) < 1e-12)
rng = np.random.default_rng(0)
base = (rng.random((300, 420, 3)) * 200 + 20).astype(np.uint8)
import cv2; base = cv2.GaussianBlur(base, (0, 0), 1.5)
o = PL.analyze_array(base, fake, B)
lg = fake(o['image'][None])['logits'][0]; P = UN.softmax(lg[None], T)[0]
ok('xác suất hiển thị = softmax(logit, T khóa) đúng nguyên giá trị (không ép 80/20)', abs(o['p_malignant'] - P[1]) < 1e-9)
ok('nhãn = (p >= ngưỡng khóa)', o['label'] == ('malignant' if P[1] >= THR else 'benign'))
# xác suất không bị làm tròn/ép: phải đa dạng
ps = []
for s in range(40):
    im = (np.random.default_rng(s).random((300, 420, 3)) * (120 + 3 * s) + 20).astype(np.uint8); im = cv2.GaussianBlur(im, (0, 0), 1.5)
    try: ps.append(PL.analyze_array(im, fake, B)['p_malignant'])
    except Exception: pass
ok(f'xác suất đa dạng, không bị ép về giá trị cố định (n={len(ps)}, {len(set(np.round(ps,6)))} giá trị khác nhau)', len(set(np.round(ps, 6))) > 10 and 0 < min(ps) and max(ps) < 1)

# 2. thứ tự ưu tiên trạng thái
tr, th = pol['t_review'], pol['t_high']; good = True
for r in np.linspace(0, 1, 1001):
    if SP.decide_status(r, tr, th, in_scope=False) != SP.STATUS_OOS: good = False
    exp = SP.STATUS_HIGH if r >= th else SP.STATUS_REVIEW if r >= tr else SP.STATUS_NONE
    if SP.decide_status(r, tr, th, in_scope=True) != exp: good = False
ok('ưu tiên: ngoài phạm vi > nguy cơ cao > xem xét lại > không cảnh báo (1001 mức nguy cơ)', good)
ok('t_review <= t_high và đúng giá trị khóa', tr <= th and abs(tr - 0.2920353982300885) < 1e-12 and abs(th - 0.3448275862068966) < 1e-12)

# 3. kết quả đã công bố không đổi
O = os.environ.get('PUBLISHED', '')
if O and os.path.isdir(O):
    allok = True
    for fn in ('v4_predictions_dev_oof.csv', 'v4_predictions_busbra_test.csv', 'v4_predictions_busi.csv'):
        d = pd.read_csv(os.path.join(O, fn)); nz = d[d.status != SP.STATUS_OOS]
        rec = [SP.decide_status(r, tr, th, True) for r in nz.risk]
        allok &= bool((np.array(rec) == nz.status.values).all()) and bool(((d.p_mal >= THR).astype(int) == d.pred).all())
    ok('nhãn và trạng thái trong 3 tệp dự đoán đã công bố khớp 100% với ngưỡng khóa', allok)

# 4. kiểm tra đầu vào qua pipeline
import make_test_images as M
real = M.real_cases(); T_ = M.make(real)
for k in ('multi_vertical', 'multi_vertical_dark_line', 'multi_horizontal', 'color_photo', 'doppler_like'):
    r = PL.analyze_array(T_[k], fake, B)
    ok(f'{k}: trạng thái = Đầu vào ngoài phạm vi, chế độ tham khảo, có lý do', r['status'] == SP.STATUS_OOS and r['reference_mode'] and len(r['oos_reasons']) > 0 and not CS.check_output(r, pol))
for k in ('tiny', 'blank', 'black', 'corrupt_none', 'corrupt_nan'):
    try: PL.analyze_array(T_[k], fake, B); ok(f'{k}: phải bị từ chối', False)
    except PP.InvalidImageError: ok(f'{k}: bị từ chối, không chạy mô hình', True)
fp = [IC.check_image(r)['oos'] + IC.check_image(r)['invalid'] for r in real]
ok(f'ảnh siêu âm THẬT ({len(real)} ảnh) không bị gắn cờ ghép khung/màu/kích thước', all(len(x) == 0 for x in fp))

# 4b. chuẩn hóa ngoài: tính chất cơ bản (không làm hỏng ảnh)
for k in ('multi_vertical', 'blank', 'black', 'tiny', 'color_photo'):
    st_ = IC.standardize_external(T_[k]); ok(f'standardize_external({k}): uint8, 3 kênh, không rỗng', st_.dtype == np.uint8 and st_.ndim == 3 and st_.shape[2] == 3 and st_.size > 0)
# 4c. ảnh ngoài thật (không đóng gói trong repo vì có tên cơ sở y tế): đặt EXTERNAL_DIR=<thư mục chứa 4 ảnh>
ED = os.environ.get('EXTERNAL_DIR', '')
if ED and os.path.isdir(ED):
    from PIL import Image
    two = ['201807-08-09_json_0.png', '201810-11-12_json_86.png']; one = ['201901-02-03_json_5.png', '201810-11-12_json_72.png']
    for n in two:
        c = IC.check_image(np.array(Image.open(os.path.join(ED, n)).convert('RGB'))); ok(f'ảnh hai khung thật {n}: bị phát hiện ghép khung', 'multi_panel_vertical' in c['oos'])
    for n in one:
        c = IC.check_image(np.array(Image.open(os.path.join(ED, n)).convert('RGB'))); ok(f'ảnh đơn thật {n}: không bị gắn cờ ghép khung', 'multi_panel_vertical' not in c['oos'])
    for n in one + two:
        a = np.array(Image.open(os.path.join(ED, n)).convert('RGB')); o = PL.analyze_array(IC.standardize_external(a), fake, B)
        ok(f'{n} sau chuẩn hóa: cổng thống kê không còn gắn cờ', 'image_statistics_out_of_range' not in o['oos_reasons'])

# 5. nhất quán: phát hiện chỉnh sửa trái phép + fuzz
good_out = PL.analyze_array(base, fake, B)
import copy
t1 = copy.deepcopy(good_out); t1['label'] = 'benign' if good_out['label'] == 'malignant' else 'malignant'
t2 = copy.deepcopy(good_out); t2['status'] = SP.STATUS_NONE if good_out['status'] != SP.STATUS_NONE else SP.STATUS_HIGH
t3 = copy.deepcopy(good_out); t3['p_malignant'] = 1.2
t4 = copy.deepcopy(good_out); t4['reference_mode'] = not good_out['reference_mode']
ok('phát hiện nhãn sai', bool(CS.check_output(t1, pol))); ok('phát hiện trạng thái sai', bool(CS.check_output(t2, pol)))
ok('phát hiện xác suất ngoài [0,1]', bool(CS.check_output(t3, pol))); ok('phát hiện chế độ tham khảo sai', bool(CS.check_output(t4, pol)))
bad = 0; n = 0; stat = {}
for s in range(150):
    r = np.random.default_rng(1000 + s); im = (r.random((int(r.integers(120, 500)), int(r.integers(120, 600)), 3)) * float(r.integers(120, 220)) + 10).astype(np.uint8); im = cv2.GaussianBlur(im, (0, 0), 1.5)
    if s % 5 == 0: im = np.concatenate([im, np.zeros((im.shape[0], 3, 3), np.uint8), im], 1)
    try: o = PL.analyze_array(im, fake, B)
    except PP.InvalidImageError: continue
    n += 1; bad += bool(CS.check_output(o, pol)); stat[o['status']] = stat.get(o['status'], 0) + 1
ok(f'fuzz {n} ảnh ngẫu nhiên: không có kết quả không nhất quán; phân bố trạng thái {stat}', bad == 0 and n >= 50)
# 6. ảnh siêu âm thật (biến thể độ sáng/cắt) đi qua toàn pipeline + lưới tổ hợp (p, risk, oos)
stat2 = {}; bad2 = 0
for i, r in enumerate(real):
    for sc in (0.8, 1.0, 1.2):
        im = np.clip(r.astype(np.float32) * sc, 0, 255).astype(np.uint8)
        o = PL.analyze_array(im, fake, B); stat2[o['status']] = stat2.get(o['status'], 0) + 1; bad2 += bool(CS.check_output(o, pol))
ok(f'27 biến thể ảnh siêu âm thật: nhất quán; phân bố trạng thái {stat2}', bad2 == 0)
grid_bad = 0; grid_n = 0
for p in np.linspace(0, 1, 21):
    for r in np.linspace(0, 1, 21):
        for oos in (False, True):
            st_ = SP.decide_status(r, tr, th, in_scope=not oos)
            o = dict(p_malignant=p, threshold=THR, label='malignant' if p >= THR else 'benign', risk=r, status=st_, oos_reasons=['x'] if oos else [], reference_mode=oos, row=dict(p_mal=p, pred=int(p >= THR)))
            grid_n += 1; grid_bad += bool(CS.check_output(o, pol))
ok(f'lưới {grid_n} tổ hợp (xác suất x nguy cơ x ngoài phạm vi): đều nhất quán', grid_bad == 0)
print('\nTỔNG:', 'TẤT CẢ ĐẠT' if not fails else f'CÓ LỖI: {fails}'); sys.exit(1 if fails else 0)
