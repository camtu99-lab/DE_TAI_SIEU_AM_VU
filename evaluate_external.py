"""Đánh giá NGOÀI (external validation) trên một thư mục ảnh có nhãn. Chạy MỌI ảnh qua mô hình (kể cả ảnh bị gắn cờ ngoài phạm vi) và báo cáo
độ chính xác, độ nhạy, độ đặc hiệu, AUROC, cùng tỉ lệ lỗi theo từng trạng thái cảnh báo. KHÔNG đổi nhiệt độ/ngưỡng đã khóa; KHÔNG loại ảnh theo kết quả dự đoán.
Chạy:  python evaluate_external.py <thu_muc_anh> <nhan.csv> [ket_qua.csv] [--standardize]
--standardize: chạy THÊM một lượt sau chuẩn hóa (chuyển xám + cắt viền đen) và báo cáo cả hai lượt cạnh nhau; lượt chuẩn hóa nằm ngoài quy trình đã kiểm định, phải nêu rõ trong báo cáo.
nhan.csv: cột `filename,label` (label: 0/1 hoặc benign/malignant hoặc lành tính/ác tính). Cần torch và thư mục deploy/."""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import pipeline as PL, selective_prediction as SP, consistency as CS, preprocessing as PP

LAB = {'0': 0, '1': 1, 'benign': 0, 'malignant': 1, 'lành tính': 0, 'ác tính': 1, 'b': 0, 'm': 1, 'lanh tinh': 0, 'ac tinh': 1}


def parse_label(v):
    k = str(v).strip().lower()
    if k not in LAB:
        raise ValueError(f'nhãn không hiểu được: {v!r}')
    return LAB[k]


def metrics(d):
    y = d.y.values; pr = d.pred.values; n = len(d)
    tp = int(((y == 1) & (pr == 1)).sum()); tn = int(((y == 0) & (pr == 0)).sum()); fp = int(((y == 0) & (pr == 1)).sum()); fn = int(((y == 1) & (pr == 0)).sum())
    out = dict(n=n, accuracy=(tp + tn) / n if n else np.nan, sensitivity=tp / (tp + fn) if tp + fn else np.nan, specificity=tn / (tn + fp) if tn + fp else np.nan, tp=tp, tn=tn, fp=fp, fn=fn)
    try:
        from sklearn.metrics import roc_auc_score
        out['auroc'] = float(roc_auc_score(y, d.p_mal)) if len(set(y)) == 2 else np.nan
    except Exception:
        out['auroc'] = np.nan
    return out


def run(files, labels, analyze_fn, policy, standardize=False):
    rows = []
    for f, y in zip(files, labels):
        try:
            from PIL import Image
            rgb = np.array(Image.open(f).convert('RGB'))
            if standardize:
                from src import input_check as _IC
                rgb = _IC.standardize_external(rgb)
            o = analyze_fn(rgb)
            errs = CS.check_output(o, policy)
            rows.append(dict(file=os.path.basename(f), y=y, p_mal=o['p_malignant'], pred=int(o['label'] == 'malignant'), risk=o['risk'], status=o['status'],
                             oos_reasons=';'.join(o.get('oos_reasons', [])), gate_score=(o.get('gate') or {}).get('score', np.nan), gate_thr=(o.get('gate') or {}).get('threshold', np.nan), inconsistent=';'.join(errs)))
        except PP.InvalidImageError as e:
            rows.append(dict(file=os.path.basename(f), y=y, p_mal=np.nan, pred=-1, risk=np.nan, status='KHÔNG PHÂN TÍCH ĐƯỢC', oos_reasons=str(e), inconsistent=''))
    d = pd.DataFrame(rows); d['wrong'] = ((d.pred != d.y) & (d.pred >= 0)).astype(int)
    ok = d[d.pred >= 0]
    rep = dict(tat_ca_anh_phan_tich_duoc=metrics(ok), n_khong_phan_tich_duoc=int((d.pred < 0).sum()),
               chi_anh_trong_pham_vi=metrics(ok[ok.status != SP.STATUS_OOS]) if (ok.status != SP.STATUS_OOS).any() else None)
    by = ok.groupby('status').agg(n=('y', 'size'), sai=('wrong', 'sum')).assign(ti_le_loi=lambda x: x.sai / x.n)
    by['am_tinh_gia'] = ok[(ok.y == 1) & (ok.pred == 0)].groupby('status').size().reindex(by.index).fillna(0).astype(int)
    return d, rep, by


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    args = [x for x in sys.argv[1:] if not x.startswith('--')]; std = '--standardize' in sys.argv
    folder, labcsv = args[0], args[1]; outcsv = args[2] if len(args) > 2 else 'ket_qua_danh_gia_ngoai.csv'
    import torch
    from src import inference as INF
    here = os.path.dirname(os.path.abspath(__file__)); bundle = PL.Bundle(os.path.join(here, 'deploy'))
    pred = INF.load_predictor(os.path.join(here, 'deploy', bundle.cfg.get('checkpoint', 'model.pt')), torch.device('cpu'))
    L = pd.read_csv(labcsv); files = [os.path.join(folder, f) for f in L.filename]; labels = [parse_label(v) for v in L.label]
    for tag, flag in ([('GỐC (quy trình đã kiểm định)', False)] + ([('SAU CHUẨN HÓA (ngoài quy trình đã kiểm định)', True)] if std else [])):
        d, rep, by = run(files, labels, lambda rgb: PL.analyze_array(rgb, pred, bundle, with_cf=True), bundle.policy, standardize=flag)
        d.to_csv(outcsv.replace('.csv', '_chuanhoa.csv') if flag else outcsv, index=False)
        print('\n=====', tag); print(json.dumps(rep, ensure_ascii=False, indent=1, default=float)); print(by.to_string())
    if d.inconsistent.str.len().gt(0).any(): print('CẢNH BÁO: có kết quả không nhất quán, xem cột inconsistent')
