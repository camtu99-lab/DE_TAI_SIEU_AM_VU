"""Đo tỉ lệ gắn cờ của bộ kiểm tra đầu vào trên một THƯ MỤC ảnh hợp lệ (ví dụ ảnh BUS-BRA/BUSI).
Chạy: python evaluate_input_check.py duong_dan_thu_muc_anh
Kỳ vọng: gần như 0% ảnh bị gắn cờ ghép khung/màu/kích thước. Nếu tỉ lệ cao, KHÔNG dùng bộ kiểm tra khi chưa chỉnh ngưỡng trong src/input_check.py."""
import sys, os, glob, collections, numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import input_check as IC
d = sys.argv[1]; files = [f for e in ('png', 'jpg', 'jpeg', 'bmp') for f in glob.glob(os.path.join(d, '**', f'*.{e}'), recursive=True)]
cnt = collections.Counter(); flagged = []
for f in files:
    try: c = IC.check_image(np.array(Image.open(f).convert('RGB')))
    except Exception: c = dict(invalid=['corrupt'], oos=[])
    rs = c['invalid'] + c['oos']; cnt.update(rs)
    if rs: flagged.append((f, rs))
print(f'{len(files)} ảnh; bị gắn cờ: {len(flagged)} ({100*len(flagged)/max(len(files),1):.1f}%)'); print(dict(cnt))
for f, r in flagged[:30]: print(f, r)
