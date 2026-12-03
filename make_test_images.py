"""Tạo bộ ảnh kiểm thử: (a) ảnh siêu âm THẬT cắt từ hình ca của kết quả thực nghiệm, (b) ảnh giả lập các tình huống lỗi từ chính các ảnh thật đó."""
import numpy as np, cv2, os
from PIL import Image
def real_cases():
    im=np.array(Image.open(''+os.path.join(os.path.dirname(os.path.abspath(__file__)),'test_data','fig7_gradcam_cases.png')+'').convert('RGB')); H,W=im.shape[:2]
    # 5 cột x 9 hàng; cột 5 = ảnh gốc dự đoán (không phủ bản đồ)
    out=[]; rows=9; rh=H/rows; cw=W/5
    for r in range(rows):
        y0=int(r*rh+0.075*rh); y1=int((r+1)*rh-0.012*rh); x0=int(4*cw+0.02*cw); x1=int(5*cw-0.02*cw)
        out.append(im[y0:y1,x0:x1])
    return out
def make(real):
    T={}
    r=real[0]; r2=real[2]
    h=min(r.shape[0],r2.shape[0]); 
    T['multi_vertical']=np.concatenate([cv2.resize(r,(300,300)),np.full((300,4,3),255,np.uint8),cv2.resize(r2,(300,300))],1)
    T['multi_vertical_dark_line']=np.concatenate([cv2.resize(r,(300,300)),np.zeros((300,3,3),np.uint8),cv2.resize(r2,(300,300))],1)
    T['multi_horizontal']=np.concatenate([cv2.resize(r,(300,300)),np.full((4,300,3),255,np.uint8),cv2.resize(r2,(300,300))],0)
    rng=np.random.default_rng(0)
    T['color_photo']=(rng.random((300,400,3))*255).astype(np.uint8)
    col=cv2.resize(real[1],(300,300)).copy(); col[60:240,60:240,0]=np.clip(col[60:240,60:240,0].astype(int)+120,0,255); col[60:240,60:240,2]=40; T['doppler_like']=col
    T['tiny']=cv2.resize(real[3],(40,40)); T['blank']=np.full((300,300,3),128,np.uint8); T['black']=np.zeros((300,300,3),np.uint8)
    T['wide_strip']=cv2.resize(real[4],(900,120)); T['low_res']=cv2.resize(real[5],(100,100))
    T['corrupt_none']=None; T['corrupt_nan']=np.full((100,100,3),np.nan)
    return T
