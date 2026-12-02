# CHỈ ĐỂ KIỂM THỬ LUỒNG CODE: bộ dự đoán giả (không phải mô hình thật), không đưa vào sản phẩm
import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/claude/w/app/bsv4')
from src import pipeline as PL
import ui_helpers as UI
rng=np.random.default_rng(0)
def fake(images):
    images=np.asarray(images); B=len(images)
    g=images.mean((1,2,3))/255.
    z=(g-0.3)*8+rng.normal(0,.05,B)
    P=np.stack([1/(1+np.exp(z)),1/(1+np.exp(-z))],1)
    yy,xx=np.mgrid[:256,:256]; seg=np.exp(-(((yy-128)**2+(xx-128)**2)/(2*40**2))).astype(np.float32)
    ev=np.exp(-(((yy-120)**2+(xx-130)**2)/(2*30**2))).astype(np.float32); ev=ev/ev.sum()
    return dict(logits=np.log(np.clip(P,1e-12,1)),seg_prob=np.stack([seg]*B),evidence=np.stack([ev]*B))
b=PL.Bundle('/home/claude/w/app/bsv4/deploy'); print('risk_enabled',b.risk_enabled,b.risk_error)
img=(np.random.default_rng(1).random((300,400,3))*120+40).astype(np.uint8)
import cv2; img=cv2.GaussianBlur(img,(0,0),3)
o=PL.analyze_array(img,fake,b)
print(o['label'],round(o['p_malignant'],3),round(o['risk'],3),o['status'],o['oos_reasons'])
print(UI.cf_region_table(o['extra']['cf_records']).round(3).to_string())
print(UI.contribution_table(o['contributions']).round(2).head(4).to_string())
print(UI.overlay_mask(o['image'],o['extra']['mask']).shape, UI.overlay_evidence(o['image'],o['extra']['evidence']).shape)
