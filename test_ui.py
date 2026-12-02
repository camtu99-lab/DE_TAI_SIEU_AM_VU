# KIỂM THỬ GIAO DIỆN với kết quả phân tích từ bộ dự đoán GIẢ (chỉ để thử code hiển thị)
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/claude/w/app/bsv4')
from streamlit.testing.v1 import AppTest
def app():
    import sys, numpy as np, cv2
    sys.path.insert(0,'/home/claude/w/app/bsv4')
    G=globals(); exec(open('/home/claude/w/app/test_flow.py').read().split('b=PL.Bundle')[0],G); fake=G['fake']
    from src import pipeline as PL
    import dashboard as DB
    b=PL.Bundle('/home/claude/w/app/bsv4/deploy')
    img=cv2.GaussianBlur((np.random.default_rng(1).random((300,400,3))*120+40).astype('uint8'),(0,0),3)
    o=PL.analyze_array(img,fake,b); DB.render_results(o,b.policy,'test')
at=AppTest.from_function(app,default_timeout=60).run()
print('exceptions:',[e.value for e in at.exception]); print('headers:',[x.value for x in at.markdown][:0]); print('metrics:',[(m.label,m.value) for m in at.metric]); print('warn:',[w.value[:60] for w in at.warning])
