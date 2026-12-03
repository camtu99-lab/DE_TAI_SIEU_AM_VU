"""Giao diện bảng điều khiển BreastVision-XAI (BUS-VERIFY), tiếng Việt, bố cục theo mẫu thiết kế.
Mọi con số lấy từ kết quả phân tích thực tế, không có số mẫu."""
import numpy as np, pandas as pd, cv2, streamlit as st
from src import selective_prediction as SP
import ui_helpers as UI


def H(s):
    """Gộp HTML thành một dòng: dòng trống/thụt đầu dòng làm Markdown cắt khối HTML."""
    return ' '.join(l.strip() for l in s.strip().splitlines())


# ------------------------------------------------------------------ biểu tượng (SVG nét mảnh)
_P = {
    'home': '<path d="M3 11l9-8 9 8"/><path d="M5 10v10h14V10"/><path d="M10 20v-6h4v6"/>',
    'image': '<rect x="3" y="4" width="18" height="16" rx="2.5"/><circle cx="9" cy="10" r="1.6"/><path d="M21 16l-5-5-8 9"/>',
    'shieldcheck': '<path d="M12 3l8 3v6c0 4.5-3.2 8-8 9-4.8-1-8-4.5-8-9V6l8-3z"/><path d="M8.5 12l2.6 2.6L16 9.8"/>',
    'shield': '<path d="M12 3l8 3v6c0 4.5-3.2 8-8 9-4.8-1-8-4.5-8-9V6l8-3z"/><path d="M12 8v5M12 16v.01"/>',
    'cog': '<circle cx="12" cy="12" r="3"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6l2.1 2.1M18.7 5.3l-2.1 2.1M7.4 16.6l-2.1 2.1"/>',
    'doc': '<path d="M6 3h9l4 4v14H6z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
    'bell': '<path d="M6 16v-5a6 6 0 0112 0v5l2 2H4l2-2z"/><path d="M10 21h4"/>',
    'user': '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7"/>',
    'cloud': '<path d="M7 18a4 4 0 01-.6-7.96A6 6 0 0118 9.5 4.2 4.2 0 0117.5 18H7z"/><path d="M12 16v-5M9.8 12.8L12 10.6l2.2 2.2"/>',
    'net': '<circle cx="12" cy="12" r="2.5"/><circle cx="12" cy="4" r="1.6"/><circle cx="19" cy="8" r="1.6"/><circle cx="19" cy="16" r="1.6"/><circle cx="12" cy="20" r="1.6"/><circle cx="5" cy="16" r="1.6"/><circle cx="5" cy="8" r="1.6"/><path d="M12 9.5V5.6M13.9 10.8l3.8-1.9M13.9 13.2l3.8 1.9M12 14.5v3.9M10.1 13.2l-3.8 1.9M10.1 10.8L6.3 8.9"/>',
    'warn': '<path d="M12 3l10 18H2L12 3z"/><path d="M12 10v5M12 18v.01"/>',
    'bars': '<path d="M5 20v-8M11 20V5M17 20v-11M3 20h18"/>',
    'target': '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="1"/>',
    'layers': '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/>',
    'bulb': '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 00-3.5 10.9c.6.5 1 1.2 1 2.1h5c0-.9.4-1.6 1-2.1A6 6 0 0012 3z"/>',
    'scale': '<path d="M12 3v18M7 21h10M4 7h16"/><path d="M4 7l-2.5 7a3 3 0 005 0L4 7zM20 7l-2.5 7a3 3 0 005 0L20 7z"/>',
    'check': '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l3 3 5-6"/>',
    'info': '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.01"/>',
    'sparkle': '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3z"/><path d="M19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16z"/>',
    'compare': '<rect x="3" y="4" width="7.5" height="16" rx="1.6"/><rect x="13.5" y="4" width="7.5" height="16" rx="1.6"/>',
    'trend': '<path d="M3 17l5-5 4 3 8-9"/><path d="M15 6h5v5"/>',
    'resize': '<path d="M4 9V4h5M20 15v5h-5M4 4l6 6M20 20l-6-6"/>',
    'db': '<ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3"/>',
    'sun': '<circle cx="12" cy="12" r="4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2"/>',
}


def ic(name, size=20, sw=1.8):
    return f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round">{_P[name]}</svg>'


# ------------------------------------------------------------------ CSS
CSS = """
<style>
html{scroll-behavior:smooth;font-size:15px}
html,body,.stApp{font-family:'Segoe UI','Inter','Helvetica Neue',Arial,sans-serif}
.stApp{background:linear-gradient(180deg,#e4edfa 0%,#eef4fc 30%,#eaf1fb 100%)}
[data-testid="stElementContainer"]:has(style){display:none!important}
header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],footer{display:none!important}
[data-testid="stMain"],[data-testid="stAppViewContainer"]{overflow-x:hidden}
.block-container,[data-testid="stMainBlockContainer"]{padding:0 2.2rem 2.2rem!important;max-width:1780px}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]{gap:1rem}
[data-testid="stAppViewContainer"] [data-testid="stMain"]{padding-top:0!important}
/* ---------- hero ---------- */
.bv-hero{position:relative;width:100vw;margin-left:calc(50% - 50vw);margin-bottom:6px;overflow:hidden;color:#fff;
 background:radial-gradient(ellipse 60% 90% at 66% 55%,rgba(52,132,255,.55) 0%,rgba(52,132,255,0) 70%),linear-gradient(180deg,#071d49 0%,#0b2f72 42%,#1550b5 78%,#3f86e6 100%)}
.bv-nav{display:flex;align-items:center;gap:22px;padding:12px 44px;background:rgba(4,20,56,.62);border-bottom:1px solid rgba(125,175,255,.2);position:relative;z-index:2;flex-wrap:wrap}
.bv-logo{display:flex;align-items:center;gap:10px;font-size:1.85rem;font-weight:800;letter-spacing:-.5px;color:#fff;white-space:nowrap}
.bv-logo b{color:#2ec5ff;font-weight:800}
.bv-tag{font-size:.78rem;line-height:1.25;color:#b9d0f5;border-left:1px solid rgba(160,195,255,.35);padding-left:14px;max-width:200px}
.bv-links{display:flex;gap:8px;margin-left:auto;flex-wrap:wrap}
.bv-links a{display:flex;align-items:center;gap:8px;color:#d4e4ff!important;text-decoration:none!important;font-weight:600;font-size:.95rem;padding:9px 18px;border-radius:999px;white-space:nowrap}
.bv-links a:hover{background:rgba(120,170,255,.16)}
.bv-links a.on{background:linear-gradient(180deg,#2a86ff,#1456d4);color:#fff!important;box-shadow:0 0 0 1px rgba(150,200,255,.45),0 6px 18px rgba(20,100,255,.5)}
.bv-right{display:flex;align-items:center;gap:16px;margin-left:12px}
.bv-bell{position:relative;color:#dbe8ff;display:flex}.bv-bell i{position:absolute;right:-2px;top:-2px;width:9px;height:9px;border-radius:50%;background:#ff4d5e;border:2px solid #0a2a64}
.bv-ava{width:38px;height:38px;border-radius:50%;background:linear-gradient(180deg,#e9eef7,#b9c6dc);color:#3b5b8f;display:flex;align-items:center;justify-content:center}
.bv-hero::after{content:"";position:absolute;left:0;right:0;bottom:0;height:54px;background:linear-gradient(180deg,rgba(228,237,250,0),#e4edfa);z-index:1}
.bv-title{position:relative;z-index:2;padding:26px 44px 74px}
.bv-title h1{margin:0;font-size:2.7rem;font-weight:800;line-height:1.15;color:#fff;letter-spacing:-.5px;padding:0}
.bv-title p{margin:12px 0 0;font-size:1.3rem;color:#d8e8ff;border-left:5px solid #22d3ee;padding-left:14px;line-height:1.2}
.bv-art{position:absolute;right:1%;top:70px;bottom:0;width:56%;z-index:1;pointer-events:none}
.bv-art svg{width:100%;height:100%}
.bv-banner{display:flex;gap:14px;align-items:center;margin:-46px 0 0;position:relative;z-index:3;background:#fff;border:1px solid #cfe0f7;border-radius:999px;padding:13px 26px;color:#1c3769;font-size:.95rem;box-shadow:0 8px 24px rgba(20,70,160,.14)}
.bv-banner .bi{color:#1f7bff;display:flex}
/* ---------- thẻ ---------- */
[class*="st-key-card_"]{background:#fff;border:1px solid #d9e6f8;border-radius:20px;box-shadow:0 8px 26px rgba(24,70,150,.08);padding:14px 18px}
[class*="st-key-card_"] > div{border:0!important}
.ch{display:flex;gap:12px;align-items:center;margin:0 0 12px}
.st-key-card_risk [data-testid="stExpander"]{margin-top:10px}
.ch .ic{width:44px;height:44px;flex:0 0 44px;border-radius:13px;background:linear-gradient(145deg,#3b8bff,#1553c7);color:#fff;display:flex;align-items:center;justify-content:center;box-shadow:0 6px 14px rgba(31,111,224,.32)}
.ch b{display:block;font-size:1.2rem;color:#0f2a5c;line-height:1.2;font-weight:800}
.ch small{display:block;color:#5f7396;font-size:.84rem;margin-top:2px}
.ch .badge{margin-left:8px;display:inline-flex;align-items:center;gap:6px;background:#fff3dd;border:1px solid #f4c77a;color:#b35d00;font-weight:700;font-size:.78rem;border-radius:999px;padding:5px 11px}
.sh{display:flex;align-items:center;gap:8px;color:#0f2a5c;font-weight:800;font-size:1.02rem;margin:2px 0 8px}.sh span{color:#1f6fe0;display:flex}
.concl{display:flex;align-items:center;gap:14px;padding:15px 16px;border-radius:16px;background:linear-gradient(100deg,#d6e8ff,#eaf4ff);border:1px solid #c6dcf8}
.concl.mal{background:linear-gradient(100deg,#fddcdc,#fff0f0);border-color:#f3bcbc}
.concl .cic{color:#1f6fe0;display:flex}.concl.mal .cic{color:#d63a3a}
.concl small{display:block;color:#27507f;font-size:.88rem;font-weight:600}
.concl .big{font-size:2rem;font-weight:800;color:#0f2a5c;line-height:1.1}.concl.mal .big{color:#a12020}
.conf{margin-left:auto;display:flex;align-items:center;gap:6px;background:#fff;border:1px solid #b9d4fa;color:#1f4fa8;border-radius:999px;padding:6px 12px;font-size:.84rem;font-weight:600;white-space:nowrap}
.pr{display:grid;grid-template-columns:118px 1fr 58px;align-items:center;gap:12px;margin:14px 2px}
.pr .nm{font-weight:700;color:#0f2a5c;font-size:.95rem}.pr .nm u{text-decoration:underline dotted #7e93b5;text-underline-offset:3px;font-weight:500;color:#44608f}
.pr .tr{position:relative;height:11px;border-radius:8px;background:#e3ecf8}.pr .tr>i{display:block;height:11px;border-radius:8px}
.pr .tr>em{position:absolute;top:-4px;width:2px;height:19px;background:#c0392b}
.pr .vl{text-align:right;font-weight:800;color:#0f2a5c;font-size:.98rem}
.note{color:#6a7d9c;font-size:.76rem;line-height:1.35;margin:2px 2px 8px}
.warnbox{display:flex;gap:13px;border-radius:16px;padding:15px 16px;background:linear-gradient(180deg,#fff7e4,#fff2d6);border:1px solid #f4d8a0}
.warnbox.info{background:linear-gradient(180deg,#eef5ff,#e5f0ff);border-color:#c6dcf8}
.warnbox .wi{width:36px;height:36px;flex:0 0 36px;border-radius:10px;background:#f6a42a;color:#fff;display:flex;align-items:center;justify-content:center}
.warnbox.info .wi{background:#3b8bff}
.warnbox b{display:block;color:#b3401a;font-size:1rem;margin-bottom:4px}.warnbox.info b{color:#17408f}
.warnbox p{margin:0;color:#6b4a1a;font-size:.88rem;line-height:1.45}.warnbox.info p{color:#27507f}
.linfo{border:1px solid #d9e6f8;border-radius:16px;padding:12px 14px;margin-top:12px;background:#fbfdff}
.linfo .t{display:flex;align-items:center;gap:8px;font-weight:800;color:#0f2a5c;font-size:.95rem;margin-bottom:8px}.linfo .t span{color:#1f6fe0;display:flex}
.linfo .r{display:flex;justify-content:space-between;gap:10px;padding:8px 0;border-top:1px solid #e6eef9;font-size:.86rem;color:#36507f}.linfo .r b{color:#0f2a5c;white-space:nowrap}
.rk{display:flex;gap:6px;align-items:center}
.chip{display:flex;align-items:center;gap:9px;border-radius:12px;padding:10px 12px;font-weight:800;font-size:.92rem;line-height:1.2;border:1px solid}
.dl{display:flex;gap:10px;align-items:flex-start;border-radius:12px;padding:9px 11px;margin-top:8px;background:#f6f9fe;border:1px solid #e1ebf8;color:#31497a;font-size:.84rem;line-height:1.35}
.dl i{width:9px;height:9px;flex:0 0 9px;border-radius:50%;margin-top:5px}
.xp{display:flex;gap:12px;align-items:center;border-radius:14px;padding:11px 13px;margin-top:9px;background:linear-gradient(100deg,#eaf3ff,#f4f9ff);border:1px solid #d3e4fa}
.xp .xi{width:38px;height:38px;flex:0 0 38px;border-radius:11px;background:#dcebff;color:#1f6fe0;display:flex;align-items:center;justify-content:center}
.xp.y{background:linear-gradient(100deg,#fff6df,#fffbf0);border-color:#f5e2b3}.xp.y .xi{background:#ffefc2;color:#e08a00}
.xp b{display:block;color:#0f2a5c;font-size:.92rem}.xp span{color:#4d628a;font-size:.82rem;line-height:1.35;display:block}
.ph{min-height:300px;display:flex;align-items:center;justify-content:center;color:#8a97aa;text-align:center;padding:40px 14px;border:1.5px dashed #c3d3ea;border-radius:14px;background:#fafcff}
.meta{display:flex;justify-content:space-between;gap:6px;margin:10px 2px 4px}
.meta div{display:flex;gap:8px;align-items:center;color:#2b4a85;font-size:.8rem;line-height:1.25}.meta svg{color:#3b7de0}.meta small{display:block;color:#6a7d9c;font-size:.72rem}.meta b{color:#0f2a5c}
.cap{text-align:center;font-size:.8rem;line-height:1.3;color:#0f2a5c;margin-top:2px}.cap b{display:block;font-weight:700}.cap span{color:#4d628a}
.vd{display:flex;gap:12px;align-items:center;border-radius:16px;padding:14px 16px;background:linear-gradient(120deg,#e7f8ee,#f3fcf7);border:1px solid #bfe6cf}
.vd .vi{color:#1fa35c;display:flex}.vd small{display:block;color:#1c4a35;font-weight:700;font-size:.86rem}.vd .big{font-size:1.3rem;font-weight:800;color:#168a4a;line-height:1.2;margin:2px 0}.vd em{font-style:normal;color:#315a46;font-size:.82rem}
.vd.mid{background:linear-gradient(120deg,#fff4dc,#fffaf0);border-color:#f2d9a0}.vd.mid .vi,.vd.mid .big{color:#c27a00}
.vd.bad{background:linear-gradient(120deg,#fde7e7,#fff4f4);border-color:#f1bcbc}.vd.bad .vi,.vd.bad .big{color:#c52b2b}
.flow{display:flex;gap:14px;align-items:stretch}.flow>div{flex:1;border-radius:14px;padding:12px 18px;color:#27407a;font-size:.9rem}
.f1{background:#e8f0fb}.f2{background:#e3f6f3}.f3{background:#fdf1de}
/* ---------- widget Streamlit ---------- */
[data-testid="stFileUploader"] section{border:1.6px dashed #86b2f0;border-radius:16px;background:#f5f9ff;padding:14px}
[data-testid="stFileChip"]{background:#fff;border:1px solid #d9e6f8;border-radius:12px;padding:8px 10px;width:100%;align-items:center}
[data-testid="stFileChips"]>div,[data-testid="stFileChips"]>div>div{width:100%}
[data-testid="stFileChipDeleteBtn"]{margin-left:auto}
[data-testid="stFileUploader"] button[aria-label="Add files"]{display:none}
[data-testid="stImage"] img{border-radius:14px}
.st-key-inimg [data-testid="stImage"] img{background:#050505;border:1px solid #cfdcf0;max-height:215px;object-fit:contain;width:100%}
.st-key-analyze button{height:54px;border-radius:15px;border:0;background:linear-gradient(90deg,#1c7bff,#0d5be0);box-shadow:0 10px 22px rgba(20,100,255,.35);position:relative}
.st-key-analyze button p{font-size:1.05rem;font-weight:800;color:#fff}
.st-key-analyze button p::before{content:"✦  ";}
.st-key-analyze button::after{content:"→";position:absolute;right:22px;top:50%;transform:translateY(-52%);color:#fff;font-size:1.4rem}
.st-key-analyze button:hover{filter:brightness(1.07)}
[data-testid="stExpander"]{border:1px solid #d9e6f8!important;border-radius:14px!important;background:#fbfdff}
.st-key-cmp [data-testid="stColumn"]:first-child [data-testid="stImage"] img{border:3px solid #22d3ee;box-shadow:0 0 0 3px rgba(34,211,238,.25)}
.st-key-cmp [data-testid="stImage"] img{border:2px solid #d3deee}
div[data-testid="stMetricValue"]{font-size:1.5rem}
@media(max-width:1100px){.bv-art{display:none}.bv-title h1{font-size:2rem}.bv-links a{padding:8px 12px;font-size:.85rem}}
</style>"""

# ------------------------------------------------------------------ hero
_ART = H("""<svg viewBox="0 0 760 250" preserveAspectRatio="xMaxYMid meet" xmlns="http://www.w3.org/2000/svg">
<defs>
<radialGradient id="g1" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#4aa3ff" stop-opacity=".9"/><stop offset="1" stop-color="#4aa3ff" stop-opacity="0"/></radialGradient>
<linearGradient id="g2" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ffa6dc" stop-opacity=".9"/><stop offset=".5" stop-color="#9a86ff" stop-opacity=".85"/><stop offset="1" stop-color="#32b0ff" stop-opacity=".9"/></linearGradient>
<linearGradient id="g3" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2d7bff" stop-opacity=".95"/><stop offset="1" stop-color="#0c3a9a" stop-opacity=".95"/></linearGradient>
<filter id="bl"><feGaussianBlur stdDeviation="5"/></filter>
</defs>
<polyline points="0,150 120,150 150,150 168,92 190,200 212,126 228,150 330,150" fill="none" stroke="#5fd6ff" stroke-width="6" opacity=".45" filter="url(#bl)"/>
<polyline points="0,150 120,150 150,150 168,92 190,200 212,126 228,150 330,150" fill="none" stroke="#7fe3ff" stroke-width="2.6" stroke-linejoin="round"/>
<circle cx="425" cy="128" r="104" fill="url(#g1)" opacity=".7"/>
<circle cx="425" cy="128" r="66" fill="url(#g3)" stroke="#6fc0ff" stroke-width="3"/>
<circle cx="425" cy="128" r="74" fill="none" stroke="#8fd0ff" stroke-width="1" opacity=".6"/>
<rect x="391" y="98" width="68" height="48" rx="5" fill="#0b2b6e" stroke="#cfe9ff" stroke-width="3"/>
<path d="M425 106 L404 138 H446 Z" fill="#7cc8ff" opacity=".85"/>
<path d="M425 146v10M406 158h38" stroke="#cfe9ff" stroke-width="3" stroke-linecap="round"/>
<path d="M548 70 C598 36 700 38 742 104 C784 168 744 238 650 248 C570 256 520 214 528 156 C532 124 516 98 548 70Z" fill="url(#g2)"/>
<path d="M548 70 C598 36 700 38 742 104" fill="none" stroke="#fff" stroke-opacity=".5" stroke-width="2"/>
<g stroke="#ffffff" stroke-opacity=".75" stroke-width="1.1" fill="none"><path d="M560 120L610 96 660 126 700 100 724 146M610 96L632 160 660 126M632 160L690 190 724 146M690 190L650 226M560 120L590 176 632 160M590 176L650 226"/></g>
<g fill="#fff" fill-opacity=".95"><circle cx="560" cy="120" r="3.4"/><circle cx="610" cy="96" r="3.4"/><circle cx="660" cy="126" r="4"/><circle cx="700" cy="100" r="3.4"/><circle cx="724" cy="146" r="3.4"/><circle cx="632" cy="160" r="4"/><circle cx="690" cy="190" r="3.4"/><circle cx="590" cy="176" r="3.4"/><circle cx="650" cy="226" r="3.4"/></g>
</svg>""")

_RIBBON = H("""<svg width="34" height="34" viewBox="0 0 24 24"><defs><linearGradient id="rb" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#b79cff"/><stop offset="1" stop-color="#4a9bff"/></linearGradient></defs>
<path d="M12 2.5c-2.6 0-4.5 1.9-4.5 4.4 0 2.8 2.5 4.6 4.5 7.1 2-2.5 4.5-4.3 4.5-7.1 0-2.5-1.9-4.4-4.5-4.4z" fill="none" stroke="url(#rb)" stroke-width="2.2" stroke-linejoin="round"/>
<path d="M10 13.2L6.2 21.2l3.3-1.7 1.9 1.9 1.5-5M14 13.2l3.8 8-3.3-1.7-1.9 1.9" fill="url(#rb)" stroke="url(#rb)" stroke-width="1" stroke-linejoin="round"/></svg>""")

_NAV = [('home', 'Trang chủ', '#trang-chu', True), ('image', 'Phân tích ảnh', '#phan-tich', False), ('shieldcheck', 'Độ tin cậy AI', '#do-tin-cay', False),
        ('cog', 'Phương pháp', '#phuong-phap', False), ('doc', 'Báo cáo', '#bao-cao', False)]


def hero_html():
    links = ''.join(f'<a class="{"on" if on else ""}" href="{h}">{ic(i, 19)}{t}</a>' for i, t, h, on in _NAV)
    return H(f"""<div id="trang-chu"></div><div class="bv-hero">
<div class="bv-nav"><div class="bv-logo">{_RIBBON}<span>BreastVision<b>-XAI</b></span></div><div class="bv-tag">AI hỗ trợ chẩn đoán ung thư vú trên ảnh siêu âm</div>
<div class="bv-links">{links}</div><div class="bv-right"><div class="bv-bell">{ic('bell', 22)}<i></i></div><div class="bv-ava">{ic('user', 22)}</div></div></div>
<div class="bv-title"><h1>Hệ thống AI phân tích ảnh siêu âm vú</h1><p>Không chỉ dự đoán – Kiểm chứng trước khi tin tưởng</p></div>
<div class="bv-art">{_ART}</div></div>""")


def card_head(icon, title, sub='', badge=''):
    return H(f'<div class="ch"><div class="ic">{ic(icon, 24)}</div><div><b>{title}{badge}</b>' + (f'<small>{sub}</small>' if sub else '') + '</div></div>')


# ------------------------------------------------------------------ thành phần
STATUS_INFO = [(SP.STATUS_NONE, 'Chưa thấy dấu hiệu nguy cơ sai theo ngưỡng đã khóa (không phải xác nhận đúng)', '#2e9d57'),
               (SP.STATUS_REVIEW, 'Có dấu hiệu bất định, nên xem xét lại', '#f0a020'),
               (SP.STATUS_HIGH, 'Nguy cơ mô hình dự đoán sai cao, cần thận trọng', '#d63a3a'),
               (SP.STATUS_OOS, 'Ảnh khác biệt so với dữ liệu đã kiểm định', '#7a4bd1')]
# (nền, viền, chữ) của chip trạng thái. "Không phát cảnh báo" để màu vàng thận trọng, KHÔNG xanh: không phải xác nhận an toàn.
CHIP = {SP.STATUS_NONE: ('#fff3d9', '#f2c46b', '#9a5b00'), SP.STATUS_REVIEW: ('#ffe9d2', '#f1953f', '#9a4a00'),
        SP.STATUS_HIGH: ('#fde4e4', '#e25555', '#a12020'), SP.STATUS_OOS: ('#efe7fd', '#a68be6', '#5a37a8')}


def gauge(risk, color, level, mode='ok'):
    """mode: ok (điểm đáng tin) | na (chưa đủ cơ sở) | untrusted (giá trị nội bộ, ngoài phạm vi)."""
    c = 2 * np.pi * 62
    ring = '<circle cx="80" cy="80" r="62" fill="none" stroke="#dbe9fb" stroke-width="15"/>'
    defs = '<defs><linearGradient id="gg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#22b8ff"/><stop offset="1" stop-color="#1556d6"/></linearGradient></defs>'
    if mode == 'na':
        return H(f'<svg width="176" height="176" viewBox="0 0 160 160">{ring}<text x="80" y="84" text-anchor="middle" font-size="34" font-weight="800" fill="#8a97aa">—</text>'
                 '<text x="80" y="104" text-anchor="middle" font-size="10" fill="#667">chưa đủ cơ sở đánh giá</text></svg>')
    d = c * float(np.clip(risk, 0, 1))
    stroke = 'url(#gg)' if mode == 'untrusted' else color
    arc = f'<circle cx="80" cy="80" r="62" fill="none" stroke="{stroke}" stroke-width="15" stroke-linecap="round" stroke-dasharray="{d:.1f} {c:.1f}" transform="rotate(-90 80 80)"/>'
    num = f'<text x="80" y="82" text-anchor="middle" font-size="34" font-weight="800" fill="#0f2a5c">{risk:.2f}</text>'
    if mode == 'untrusted':
        cap = '<text x="80" y="100" text-anchor="middle" font-size="10" fill="#c0394b">Giá trị nội bộ</text><text x="80" y="112" text-anchor="middle" font-size="10" fill="#c0394b">(ngoài phạm vi)</text>'
    else:
        cap = f'<text x="80" y="102" text-anchor="middle" font-size="11" fill="#556">nguy cơ ({level})</text>'
    return H(f'<svg width="176" height="176" viewBox="0 0 160 160">{defs}{ring}{arc}{num}{cap}</svg>')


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


H1, H2, HX = 640, 480, 290

GUIDE = ("**Hướng dẫn:** chỉ tải **một** ảnh siêu âm vú B-mode (một khung hình). Không tải ảnh ghép nhiều khung, ảnh Doppler/đàn hồi (nhiều màu), "
         "ảnh chụp màn hình/điện thoại hoặc ảnh quá nhỏ. Ảnh ngoài phạm vi chỉ cho **kết quả tham khảo**.")
VIEW_NAMES = ['Gốc', 'Lật ngang', 'Xoay +', 'Xoay −', 'Tương phản', 'Sáng']   # khớp robustness.STABILITY_VIEWS (hàng 0 = ảnh gốc)


def crop_valid(img, valid, pad=2):
    """Cắt bỏ viền đen do căn vuông (letterbox) để ảnh hiển thị đúng khung ảnh gốc."""
    v = np.asarray(valid) if valid is not None else None
    if v is None or not v.any():
        return img
    ys, xs = np.where(v); y0, y1 = max(ys.min() - pad, 0), min(ys.max() + 1 + pad, img.shape[0]); x0, x1 = max(xs.min() - pad, 0), min(xs.max() + 1 + pad, img.shape[1])
    return img[y0:y1, x0:x1]


def input_meta(name, rgb, size_bytes):
    """Ba chip dưới ảnh đầu vào: định dạng, kích thước, dung lượng (lấy từ tệp thật)."""
    ext = (name.rsplit('.', 1)[-1] if '.' in name else '?').upper().replace('JPEG', 'JPG')
    kb = size_bytes / 1024
    sz = f'{kb / 1024:.2f} MB' if kb >= 1024 else f'{kb:.1f} KB'
    return H(f'<div class="meta"><div>{ic("image", 24)}<span><small>Định dạng</small><b>{ext}</b></span></div>'
             f'<div>{ic("resize", 24)}<span><small>Kích thước</small><b>{rgb.shape[1]} × {rgb.shape[0]}</b></span></div>'
             f'<div>{ic("db", 24)}<span><small>Dung lượng</small><b>{sz}</b></span></div></div>')


def prob_rows(p, thr):
    def row(nm_vi, nm_en, v, grad, tick=None):
        t = f'<em style="left:{tick*100:.1f}%"></em>' if tick is not None else ''
        return f'<div class="pr"><div class="nm">{nm_vi} <u>({nm_en})</u></div><div class="tr"><i style="width:{v*100:.1f}%;background:{grad}"></i>{t}</div><div class="vl">{v*100:.1f}%</div></div>'
    return H(row('Lành tính', 'Benign', 1 - p, 'linear-gradient(90deg,#1559d9,#3b92ff)') + row('Ác tính', 'Malignant', p, 'linear-gradient(90deg,#19c3e8,#5ee3ff)', thr)
             + f'<div class="note">Vạch đỏ: ngưỡng quyết định đã khóa ({thr:.3f}) trên xác suất ác tính. Xác suất đã hiệu chuẩn nhiệt độ, không bị chỉnh thêm.</div>')


def stability_summary(out, thr):
    """Tóm tắt độ ổn định từ 6 góc nhìn có sẵn của pipeline (hàng 0 = gốc) và 2 biến đổi nhẹ chạy riêng. Trả None nếu thiếu dữ liệu."""
    vp = np.asarray(out['extra'].get('view_probs'))
    if vp.ndim != 2 or vp.shape[1] != 2 or len(vp) < 2:
        return None
    ben = vp[:, 0]; base_mal = out['label'] == 'malignant'
    mal_all = list(vp[1:, 1]) + [q['p_mal'] for q in (out.get('perturb') or [])]
    flips = int(sum((m >= thr) != base_mal for m in mal_all))
    sd, mean = float(ben.std()), float(ben.mean())
    if flips > 0:
        kind, text = 'bad', 'Dự đoán không ổn định'
    elif sd <= 0.03:
        kind, text = '', 'Dự đoán khá ổn định'
    else:
        kind, text = 'mid', 'Dự đoán dao động'
    return dict(ben=ben, sd=sd, mean=mean, pct=100 * sd / max(mean, 1e-9), flips=flips, n=len(mal_all), kind=kind, text=text)


def stability_chart(ben):
    """Biểu đồ đường P(lành) qua ảnh gốc + 5 góc nhìn xác định (dữ liệu thật)."""
    W, Ht, L, R, T, B = 430, 170, 46, 12, 12, 26
    lo = float(np.floor((ben.mean() - 0.15) * 10) / 10); lo = min(max(lo, 0.0), 0.7)
    hi = lo + 0.3
    while ben.min() < lo - 1e-9 and lo > 0: lo = round(lo - 0.1, 1)
    while ben.max() > hi + 1e-9 and hi < 1: hi = round(hi + 0.1, 1)
    ticks = np.round(np.arange(lo, hi + 1e-9, 0.1), 2)
    X = lambda i: L + (W - L - R) * (i / max(len(ben) - 1, 1)); Y = lambda v: T + (Ht - T - B) * (1 - (v - lo) / (hi - lo))
    grid = ''.join(f'<line x1="{L}" x2="{W-R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="#e3ebf6"/><text x="{L-8}" y="{Y(t)+4:.1f}" text-anchor="end" font-size="11" fill="#4d628a">{t:.2f}</text>' for t in ticks)
    pts = [(X(i), Y(v)) for i, v in enumerate(ben)]
    line = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    area = f'{pts[0][0]:.1f},{Ht-B} ' + line + f' {pts[-1][0]:.1f},{Ht-B}'
    dots = ''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="#fff" stroke="#1f6fe0" stroke-width="2"><title>{VIEW_NAMES[i] if i < len(VIEW_NAMES) else i}: P(lành) = {ben[i]:.3f}</title></circle>' for i, (x, y) in enumerate(pts))
    xl = ''.join(f'<text x="{X(i):.1f}" y="{Ht-8}" text-anchor="middle" font-size="9.5" fill="#6a7d9c">{VIEW_NAMES[i] if i < len(VIEW_NAMES) else i + 1}</text>' for i in range(len(ben)))
    return H(f'<svg viewBox="0 0 {W} {Ht}" width="100%" xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="ar" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3b92ff" stop-opacity=".35"/><stop offset="1" stop-color="#3b92ff" stop-opacity="0"/></linearGradient></defs>'
             f'{grid}<polygon points="{area}" fill="url(#ar)"/><polyline points="{line}" fill="none" stroke="#1f6fe0" stroke-width="2.6" stroke-linejoin="round"/>{dots}{xl}'
             f'<text transform="rotate(-90 11 {Ht/2-8})" x="11" y="{Ht/2-8}" text-anchor="middle" font-size="11" fill="#4d628a">P(lành)</text></svg>')


# ------------------------------------------------------------------ trang
def page(out_getter, policy, input_slot, version='', footer_md=None):
    """Dựng cả trang. input_slot(container) vẽ nội dung thẻ 'Ảnh siêu âm đầu vào'. out_getter() trả kết quả phân tích hoặc None."""
    st.markdown(CSS, unsafe_allow_html=True); st.markdown(hero_html(), unsafe_allow_html=True)
    st.markdown('<div id="phan-tich"></div>', unsafe_allow_html=True)
    banner = st.container()
    cA, cB, cC = st.columns([1, 1.85, 1.12], gap='medium')
    with cA:
        box = st.container(height=H1, border=True, key='card_in')
        box.markdown(card_head('cloud', 'Ảnh siêu âm đầu vào', 'Tải lên ảnh siêu âm vú để hệ thống phân tích'), unsafe_allow_html=True)
        input_slot(box)
    out = out_getter()
    if out is not None and out.get('standardized'):
        banner.markdown(H(f'<div class="bv-banner"><span class="bi">{ic("info", 26)}</span><span><b>Ảnh đã được chuẩn hóa trước khi phân tích</b> (chuyển xám và cắt viền đen). Đây là bước tiền xử lý NGOÀI quy trình đã kiểm định; '
                          'kết quả chưa được kiểm chứng trên ảnh ngoài và cần được nêu rõ trong báo cáo.</span></div>'), unsafe_allow_html=True)
    if out is None:
        with cB:
            c = st.container(height=H1, border=True, key='card_res')
            c.markdown(card_head('net', 'Kết quả phân tích AI') + '<div class="ph">Tải một ảnh siêu âm đơn và bấm “Phân tích bằng AI” để xem kết quả.</div>', unsafe_allow_html=True)
        with cC:
            c = st.container(height=H1, border=True, key='card_risk')
            c.markdown(card_head('warn', 'Nguy cơ dự đoán sai', 'Đánh giá rủi ro AI có thể đưa ra kết quả không đúng') + '<div id="do-tin-cay"></div><div class="ph">Chưa có kết quả.</div>', unsafe_allow_html=True)
        _tail(footer_md)
        return
    img, ex = out['image'], out['extra']; mal = out['label'] == 'malignant'; p = out['p_malignant']; thr = out['threshold']
    status = out['status']; risk = out['risk']; ref = bool(out.get('reference_mode')); valid = ex.get('valid')
    level = risk_level(risk, policy); color = next(c_ for s_, _, c_ in STATUS_INFO if s_ == status)
    ev_share = evidence_in_lesion(ex.get('evidence'), ex.get('mask'))
    mask = ex.get('mask'); no_mask = mask is None or not np.asarray(mask).any()
    reasons = '; '.join(UI.OOS_VI.get(r, r) for r in out.get('oos_reasons', []))
    conf = p if mal else 1 - p
    # ---------------- thẻ giữa
    with cB:
        c = st.container(height=H1, border=True, key='card_res')
        badge = f'<span class="badge">{ic("sun", 15)}Chế độ tham khảo ⓘ</span>' if ref else ''
        c.markdown(card_head('net', 'Kết quả phân tích AI', badge=badge), unsafe_allow_html=True)
        k1, k2 = c.columns([1.3, 1], gap='medium')
        with k1:
            lbl = 'Ác tính' if mal else 'Lành tính'
            st.markdown(H(f'<div class="concl {"mal" if mal else ""}"><div class="cic">{ic("warn" if mal else "shieldcheck", 38)}</div><div><small>Kết luận AI{" · tham khảo" if ref else ""}</small><div class="big">{lbl}</div></div>'
                          f'<div class="conf" title="Xác suất mô hình gán cho lớp dự đoán (đã hiệu chuẩn nhiệt độ). Không phải xác suất dự đoán đúng.">{ic("target", 16)}Độ tin cậy: <b>{conf*100:.1f}%</b></div></div>'), unsafe_allow_html=True)
            st.markdown(f'<div class="sh" style="margin-top:16px"><span>{ic("bars", 20)}</span>Xác suất theo từng loại</div>' + prob_rows(p, thr), unsafe_allow_html=True)
            if ref:
                st.markdown(H(f'<div class="warnbox"><div class="wi">{ic("doc", 20)}</div><div><b>Đầu vào ngoài phạm vi đã kiểm định</b><p>Chưa đủ cơ sở đánh giá độ tin cậy; kết quả phân loại dưới đây chỉ mang tính tham khảo.'
                              + (f' Lý do: {reasons}.' if reasons else '') + '</p></div></div>'), unsafe_allow_html=True)
            else:
                st.markdown(H(f'<div class="warnbox info"><div class="wi">{ic("info", 20)}</div><div><b>Kết luận</b><p>Mô hình dự đoán {"ác tính" if mal else "lành tính"}; nguy cơ mô hình dự đoán sai ở mức {level} ({risk:.2f}). Hai đại lượng này khác nhau.</p></div></div>'), unsafe_allow_html=True)
        with k2:
            st.markdown(f'<div class="sh"><span>{ic("trend", 20)}</span>Kết quả phân vùng tổn thương</div>', unsafe_allow_html=True)
            st.image(crop_valid(UI.overlay_mask(img, mask), valid), width='stretch')
            if no_mask:
                st.warning('Mô hình không phân vùng được tổn thương trên ảnh này.')
                n_px, pct_valid, pct_img = None, None, None
            else:
                n_px = int((np.asarray(mask) > 0).sum()); vpx = int(np.asarray(valid).sum()) if valid is not None else mask.size
                pct_valid = 100 * n_px / max(vpx, 1); pct_img = 100 * float(ex['mask_info']['area_frac'])
            a1 = f'~ {n_px:,} px (≈ {pct_valid:.1f}%)' if n_px is not None else '—'; a2 = f'{pct_img:.1f}%' if n_px is not None else '—'
            st.markdown(H(f'<div class="linfo"><div class="t"><span>{ic("target", 20)}</span>Thông tin tổn thương (ước lượng)</div>'
                          f'<div class="r" title="Số điểm ảnh của mặt nạ trên ảnh đã chuẩn bị {img.shape[1]}×{img.shape[0]}; phần trăm tính trên vùng có nội dung."><span>Diện tích vùng tổn thương</span><b>{a1}</b></div>'
                          f'<div class="r" title="Diện tích mặt nạ chia cho toàn khung ảnh đã chuẩn bị (gồm viền đen nếu có)."><span>Tỷ lệ so với ảnh</span><b>{a2}</b></div></div>'), unsafe_allow_html=True)
    # ---------------- thẻ phải
    with cC:
        c = st.container(height=H1, border=True, key='card_risk')
        c.markdown('<div id="do-tin-cay"></div>' + card_head('warn', 'Nguy cơ dự đoán sai', 'Đánh giá rủi ro AI có thể đưa ra kết quả không đúng'), unsafe_allow_html=True)
        research = bool(st.session_state.get('research', False))
        mode = ('untrusted' if research else 'na') if ref else 'ok'
        bg, bd, fg = CHIP[status]
        desc = next(d for s_, d, _ in STATUS_INFO if s_ == status)
        hint = ('Không dùng điểm nguy cơ để kết luận độ tin cậy', '#f0a020') if ref else (('Cần người có chuyên môn xem xét', '#f0a020') if status == SP.STATUS_HIGH else ('Cần xem xét lại nếu có dấu hiệu bất định', '#f0c020'))
        c.markdown(H(f'<div class="rk"><div style="flex:0 0 176px">{gauge(risk, color, level, mode)}</div><div style="flex:1;min-width:0">'
                     f'<div class="chip" style="background:{bg};border-color:{bd};color:{fg}">{ic("warn", 22)}<span>{status.upper()}</span></div>'
                     f'<div class="dl"><i style="background:{color}"></i><span>{desc}</span></div><div class="dl"><i style="background:{hint[1]}"></i><span>{hint[0]}</span></div></div></div>'), unsafe_allow_html=True)
        if ref and research:
            c.caption('Chế độ đánh giá ngoài (nghiên cứu): điểm hiển thị để phục vụ thống kê, KHÔNG dùng để kết luận độ tin cậy vì ảnh ngoài phạm vi đã kiểm định.')
        elif ref:
            c.caption('Ảnh ngoài phạm vi: điểm nguy cơ bị ẩn. Bật “Chế độ đánh giá ngoài” ở thẻ bên trái để xem giá trị nội bộ.')
        c.markdown(H(f'<div class="sh" style="margin-top:14px"><span>{ic("layers", 20)}</span>Giải thích nhanh</div>'
                     f'<div class="xp"><div class="xi">{ic("shieldcheck", 22)}</div><div><b>Ý nghĩa chỉ số</b><span>Giá trị càng cao cho thấy rủi ro dự đoán sai càng lớn. Ngưỡng đã khóa: xem xét lại ≥ {policy["t_review"]:.3f}; nguy cơ cao ≥ {policy["t_high"]:.3f}.</span></div></div>'
                     f'<div class="xp y"><div class="xi">{ic("bulb", 22)}</div><div><b>Khuyến nghị</b><span>Kết hợp ý kiến chuyên gia và bối cảnh lâm sàng để đưa ra kết luận cuối cùng.</span></div></div>'), unsafe_allow_html=True)
        gi = out.get('gate')
        if ref and gi:
            with c.expander('Vì sao ảnh bị coi là ngoài phạm vi?'):
                st.markdown(f"Khoảng cách thống kê của ảnh: **{gi['score']:.2f}** (ngưỡng đã khóa **{gi['threshold']:.2f}**, phân vị {gi['quantile']*100:.1f}% của ảnh phát triển).")
                gt = pd.DataFrame({'Chỉ số ảnh': gi['names'], 'Ảnh này': gi['values'], 'TB ảnh phát triển': gi['mean'], 'Lệch (độ lệch chuẩn)': gi['z']})
                st.dataframe(gt.style.format({'Ảnh này': '{:.3f}', 'TB ảnh phát triển': '{:.3f}', 'Lệch (độ lệch chuẩn)': '{:+.1f}'}), hide_index=True, width='stretch')
                st.caption('Cổng này chỉ so thống kê thô của ảnh (độ sáng, độ nét, viền đen, màu) với ảnh phát triển (BUS-BRA gần như thuần xám). Ảnh chụp từ video máy siêu âm thường có nhiễu màu hoặc dấu đo màu và viền đen, nên lệch dù vẫn là ảnh vú hợp lệ. Độ lệch hiển thị tối đa ±99.')
    # ---------------- Kiểm chứng phản thực (XAI): so sánh biến đổi ảnh + độ ổn định
    xai = st.container(border=True, height=HX, key='card_xai')
    d1, d2, d3, d4 = xai.columns([1.35, 1.9, 1.5, 1.05], gap='medium')
    d1.markdown(H(f'<div class="ch" style="margin-top:34px"><div class="ic" style="border-radius:50%;width:54px;height:54px;flex-basis:54px">{ic("scale", 28)}</div><div><b style="font-size:1.45rem">Kiểm chứng phản thực (XAI)</b>'
                  '<small style="font-size:.9rem;margin-top:6px;line-height:1.4">Đánh giá tính ổn định và mức độ hợp lý của dự đoán thông qua các biến đổi nhỏ trên ảnh đầu vào.</small></div></div>'), unsafe_allow_html=True)
    d2.markdown(f'<div class="sh"><span>{ic("compare", 20)}</span>So sánh dự đoán khi biến đổi ảnh</div>', unsafe_allow_html=True)
    cmp_ = d2.container(key='cmp')
    pert = out.get('perturb') or []
    items = [('Ảnh gốc', crop_valid(img, valid), 1 - p)] + [(q['name'], crop_valid(q['image'], valid), 1 - q['p_mal']) for q in pert]
    for col, (nm, im_, pb) in zip(cmp_.columns(len(items), gap='small'), items):
        col.image(im_, width='stretch'); col.markdown(f'<div class="cap"><b>{nm}</b><span>P(lành) = {pb:.3f}</span></div>', unsafe_allow_html=True)
    sm = stability_summary(out, thr)
    d3.markdown(f'<div class="sh"><span>{ic("trend", 20)}</span>Độ ổn định của dự đoán</div>', unsafe_allow_html=True)
    if sm is not None:
        d3.markdown(stability_chart(sm['ben']), unsafe_allow_html=True)
        flip_txt = f'Đảo nhãn: <b>{sm["flips"]}/{sm["n"]}</b> biến đổi.' if sm['flips'] else f'Không biến đổi nào làm đảo nhãn (0/{sm["n"]}).'
        d4.markdown(H(f'<div style="margin-top:34px" class="vd {sm["kind"]}"><div class="vi">{ic("check" if not sm["kind"] else "warn", 30)}</div><div><small>Kết luận kiểm chứng</small><div class="big">{sm["text"]}</div>'
                      f'<em>Độ biến thiên: ±{sm["sd"]:.3f} (≈ {sm["pct"]:.1f}%)</em><br><em>{flip_txt}</em></div></div>'), unsafe_allow_html=True)
        d4.caption('Độ biến thiên = độ lệch chuẩn của P(lành) qua ảnh gốc + 5 góc nhìn xác định. Mốc ±0.03 chỉ là ngưỡng hiển thị minh họa, chưa được kiểm định.')
    else:
        d3.info('Không có dữ liệu góc nhìn để vẽ độ ổn định.')
    # ---------------- các thẻ bổ sung (giữ nguyên chức năng của bản cũ)
    st.markdown('<div id="bao-cao"></div>', unsafe_allow_html=True)
    c1, c2, c4 = st.columns([1, 1.5, 1], gap='medium')
    with c1:
        b = st.container(border=True, height=H2, key='card_ev')
        b.markdown(card_head('image', 'Bản đồ bằng chứng', 'Vùng ảnh mô hình dựa vào khi dự đoán'), unsafe_allow_html=True)
        b.image(crop_valid(UI.overlay_evidence(img, ex.get('evidence')), valid), width='stretch')
        b.metric('Bằng chứng nằm trong vùng phân vùng', f'{ev_share*100:.1f}%' if ev_share is not None else 'không có')
    ex_cf = cf_example(out)
    with c2:
        b = st.container(border=True, height=H2, key='card_cf')
        b.markdown(card_head('layers', 'Can thiệp phản thực trên vùng tổn thương', 'Làm mờ vùng tổn thương dự đoán và xem nhãn có đổi không'), unsafe_allow_html=True)
        if ex_cf is None:
            b.warning('Không thực hiện được kiểm chứng phản thực (không có mặt nạ hợp lệ).')
        else:
            a, bb = b.columns(2)
            a.image(crop_valid(img, valid), caption=f"Ảnh gốc ({'ác tính' if mal else 'lành tính'}{', tham khảo' if ref else ''})", width='stretch')
            bb.image(crop_valid(ex_cf[0], valid), caption='Ảnh phản thực (làm mờ tổn thương)', width='stretch')
            if ex_cf[1] is not None:
                b.markdown(f"Đảo nhãn: **{'Có' if ex_cf[3] else 'Không'}** · Δ xác suất: **{ex_cf[1]:+.3f}** · Δ logit: **{ex_cf[2]:+.3f}**")
        tab = UI.cf_region_table(ex.get('cf_records'))
        if not tab.empty:
            with b.expander('Chi tiết ba vùng và vùng đối chứng'):
                st.dataframe(tab.style.format({'Độ nhạy |Δlogit|': '{:.3f}', 'Tỉ lệ đổi nhãn': '{:.0%}'}), hide_index=True, width='stretch')
                st.caption('So tác động can thiệp vùng thật với vùng đối chứng; chưa phải bằng chứng nhân quả.')
    with c4:
        b = st.container(border=True, height=H2, key='card_rp')
        b.markdown(card_head('doc', 'Báo cáo kết quả', 'Tóm tắt và xuất PDF'), unsafe_allow_html=True)
        if ref:
            lines = (f"✔ Kết quả **tham khảo**: {'ác tính' if mal else 'lành tính'} (xác suất ác tính {p*100:.1f}%)  \n"
                     f"✔ Trạng thái: **{status}**  \n✔ Độ tin cậy: **chưa đủ cơ sở đánh giá**  \n")
        else:
            lines = (f"✔ Dự đoán: **{'ác tính' if mal else 'lành tính'}** (xác suất ác tính {p*100:.1f}%)  \n✔ Nguy cơ dự đoán sai: **{risk:.2f}** ({level})  \n✔ Trạng thái: **{status}**  \n")
        lines += (f"✔ Bằng chứng trong vùng phân vùng: **{ev_share*100:.1f}%**  \n" if ev_share is not None else '')
        lines += (f"✔ Kiểm chứng phản thực: **{'có đảo nhãn' if ex_cf[3] else 'không đảo nhãn'}**" if ex_cf and ex_cf[3] is not None else '')
        b.markdown(lines)
        b.download_button('Xuất báo cáo (PDF)', pdf_report(out, policy), file_name='bao_cao_BUS-VERIFY.pdf', mime='application/pdf', type='primary', width='stretch')
        b.caption(f"CPU: {out['inference_seconds']:.1f} giây. {version}")
    _tail(footer_md)


def _tail(footer_md):
    st.markdown('<div id="phuong-phap"></div>', unsafe_allow_html=True)
    st.markdown(H('<div class="flow"><div class="f1"><b>1. Nhận diện</b><br>Phân loại và phân vùng tổn thương trên ảnh siêu âm.</div>'
                  '<div class="f2"><b>2. Kiểm chứng</b><br>Can thiệp phản thực trên tổn thương, vùng quanh, vùng nền và so với vùng đối chứng.</div>'
                  '<div class="f3"><b>3. Cảnh báo</b><br>Ước lượng nguy cơ mô hình dự đoán sai và đưa ra trạng thái cảnh báo.</div></div>'), unsafe_allow_html=True)
    if footer_md:
        with st.expander('Giới hạn sử dụng, bảo mật và thông tin máy chạy'):
            st.markdown(footer_md)
