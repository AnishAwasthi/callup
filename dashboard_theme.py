"""CallUp's original scorecard-inspired identity; no external assets."""

from html import escape

import streamlit as st

INK = "#18334f"
TEAL = "#21568a"  # primary chart series, retained API name
BLUE = "#21568a"
RED = "#a55039"
COLORS = ["#21568a", "#a55039", "#46705d", "#9b7843"]
LOGO = """<svg viewBox="0 0 64 64" width="55" height="55" aria-hidden="true"><circle cx="32" cy="32" r="30" fill="#18334f"/><path d="M32 9L54 31 32 54 10 31Z" fill="none" stroke="#f6f1e5" stroke-width="1.4"/><path d="M22 30L32 19 42 30M32 19V44" fill="none" stroke="#fff" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/><path d="M14 13Q3 32 14 51M50 13Q61 32 50 51" fill="none" stroke="#d29b7c" stroke-width="1.5" stroke-dasharray="2 4"/></svg>"""
FIELD = """<svg viewBox="0 0 420 270" role="img" aria-label="Original baseball field diagram" xmlns="http://www.w3.org/2000/svg"><defs><pattern id="cu-stripes" width="22" height="22" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="11" height="22" fill="#64846f" opacity=".16"/></pattern></defs><path d="M210 251L22 63Q210 -76 398 63Z" fill="#cbd8c5" stroke="#9cae9b"/><path d="M210 251L22 63Q210 -76 398 63Z" fill="url(#cu-stripes)"/><path d="M210 251L100 141 210 31 320 141Z" fill="#bba581"/><path d="M210 216L135 141 210 66 285 141Z" fill="#a5b99b"/><path d="M210 251L22 63M210 251L398 63" stroke="#fff" stroke-width="2"/><circle cx="210" cy="141" r="19" fill="#bba581"/><path d="M204 140h12" stroke="#fff" stroke-width="2"/><g fill="#fff"><path d="M210 24l7 7-7 7-7-7Z"/><path d="M100 134l7 7-7 7-7-7Z"/><path d="M320 134l7 7-7 7-7-7Z"/><path d="M203 244h14v7l-7 7-7-7Z"/></g></svg>"""


def theme():
    st.markdown(
        """<style>
    .block-container{max-width:1320px;padding:2rem 2.2rem 2rem}
    [data-testid="stHeader"]{background:#f8f5ed;}
    h1,h2{font-family:Georgia,"Times New Roman",serif!important;color:#18334f;letter-spacing:-.025em}
    h1{font-size:2rem!important;font-weight:700!important;line-height:1.1!important}
    h2{font-size:1.35rem!important} h3{font-size:1.05rem!important;color:#18334f}
    .cu-mast{display:flex;justify-content:space-between;align-items:center;padding:0 0 13px;border-bottom:2px solid #18334f;gap:20px}
    .cu-lockup{display:flex;align-items:center;gap:12px}.cu-brand{font-family:Georgia,serif;font-weight:800;font-size:2rem;letter-spacing:-.055em;line-height:1;color:#18334f}
    .cu-kicker{font-size:.69rem;letter-spacing:.105em;text-transform:uppercase;font-weight:700;color:#526478}
    .cu-hero{display:grid;grid-template-columns:1.4fr 1fr;align-items:center;background:#eee8d8;border-block:1px solid #d9d1bf;padding:20px 28px;gap:20px;margin:4px 0 8px}
    .cu-hero h1{font-size:2.5rem!important;margin:10px 0;padding:0}.cu-hero p{font-size:1.02rem;max-width:520px;color:#33495e;line-height:1.6;margin:0}
    .cu-hero svg{width:100%;max-height:230px}.cu-player{border-top:1px solid #b5c0c9;border-bottom:1px solid #b5c0c9;padding:16px 0;margin:6px 0 12px}.cu-player h1{margin:4px 0;padding:0}
    .cu-strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(95px,1fr));background:#fffdf8;border-block:1px solid #b8c4cc;margin:8px 0 14px}
    .cu-stat{padding:12px 14px;border-right:1px solid #ddd9ce;min-width:0}.cu-stat:last-child{border-right:0}.cu-stat strong{display:block;font-size:1.45rem;font-variant-numeric:tabular-nums;letter-spacing:-.02em;color:#18334f}.cu-stat small{color:#526478;font-size:.73rem;font-weight:700}
    [data-testid="stMetric"]{border-bottom:1px solid #c5cbd0;padding:7px 0;background:transparent}[data-testid="stMetricValue"]{font-size:1.35rem;font-variant-numeric:tabular-nums}
    .stTabs [data-baseweb="tab-list"]{gap:14px;border-bottom:1px solid #c5cbd0;flex-wrap:wrap}.stTabs [data-baseweb="tab"]{font-weight:650;font-size:.88rem}
    .stButton button,.stDownloadButton button{border-radius:3px;font-weight:600}.stButton button:hover{border-color:#21568a;color:#21568a}.stButton button:focus-visible{outline:2px solid #a55039;outline-offset:2px}
    [data-testid="stDataFrame"]{border:1px solid #d5d6cd;border-radius:0;overflow:hidden}
    .cu-footer{border-top:2px solid #18334f;margin-top:36px;padding:18px 0;color:#526478;font-size:.78rem;line-height:1.6}
    @media(max-width:700px){.block-container{padding:2.5rem 1rem 1rem}.cu-mast{align-items:flex-start;flex-wrap:wrap}.cu-hero{grid-template-columns:1fr;padding:18px}.cu-hero svg{max-height:130px}.cu-hero h1{font-size:1.95rem!important}.cu-stat{padding:9px}.cu-stat strong{font-size:1.2rem}}
    </style>""",
        unsafe_allow_html=True,
    )


def masthead(section):
    st.markdown(
        f'<div class="cu-mast"><div class="cu-lockup">{LOGO}<div><div class="cu-brand">CallUp</div><div class="cu-kicker">Baseball development &amp; analytics</div></div></div><div class="cu-kicker">{escape(section)} · Research edition</div></div>',
        unsafe_allow_html=True,
    )


def hero():
    st.markdown(
        f'<section class="cu-hero"><div><div class="cu-kicker">From Triple-A to the majors</div><h1>Baseball at the next level.</h1><p>Evaluate hitters, explore the pitches they face and study how Triple-A performance translates to Major League Baseball.</p></div>{FIELD}</section>',
        unsafe_allow_html=True,
    )


def strip(items):
    html = "".join(
        f'<div class="cu-stat"><small>{escape(str(label))}</small><strong>{escape(str(value))}</strong></div>'
        for label, value in items
    )
    st.markdown(f'<div class="cu-strip">{html}</div>', unsafe_allow_html=True)
