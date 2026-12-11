"""CallUp presentation, with no changes to research data."""

from html import escape

import streamlit as st

INK = "#f3f6fb"
TEAL = "#69aaff"
BLUE = TEAL
COLORS = ["#69aaff", "#ff6974", "#59c9ad", "#c4a3ff"]
STITCH = (
    '<svg viewBox="0 0 74 64" width="55" height="48" aria-hidden="true"><path d="M5 62 Q9 9 70 5" fill="none" stroke="#eb263b" stroke-width="2.5"/>'
    + "".join(
        f'<path d="M{x - 5} {y - 4}l10 8m-9 -10l7 13" stroke="#eb263b" stroke-width="1.7"/>'
        for x, y in [(9, 43), (15, 31), (24, 21), (35, 14), (48, 9), (61, 6)]
    )
    + "</svg>"
)


def theme():
    css = """<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:ital,wght@0,600;0,700;1,700;1,800&family=Roboto:wght@400;500;600;700&display=swap');
:root{--cu-bg:#081420;--cu-panel:#0e1c2a;--cu-line:#27394b;--cu-red:#e33b4e;--cu-muted:#a9bacb;--cu-head:'Barlow Condensed','Roboto Condensed','Arial Narrow',sans-serif;--cu-body:Roboto,Arial,sans-serif}
[data-testid="stAppViewContainer"]{background:var(--cu-bg);color:#f1f5fa;position:relative}
header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],#MainMenu,footer{display:none!important}
section[data-testid="stMain"]{position:relative}
.block-container,[data-testid="stMainBlockContainer"]{max-width:1510px!important;padding:1.45rem 2rem 2rem!important}
[data-testid="stVerticalBlock"]{gap:.85rem}
[data-testid="stHorizontalBlock"]{align-items:flex-start}
[data-testid="stAppViewContainer"] p,[data-testid="stWidgetLabel"] p{font-family:var(--cu-body);font-size:.87rem;line-height:1.45}
[data-testid="stWidgetLabel"] p{font-size:.77rem;font-weight:600;letter-spacing:.02em;margin:0}
h1,h2,h3{font-family:var(--cu-head)!important;font-weight:700!important;color:#f5f7fb!important;line-height:1.15!important;letter-spacing:.01em}
h1{font-size:2.1rem!important}h2{font-size:1.65rem!important}h3{font-size:1.32rem!important}
.cu-brand{display:flex;align-items:center;gap:1px;font:italic 800 2.65rem/1 var(--cu-head);color:#fff;white-space:nowrap}
.cu-brand svg{width:40px;height:38px}.cu-credit{font:500 .75rem var(--cu-body);text-align:right;text-transform:uppercase;letter-spacing:.08em;color:#b9c6d4;text-wrap:balance}
.cu-rule{border-bottom:1px solid var(--cu-line);margin:0 0 6px}.cu-tagline{font:400 .87rem/1.5 var(--cu-body);color:#b8c7d6;margin:0 0 2px}
.stButton button{background:transparent!important;border:0!important;border-bottom:2px solid transparent!important;border-radius:0!important;min-height:2.5rem;padding:.3rem .65rem;color:#b8c7d6!important;font-weight:600!important}.stButton button p{font:600 1.08rem var(--cu-head)!important;letter-spacing:.05em}.stButton button[kind="primary"]{border-bottom-color:var(--cu-red)!important;color:#fff!important}.stButton button:hover{background:#182b3d!important}
.st-key-main_navigation .stButton button{white-space:nowrap}
@media(max-width:1050px){
  .st-key-masthead [data-testid="stHorizontalBlock"]{flex-wrap:wrap;row-gap:.4rem}
  .st-key-masthead [data-testid="stColumn"]{flex:1 1 0!important;width:auto!important;min-width:0}
  .st-key-masthead [data-testid="stColumn"]:has(.st-key-main_navigation){order:1;flex:0 0 100%!important}
}
.st-key-view_player button{background:#b82336!important;border:1px solid #d34052!important;border-radius:4px!important;margin-top:1.46rem;color:white!important}.st-key-view_player button p{font-size:1rem!important}.st-key-view_player button:hover{background:#d32e43!important}
[data-baseweb="select"]>div{background:#112233!important;border:1px solid #35485c!important;border-radius:4px!important;min-height:38px!important}[data-baseweb="select"] input{font-size:.87rem!important}
.cu-player{padding:15px 0 16px 16px;margin:5px 0 2px;border-left:3px solid var(--cu-red)}
.cu-player-kicker{font:600 .67rem var(--cu-body);letter-spacing:.15em;color:#a4b7ca;margin-bottom:6px}
.cu-name{font:italic 800 clamp(2rem,3vw,2.85rem)/1.05 var(--cu-head)!important;letter-spacing:.015em;text-transform:uppercase;color:#fff!important;margin:0 0 6px!important;padding:0!important;overflow-wrap:anywhere}
.cu-player span{font:400 .85rem var(--cu-body);color:#b8c7d6;letter-spacing:.01em}
.cu-section{font:700 1.4rem/1.15 var(--cu-head);letter-spacing:.035em;text-transform:uppercase;color:#f4f7fb;margin:0 0 10px;border-bottom:1px solid var(--cu-line);padding-bottom:10px}
.cu-subsection{font:600 .75rem/1.4 var(--cu-body);letter-spacing:.045em;text-transform:uppercase;color:#b8c7d6;margin:5px 0 8px}
.cu-strip{display:grid;grid-template-columns:repeat(var(--stat-count,6),minmax(0,1fr));background:#132437;border-radius:5px;margin:2px 0 14px;overflow:hidden}
.cu-stat{padding:14px 3px;text-align:center;min-width:0}.cu-stat+.cu-stat{border-left:1px solid #273c50}.cu-stat small{display:block;font:600 .69rem var(--cu-body);color:#b2c3d4;letter-spacing:.045em}.cu-stat strong{display:block;font:700 clamp(1.2rem,1.85vw,1.95rem)/1.15 var(--cu-head);font-variant-numeric:tabular-nums;color:#fff;margin-top:5px}
.cu-table{width:100%;border-collapse:collapse;font:400 .85rem/1.35 var(--cu-body);margin:0!important}.cu-table th,.cu-table td{padding:8px 5px!important;border:0!important;border-bottom:1px solid #233548!important;background:transparent!important;text-align:left}.cu-table th{color:#c2d0df!important;font-weight:400}.cu-table td{text-align:right;color:#f5f7fa!important;font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap}.cu-table tr:last-child th,.cu-table tr:last-child td{border-bottom:0!important}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlockBorderWrapper"]){border-color:var(--cu-line)!important;border-radius:6px!important}[data-testid="stVerticalBlockBorderWrapper"]{padding:1.1rem!important;background:var(--cu-panel)}
[data-testid="stExpander"] details{border-color:#2b3e50;border-radius:4px}[data-testid="stExpander"] summary{padding:.55rem .7rem!important}
[data-testid="stTabs"] [role="tablist"]{gap:1.2rem}[data-testid="stTabs"] [role="tab"]{min-height:38px;font-weight:600}
.st-key-pitch_panel [data-testid="stVegaLiteChart"]{display:flex;justify-content:center;max-width:100%;overflow-x:auto}
.cu-zone-panel{display:grid;grid-template-columns:minmax(0,.9fr) minmax(0,1.35fr);align-items:center;gap:18px;background:#112234;border-radius:5px;padding:14px;margin:8px 0 6px}
.cu-zone-identity{display:flex;align-items:center;gap:12px}.cu-zone{display:grid;grid-template-columns:repeat(5,1fr);width:65px;height:65px;flex:none}.cu-zone span{border:1px solid #42586d}.cu-zone .inner{background:#263b50;border-color:#75899c}.cu-zone .outer{background:#0e1b29}.cu-zone .active{background:#e33b4e;border-color:#ffb2ba}
.cu-zone-title{font:700 1.03rem var(--cu-head);text-transform:uppercase;color:#c3d2e1;letter-spacing:.04em}.cu-zone-location{font:600 .86rem/1.4 var(--cu-body);color:#f4f6fb;margin:3px 0}.cu-map-caption{font:400 .72rem/1.4 var(--cu-body);color:var(--cu-muted)}.cu-zone-table{font-size:.78rem!important}.cu-zone-table th,.cu-zone-table td{padding:5px 4px!important}.cu-zone-table thead th{font-weight:600;color:#e0e8f2!important;white-space:nowrap;text-align:right}.cu-zone-table thead th:first-child{text-align:left}
.cu-legend{display:flex;align-items:center;justify-content:center;flex-wrap:wrap;gap:8px;color:#b8c7d6;font:400 .74rem var(--cu-body);margin:0 0 4px}.cu-swatches{display:flex;width:115px;height:9px;overflow:hidden;border-radius:2px}.cu-swatches i{flex:1}.cu-legend-na{display:flex;align-items:center;gap:4px;margin-left:5px}.cu-legend-na i{width:9px;height:9px;background:#172738;border:1px solid #53677b}
.cu-pred{display:grid;grid-template-columns:1fr 1fr;gap:12px;text-align:center}.cu-pred>div{min-height:112px;display:flex;flex-direction:column;align-items:center;justify-content:center;background:#132437;border:1px solid #2b4054;border-radius:5px;padding:14px 8px}.cu-pred>div:first-child{background:#321c28;border-color:#713343}.cu-pred>div.missing{background:#132437;border-color:#2b4054}.cu-pred small{font:600 .73rem var(--cu-body);letter-spacing:.035em;text-transform:uppercase;color:#d2dce7}.cu-pred strong{display:block;font:italic 800 2.6rem/1.2 var(--cu-head);color:#fff;margin:5px 0}.cu-pred .missing strong{color:#9bafc4;font-size:2rem}.cu-pred em{font:400 .72rem var(--cu-body);color:#adbed0}
.cu-footer{border-top:1px solid var(--cu-line);margin-top:20px;padding-top:12px;font:400 .75rem var(--cu-body);color:var(--cu-muted)}
/* A quiet, consistent layout. Only navigation and selected states use red. */
.block-container,[data-testid="stMainBlockContainer"]{max-width:1440px!important;padding:1.8rem 2.4rem 3rem!important}
[data-testid="stVerticalBlock"]{gap:1rem}
.cu-brand{font-size:2.45rem}.cu-rule{margin:0 0 9px}
.cu-player{padding:7px 0 7px 15px;margin:5px 0 6px;border-left:3px solid var(--cu-red)}
.cu-player-kicker{font-size:.68rem;letter-spacing:.10em;margin-bottom:5px}
.cu-name{font-size:clamp(2rem,3vw,2.7rem)!important;font-style:normal!important;font-weight:800!important;letter-spacing:.025em}
.cu-player span{font-size:.86rem}
.cu-section{font-family:var(--cu-body);font-size:1rem;letter-spacing:.01em;text-transform:none;padding:0 0 10px;margin:0 0 4px;border-bottom:1px solid #233548}
.st-key-overview_stats .cu-section{border:0;padding:0;margin:0 0 8px;color:#becddd;font-size:.8rem;text-transform:uppercase;letter-spacing:.07em}
.cu-strip{background:#0e1c2a;border:1px solid #26384b;margin:0 0 4px;border-radius:5px}
.cu-stat{padding:16px 5px}.cu-stat small{font-size:.74rem;letter-spacing:.04em}.cu-stat strong{font:700 clamp(1.4rem,2vw,2rem)/1.15 var(--cu-body);margin-top:7px}
.cu-subsection{font-size:.73rem;letter-spacing:.065em;color:#b6c5d6;margin:3px 0 4px}.cu-supporting{padding-top:16px;border-top:1px solid #293a4b;margin-top:10px}
.cu-table{font-size:.88rem}.cu-table th,.cu-table td{padding:9px 3px!important;border-bottom-color:#203143!important}
[data-testid="stVerticalBlockBorderWrapper"]{padding:1.25rem!important;background:#0d1b29;border-radius:6px!important}
.st-key-pitch_panel [data-testid="stVegaLiteChart"]{justify-content:center;overflow-x:auto;max-width:100%}
.cu-zone-panel{grid-template-columns:minmax(0,.85fr) minmax(0,1.4fr);gap:20px;padding:14px 16px;background:#101f2e;border:1px solid #26384b;margin:5px 0}
.cu-zone{width:58px;height:58px}.cu-zone-title{font:600 .75rem var(--cu-body);letter-spacing:.05em}.cu-zone-location{font-size:.85rem}.cu-zone-table th,.cu-zone-table td{padding:6px 4px!important}
.cu-legend{gap:10px;margin:3px 0 5px}.cu-swatches{width:150px;height:8px}
.cu-pred>div{min-height:108px;background:#122231;border-color:#26384b}.cu-pred strong{font:700 2rem/1.2 var(--cu-body)}.cu-pred>div:first-child{background:#291b25;border-color:#69404c}.cu-pred>div.missing{background:#122231;border-color:#26384b}
.cu-pred small{font-size:.69rem}.cu-pred em{font-style:normal}
@media(max-width:1180px){.st-key-player_dashboard [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-hitting_panel):has(> [data-testid="stColumn"] .st-key-pitch_panel){flex-wrap:wrap}.st-key-player_dashboard [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-hitting_panel):has(> [data-testid="stColumn"] .st-key-pitch_panel)>[data-testid="stColumn"]{flex:1 1 100%!important;width:100%!important}.st-key-player_dashboard > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"],.st-key-player_dashboard > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"]{flex-wrap:wrap}.st-key-player_dashboard > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],.st-key-player_dashboard > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]{flex:1 1 100%!important;width:100%!important}.cu-strip{grid-template-columns:repeat(4,minmax(0,1fr))}.cu-stat:nth-child(5){border-left:0}.cu-stat:nth-child(n+5){border-top:1px solid #273c50}}
@media(max-width:650px){.st-key-pitch_maps [data-testid="stHorizontalBlock"]{flex-wrap:wrap}.st-key-pitch_maps [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 100%!important;width:100%!important}.block-container,[data-testid="stMainBlockContainer"]{padding:1rem!important}.cu-credit{white-space:normal}.cu-brand{font-size:2rem}.cu-strip{grid-template-columns:repeat(2,minmax(0,1fr))}.cu-stat:nth-child(odd){border-left:0}.cu-stat:nth-child(n+3){border-top:1px solid #273c50}.cu-zone-panel{grid-template-columns:1fr}.cu-pred{grid-template-columns:1fr}}
</style>"""
    st.markdown(css, unsafe_allow_html=True)


def strip(items):
    html = "".join(
        f'<div class="cu-stat"><small>{escape(str(k))}</small><strong>{escape(str(v))}</strong></div>'
        for k, v in items
    )
    st.markdown(
        f'<div class="cu-strip" style="--stat-count:{len(items)}">{html}</div>',
        unsafe_allow_html=True,
    )


def compact_table(frame):
    rows = "".join(
        f"<tr><th>{escape(str(r.Statistic))}</th><td>{escape(str(r.Value))}</td></tr>"
        for r in frame.itertuples(index=False)
    )
    st.markdown(f'<table class="cu-table"><tbody>{rows}</tbody></table>', unsafe_allow_html=True)


WORKSPACES = (
    "Players",
    "MLB Lookup",
    "Compare",
    "What Changed?",
    "Play",
    "Research",
)


def masthead(section):
    with st.container(key="masthead"):
        brand, nav, credit = st.columns([1, 4.5, 1.25], gap="small", vertical_alignment="center")
        brand.markdown(f'<div class="cu-brand">{STITCH}CALLUP</div>', unsafe_allow_html=True)
        with nav.container(
            key="main_navigation", horizontal=True, horizontal_alignment="distribute", gap="xxsmall"
        ):
            for label in WORKSPACES:
                st.button(
                    label.upper(),
                    key=f"nav_{label}",
                    type="primary" if section == label else "secondary",
                    width="content",
                    on_click=lambda page=label: st.session_state.update(workspace=page),
                )
        credit.markdown(
            '<div class="cu-credit">AAA → MLB Hitter Analysis</div>', unsafe_allow_html=True
        )
    st.markdown('<div class="cu-rule"></div>', unsafe_allow_html=True)
    return section
