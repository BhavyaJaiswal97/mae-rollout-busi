"""Editorial red-and-white clinical journal theme (NEJM AI / Lancet inspired)."""
from __future__ import annotations

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,600;6..72,700&display=swap');

:root {
    --bg: #f6f7f9;
    --card: #ffffff;
    --line: #d6dae1;
    --line-soft: #e6e9ee;
    --ink: #111827;
    --ink-muted: #4b5563;
    --ink-subtle: #6b7280;
    --red: #991b1b;
    --red-bright: #b91c1c;
    --red-tint: #fef2f2;
    --red-line: #fecaca;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ink);
}

/* Clean alabaster canvas with top clinical crimson rule */
.stApp {
    background-color: var(--bg);
    background-image: linear-gradient(to right, rgba(17,24,39,0.025) 1px, transparent 1px),
                      linear-gradient(to bottom, rgba(17,24,39,0.025) 1px, transparent 1px);
    background-size: 64px 64px;
}
.stApp::before {
    content: "";
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 4px;
    background: var(--red);
    z-index: 9999;
}

/* Centered container (works on modern Streamlit) */
[data-testid="stMainBlockContainer"],
.main .block-container {
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding: 1.5rem 2rem 3rem 2rem !important;
}

header[data-testid="stHeader"] {
    background: rgba(246, 247, 249, 0.92);
    border-bottom: 1px solid var(--line-soft);
}

/* Fixed, crisp sidebar */
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid var(--line);
    min-width: 272px !important;
    max-width: 272px !important;
}
section[data-testid="stSidebar"] > div { padding: 1.2rem 1rem; }
section[data-testid="stSidebar"] h3 {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.71rem !important;
    letter-spacing: 0.09em !important;
    text-transform: uppercase !important;
    color: var(--red) !important;
    font-weight: 600 !important;
    border-bottom: 1px solid var(--line-soft);
    padding-bottom: 6px;
    margin-top: 12px !important;
}

/* Masthead */
.masthead {
    background: #ffffff;
    border: 1px solid var(--line);
    border-top: 3px solid var(--ink);
    border-radius: 4px;
    padding: 18px 22px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
}
.masthead-left { display: flex; align-items: center; gap: 14px; }
.masthead-mark {
    width: 42px; height: 42px;
    background: var(--red);
    border-radius: 4px;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
}
.masthead-kicker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--red);
    margin: 0 0 3px 0;
}
.masthead-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.75rem;
    font-weight: 700;
    line-height: 1.12;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin: 0;
}
.masthead-desc {
    font-size: 0.84rem;
    color: var(--ink-subtle);
    margin: 3px 0 0 0;
}
.status-chip {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 6px 11px;
    border-radius: 3px;
    border: 1px solid;
    white-space: nowrap;
}
.status-full { background: #f0fdf4; color: #166534; border-color: #bbf7d0; }
.status-demo { background: var(--red-tint); color: var(--red); border-color: var(--red-line); }

/* Bordered native containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card) !important;
    border: 1px solid var(--line) !important;
    border-radius: 4px !important;
    padding: 14px 16px !important;
    box-shadow: 0 1px 2px rgba(17, 24, 39, 0.03);
}

/* KPI tiles */
.kpi {
    background: #ffffff;
    border: 1px solid var(--line);
    border-left: 3px solid var(--accent, var(--red));
    border-radius: 4px;
    padding: 11px 14px;
    height: 100%;
}
.kpi-k {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.66rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--ink-subtle);
    font-weight: 600;
}
.kpi-v {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.42rem;
    font-weight: 600;
    color: var(--ink);
    margin: 4px 0 2px 0;
    line-height: 1.15;
}
.kpi-s {
    font-size: 0.74rem;
    color: var(--ink-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Section bars */
.sec-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 20px 0 10px 0;
    padding-bottom: 6px;
    border-bottom: 1.5px solid var(--ink);
}
.sec-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.73rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--ink);
}
.sec-hint {
    font-size: 0.76rem;
    color: var(--ink-subtle);
}

/* Dynamic Inspector box */
.explainer {
    background: var(--red-tint);
    border: 1px solid var(--red-line);
    border-left: 4px solid var(--red);
    border-radius: 4px;
    padding: 14px 18px;
    margin-top: 8px;
}
.explainer-charcoal {
    background: #f9fafb;
    border: 1px solid var(--line);
    border-left: 4px solid #1f2937;
    border-radius: 4px;
    padding: 14px 18px;
    margin-top: 8px;
}
.explainer h4 {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--ink);
    margin: 0 0 5px 0;
}
.explainer p, .explainer-charcoal p {
    font-size: 0.87rem;
    line-height: 1.58;
    color: #1f2937;
    margin: 0;
}
.chip {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.79rem;
    background: #ffffff;
    border: 1px solid var(--line);
    padding: 1px 6px;
    border-radius: 3px;
    color: var(--red);
    font-weight: 600;
}

/* Navigation Tabs */
div[data-baseweb="tab-list"] {
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 4px;
    padding: 0 8px;
    gap: 6px;
    margin-bottom: 12px;
}
button[data-baseweb="tab"] {
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: var(--ink-muted) !important;
    padding: 11px 16px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--red) !important;
    border-bottom: 2px solid var(--red) !important;
}

/* Buttons */
div.stButton > button[kind="primary"] {
    background: var(--red);
    border: 1px solid var(--red);
    color: #ffffff;
    font-weight: 600;
    border-radius: 4px;
}
div.stButton > button[kind="primary"]:hover {
    background: #7f1d1d;
    border-color: #7f1d1d;
}
div.stButton > button[kind="secondary"], div.stDownloadButton > button {
    background: #ffffff;
    border: 1px solid #9ca3af;
    color: var(--ink);
    font-weight: 500;
    border-radius: 4px;
}
div.stButton > button[kind="secondary"]:hover, div.stDownloadButton > button:hover {
    border-color: var(--red);
    color: var(--red);
}

/* Inputs & Tables */
label, .stRadio label, .stSelectbox label, .stSlider label {
    color: #374151 !important;
    font-size: 0.80rem !important;
    font-weight: 600 !important;
}
div[data-testid="stFileUploader"] {
    background: #f9fafb;
    border: 1px dashed #9ca3af;
    border-radius: 4px;
}
div[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 4px;
}
.panel-cap {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.69rem;
    color: var(--ink-subtle);
    text-align: center;
    margin-top: 2px;
}
.panel-head {
    font-size: 0.80rem;
    font-weight: 700;
    color: var(--ink);
    margin: 0 0 2px 0;
}
.panel-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: var(--ink-subtle);
    margin: 0 0 6px 0;
}
</style>
"""
