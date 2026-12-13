"""Editorial light-mode design system and visualization helpers for Streamlit UI.

Design philosophy (inspired by Financial Times / Mercury / Stripe / Ashby light mode):
- Warm paper canvas (#FAF9F6), flat pure-white work surfaces (#FFFFFF), and warm stone rail (#F3F1EC).
- Single intentional accent: deep forest green (#1B4332) — zero purple/indigo gradients, zero emojis.
- Structural 1px hairline dividers (#E6E3DC) instead of heavy drop-shadow card walls.
- Editorial typography pairing: Newsreader serif headings + Plus Jakarta Sans UI + JetBrains Mono tabular figures.
"""

from html import escape
from typing import Any, Optional

import altair as alt
import pandas as pd

from app.schemas.report import BriefRecommendations, HiringOutlook, SalaryStatistics

EDITORIAL_LIGHT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg-canvas: #FAF9F6;
  --bg-surface: #FFFFFF;
  --bg-rail: #F3F1EC;
  --bg-subtle: #F6F4EF;
  --border-hairline: #E6E3DC;
  --border-strong: #D3CFC5;
  --ink-primary: #141413;
  --ink-secondary: #4A4945;
  --ink-muted: #78756E;
  --accent: #1B4332;
  --accent-hover: #133124;
  --accent-soft: #ECF4EF;
  --ok-ink: #166534;
  --ok-bg: #EDF7F0;
  --ok-border: #BFE0C9;
  --warn-ink: #92400E;
  --warn-bg: #FDF6E7;
  --warn-border: #EAD4A6;
  --bad-ink: #991B1B;
  --bad-bg: #FDF0EE;
  --bad-border: #EBC3BD;
}

/* Base Canvas & Global Typography */
html, body, .stApp {
  background-color: var(--bg-canvas) !important;
  color: var(--ink-primary) !important;
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  -webkit-font-smoothing: antialiased;
}

/* Remove default Streamlit rainbow top bar and chrome clutter */
header[data-testid="stHeader"] {
  background: rgba(250, 249, 246, 0.94) !important;
  border-bottom: 1px solid var(--border-hairline);
  backdrop-filter: blur(6px);
}
div[data-testid="stDecoration"],
div[data-testid="stAppDeployButton"] {
  display: none !important;
}

.block-container,
div[data-testid="stMainBlockContainer"] {
  max-width: 1180px !important;
  padding-top: 5.1rem !important;
  padding-bottom: 4rem !important;
  padding-left: 2.2rem !important;
  padding-right: 2.2rem !important;
}

/* Quiet Sidebar Rail */
section[data-testid="stSidebar"] {
  background-color: var(--bg-rail) !important;
  border-right: 1px solid var(--border-hairline) !important;
}
section[data-testid="stSidebar"] > div {
  padding-top: 1.5rem !important;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-size: 0.72rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
  color: var(--ink-muted) !important;
  margin-bottom: 0.55rem !important;
}

/* Editorial Serif Headings */
h1 {
  font-family: 'Newsreader', Georgia, 'Times New Roman', serif !important;
  font-size: 2.35rem !important;
  font-weight: 500 !important;
  letter-spacing: -0.025em !important;
  line-height: 1.12 !important;
  color: var(--ink-primary) !important;
  padding-top: 0 !important;
  margin-top: 0.05rem !important;
  margin-bottom: 0.4rem !important;
}

h2 {
  font-family: 'Newsreader', Georgia, 'Times New Roman', serif !important;
  font-size: 1.65rem !important;
  font-weight: 500 !important;
  letter-spacing: -0.018em !important;
  color: var(--ink-primary) !important;
  padding-bottom: 0.45rem !important;
  border-bottom: 1px solid var(--border-hairline) !important;
  margin-top: 1.8rem !important;
  margin-bottom: 1rem !important;
}

h3 {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-size: 0.78rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
  color: var(--ink-muted) !important;
  margin-top: 1.5rem !important;
  margin-bottom: 0.65rem !important;
}

p, li {
  color: var(--ink-secondary);
  line-height: 1.6;
}

div[data-testid="stWidgetLabel"] p {
  color: var(--ink-primary) !important;
  font-size: 0.84rem !important;
  font-weight: 600 !important;
  line-height: 1.4 !important;
}

textarea::placeholder, input::placeholder {
  color: #8A867E !important;
  opacity: 1 !important;
}

code {
  font-family: 'JetBrains Mono', Consolas, monospace !important;
  font-size: 0.82em !important;
  background-color: var(--bg-subtle) !important;
  color: var(--ink-primary) !important;
  border: 1px solid var(--border-hairline);
  border-radius: 3px !important;
  padding: 0.1em 0.35em !important;
}

/* Clean Hairline Forms & Inputs (No Shadow Walls) */
div[data-testid="stForm"] {
  background-color: var(--bg-surface) !important;
  border: 1px solid var(--border-hairline) !important;
  border-radius: 6px !important;
  padding: 1.25rem 1.35rem 1.15rem 1.35rem !important;
  box-shadow: none !important;
}

textarea, input[type="text"], input[type="number"] {
  background-color: var(--bg-canvas) !important;
  color: var(--ink-primary) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 4px !important;
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-size: 0.94rem !important;
}
textarea:focus, input[type="text"]:focus, input[type="number"]:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 2px rgba(27, 67, 50, 0.12) !important;
  background-color: var(--bg-surface) !important;
}

/* Selectbox in sidebar */
div[data-baseweb="select"] > div {
  background-color: var(--bg-surface) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 4px !important;
  color: var(--ink-primary) !important;
}

/* Buttons: Solid Forest Primary & Quiet Outlined Secondary (Streamlit 1.38–1.68 testids + kind fallback) */
button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"],
div[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"],
div[data-testid="stFormSubmitButton"] button {
  background-color: var(--accent) !important;
  color: #FFFFFF !important;
  border: 1px solid var(--accent) !important;
  border-radius: 4px !important;
  font-weight: 600 !important;
  font-size: 0.86rem !important;
  letter-spacing: 0.01em !important;
  padding: 0.5rem 1.25rem !important;
  transition: background-color 0.15s ease, border-color 0.15s ease !important;
  box-shadow: none !important;
}
button[kind="primary"] p,
button[data-testid="stBaseButton-primary"] p,
button[data-testid="stBaseButton-primaryFormSubmit"] p,
div[data-testid="stFormSubmitButton"] button p,
button[kind="primary"] span,
button[data-testid="stBaseButton-primary"] span,
button[data-testid="stBaseButton-primaryFormSubmit"] span,
div[data-testid="stFormSubmitButton"] button span {
  color: #FFFFFF !important;
  line-height: 1.2 !important;
  font-weight: 600 !important;
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
div[data-testid="stFormSubmitButton"] button:hover {
  background-color: var(--accent-hover) !important;
  border-color: var(--accent-hover) !important;
}

button[kind="secondary"],
button[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-secondaryFormSubmit"],
div[data-testid="stDownloadButton"] button {
  background-color: var(--bg-surface) !important;
  color: var(--ink-primary) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 4px !important;
  font-weight: 500 !important;
  font-size: 0.84rem !important;
  box-shadow: none !important;
  transition: background-color 0.15s ease, border-color 0.15s ease !important;
}
button[kind="secondary"] p,
button[data-testid="stBaseButton-secondary"] p,
button[data-testid="stBaseButton-secondaryFormSubmit"] p,
div[data-testid="stDownloadButton"] button p {
  color: var(--ink-primary) !important;
  line-height: 1.2 !important;
  font-weight: 500 !important;
}
button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover,
button[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
div[data-testid="stDownloadButton"] button:hover {
  background-color: var(--bg-subtle) !important;
  border-color: var(--ink-primary) !important;
}

/* Native Metrics: Flat Newspaper Grid with Tabular Figures */
div[data-testid="stMetric"] {
  background-color: var(--bg-surface) !important;
  border: 1px solid var(--border-hairline) !important;
  border-radius: 4px !important;
  padding: 0.9rem 1.05rem !important;
}
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
  font-size: 0.72rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.06em !important;
  text-transform: uppercase !important;
  color: var(--ink-muted) !important;
  line-height: 1.3 !important;
}
div[data-testid="stMetricValue"] {
  font-family: 'JetBrains Mono', monospace !important;
  font-variant-numeric: tabular-nums !important;
  font-size: 1.45rem !important;
  font-weight: 600 !important;
  color: var(--ink-primary) !important;
  letter-spacing: -0.02em !important;
}

/* Editorial Tabs & Chart Paper Cards */
div[data-testid="stTabs"] button[role="tab"] {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-size: 0.84rem !important;
  font-weight: 600 !important;
  color: var(--ink-muted) !important;
  padding-bottom: 0.55rem !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {
  color: var(--accent) !important;
}
div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
  background-color: var(--accent) !important;
}
div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
  border-bottom: 1px solid var(--border-hairline) !important;
}

div[data-testid="stVegaLiteChart"],
div[data-testid="stAltairChart"] {
  background-color: var(--bg-surface) !important;
  border: 1px solid var(--border-hairline) !important;
  border-radius: 6px !important;
  padding: 0.85rem 0.95rem 0.45rem 0.95rem !important;
}

/* Alerts (Warning, Info, Error) Restrained Editorial Tints */
div[data-testid="stAlert"] {
  border-radius: 4px !important;
  border-width: 1px !important;
  border-left-width: 3px !important;
  box-shadow: none !important;
}

/* Expanders & DataFrames */
div[data-testid="stExpander"] {
  background-color: var(--bg-surface) !important;
  border: 1px solid var(--border-hairline) !important;
  border-radius: 4px !important;
}
div[data-testid="stDataFrame"] {
  border: 1px solid var(--border-hairline) !important;
  border-radius: 4px !important;
  background-color: var(--bg-surface) !important;
}

hr {
  border-color: var(--border-hairline) !important;
  margin: 1.4rem 0 !important;
}

/* Custom Editorial Components */
.ed-eyebrow {
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--accent);
  margin-top: 0.15rem;
  margin-bottom: 0.35rem;
  line-height: 1.3;
}

.ed-subtitle {
  font-size: 0.96rem;
  color: var(--ink-secondary);
  margin-bottom: 1.35rem;
  max-width: 760px;
}

.ed-rail-brand {
  padding-bottom: 0.9rem;
  margin-bottom: 0.9rem;
  border-bottom: 1px solid var(--border-hairline);
}
.ed-rail-brand-title {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.15rem;
  font-weight: 600;
  color: var(--ink-primary);
  letter-spacing: -0.01em;
}
.ed-rail-brand-sub {
  font-size: 0.74rem;
  color: var(--ink-muted);
  margin-top: 2px;
}

.ed-status-list {
  display: flex;
  flex-direction: column;
  gap: 0.42rem;
  margin-bottom: 0.75rem;
}
.ed-status-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.8rem;
  color: var(--ink-secondary);
  padding: 0.2rem 0;
  border-bottom: 1px dotted var(--border-hairline);
}
.ed-status-row:last-child {
  border-bottom: none;
}
.ed-status-val {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.76rem;
  color: var(--ink-primary);
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.ed-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}
.ed-dot-ok { background-color: #15803D; }
.ed-dot-warn { background-color: #B45309; }

/* Horizontal Workflow Progress Bar */
.ed-stepper-wrap {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 6px;
  padding: 0.85rem 1.1rem;
  margin-top: 0.9rem;
  margin-bottom: 1.1rem;
}
.ed-stepper-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 0.65rem;
  flex-wrap: wrap;
  gap: 8px;
}
.ed-stepper-label {
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--ink-primary);
}
.ed-stepper-tid {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: var(--ink-muted);
}
.ed-stepper-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0.55rem;
}
.ed-step-item {
  border-top: 2px solid var(--border-hairline);
  padding-top: 0.42rem;
  font-size: 0.76rem;
  color: var(--ink-muted);
}
.ed-step-item.done {
  border-top-color: var(--accent);
  color: var(--ink-primary);
}
.ed-step-item.active {
  border-top-color: #B45309;
  color: #92400E;
  font-weight: 600;
}
.ed-step-item.failed {
  border-top-color: #B91C1C;
  color: #991B1B;
  font-weight: 600;
}
.ed-step-item.skipped {
  border-top-style: dashed;
  color: var(--ink-muted);
}
.ed-step-state {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.66rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  display: block;
  margin-bottom: 2px;
}

/* Brief Masthead & Outlook Banner */
.ed-brief-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.75rem 1.4rem;
  font-size: 0.8rem;
  color: var(--ink-muted);
  margin-top: -0.45rem;
  margin-bottom: 1.25rem;
}
.ed-brief-meta strong {
  color: var(--ink-primary);
  font-weight: 600;
}

.ed-pill {
  display: inline-block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  padding: 0.18rem 0.55rem;
  border-radius: 3px;
  border: 1px solid transparent;
  vertical-align: middle;
}
.ed-pill-ok {
  color: var(--ok-ink);
  background: var(--ok-bg);
  border-color: var(--ok-border);
}
.ed-pill-warn {
  color: var(--warn-ink);
  background: var(--warn-bg);
  border-color: var(--warn-border);
}
.ed-pill-bad {
  color: var(--bad-ink);
  background: var(--bad-bg);
  border-color: var(--bad-border);
}
.ed-pill-neutral {
  color: var(--ink-secondary);
  background: var(--bg-subtle);
  border-color: var(--border-hairline);
}

.ed-editorial-box {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 6px;
  padding: 1.2rem 1.35rem;
  height: 100%;
}
.ed-summary-lead {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.12rem;
  line-height: 1.62;
  color: var(--ink-primary);
  margin-bottom: 0.9rem;
}
.ed-outlook-strip {
  border-top: 1px solid var(--border-hairline);
  padding-top: 0.8rem;
  margin-top: 0.4rem;
  font-size: 0.86rem;
  color: var(--ink-secondary);
}

.ed-rec-row {
  display: flex;
  flex-direction: column;
  padding: 0.5rem 0;
  border-bottom: 1px solid var(--border-hairline);
}
.ed-rec-row:last-child {
  border-bottom: none;
  padding-bottom: 0;
}
.ed-rec-k {
  font-size: 0.69rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 0.2rem;
}
.ed-rec-v {
  font-size: 0.92rem;
  font-weight: 600;
  color: var(--ink-primary);
}
.ed-rec-v.mono {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.86rem;
}
.ed-skill-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  margin-top: 0.2rem;
}
.ed-skill-tag {
  font-size: 0.77rem;
  font-weight: 500;
  color: var(--accent);
  background: var(--accent-soft);
  border: 1px solid #CBE0D3;
  border-radius: 3px;
  padding: 0.16rem 0.5rem;
}

/* Levels.fyi-style Compensation Percentile Range Bar */
.ed-comp-panel {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 6px;
  padding: 1.15rem 1.35rem;
  margin-bottom: 0.9rem;
}
.ed-comp-header {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 0.9rem;
}
.ed-comp-median {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.55rem;
  font-weight: 600;
  color: var(--ink-primary);
  letter-spacing: -0.02em;
}
.ed-comp-sub {
  font-size: 0.8rem;
  color: var(--ink-muted);
}
.ed-range-track {
  position: relative;
  height: 10px;
  background: #ECEAE3;
  border-radius: 999px;
  margin: 1.3rem 0 0.7rem 0;
}
.ed-range-iqr {
  position: absolute;
  top: 0;
  height: 10px;
  background: var(--accent);
  border-radius: 999px;
}
.ed-range-median-dot {
  position: absolute;
  top: -4px;
  width: 18px;
  height: 18px;
  margin-left: -9px;
  border-radius: 50%;
  background: #FFFFFF;
  border: 3px solid var(--ink-primary);
}
.ed-comp-ticks {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(115px, 1fr));
  gap: 0.65rem;
  margin-top: 0.75rem;
  padding-top: 0.65rem;
  border-top: 1px solid var(--border-hairline);
}
.ed-comp-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 1rem;
  font-size: 0.74rem;
  color: var(--ink-muted);
  margin-top: 0.2rem;
}
.ed-legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.ed-legend-swatch {
  width: 14px;
  height: 6px;
  border-radius: 999px;
  background: var(--accent);
  display: inline-block;
}
.ed-legend-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #FFFFFF;
  border: 2.5px solid var(--ink-primary);
  display: inline-block;
}

/* Restrained Editorial Empty-State Guide */
.ed-guide-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 0.9rem;
  margin-top: 1.35rem;
}
.ed-guide-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 6px;
  padding: 1rem 1.15rem;
}
.ed-guide-num {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--accent);
  margin-bottom: 0.3rem;
}
.ed-guide-title {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.05rem;
  font-weight: 600;
  color: var(--ink-primary);
  margin-bottom: 0.3rem;
}
.ed-guide-copy {
  font-size: 0.82rem;
  color: var(--ink-secondary);
  line-height: 1.5;
}
.ed-tick-k {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--ink-muted);
}
.ed-tick-v {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.88rem;
  font-weight: 600;
  color: var(--ink-primary);
  margin-top: 2px;
}

/* Insights Ledger */
.ed-insight-item {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 5px;
  padding: 0.85rem 1.05rem;
  margin-bottom: 0.6rem;
}
.ed-insight-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 0.35rem;
}
.ed-insight-title {
  font-weight: 600;
  font-size: 0.92rem;
  color: var(--ink-primary);
}
.ed-insight-body {
  font-size: 0.88rem;
  color: var(--ink-secondary);
  line-height: 1.55;
  margin-bottom: 0.35rem;
}
.ed-insight-ev {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: var(--ink-muted);
}
</style>
"""


def outlook_pill_class(rating: str) -> str:
    if rating == "Favourable":
        return "ed-pill-ok"
    if rating == "Competitive":
        return "ed-pill-warn"
    return "ed-pill-bad"


def confidence_pill_class(confidence: str) -> str:
    if confidence == "High":
        return "ed-pill-ok"
    if confidence == "Medium":
        return "ed-pill-warn"
    return "ed-pill-bad"


def render_stepper_html(
    label: str,
    steps: list[tuple[str, str]],
    thread_id: Optional[str] = None,
) -> str:
    """Render a quiet horizontal workflow progress stepper."""
    tid_html = (
        f'<span class="ed-stepper-tid">Thread {escape(thread_id)}</span>'
        if thread_id
        else ""
    )
    items_html = []
    state_labels = {
        "done": "Complete",
        "active": "Waiting",
        "failed": "Stopped",
        "skipped": "Skipped",
        "pending": "Queued",
    }
    for step_label, step_state in steps:
        cls = step_state if step_state in state_labels else "pending"
        items_html.append(
            f'<div class="ed-step-item {cls}">'
            f'<span class="ed-step-state">{state_labels.get(cls, "Queued")}</span>'
            f"{escape(step_label)}"
            f"</div>"
        )
    grid_html = f'<div class="ed-stepper-grid">{"".join(items_html)}</div>' if items_html else ""
    return (
        f'<div class="ed-stepper-wrap">'
        f'<div class="ed-stepper-head">'
        f'<span class="ed-stepper-label">{escape(label)}</span>'
        f"{tid_html}"
        f"</div>"
        f"{grid_html}"
        f"</div>"
    )


def render_idle_guide_html() -> str:
    """Render a restrained 3-column editorial overview when no report is active yet."""
    return (
        '<div class="ed-guide-grid">'
        '<div class="ed-guide-card">'
        '<div class="ed-guide-num">01 · Scope &amp; Clarify</div>'
        '<div class="ed-guide-title">Targeted Brief Intake</div>'
        '<div class="ed-guide-copy">Ambiguous requests pause for focused human clarification before any live job API call is placed.</div>'
        "</div>"
        '<div class="ed-guide-card">'
        '<div class="ed-guide-num">02 · Live Market Retrieval</div>'
        '<div class="ed-guide-title">Broadening &amp; Deduplication</div>'
        '<div class="ed-guide-copy">Queries multiple title variants on Adzuna, filters irrelevant listings, and normalizes pay across currencies.</div>'
        "</div>"
        '<div class="ed-guide-card">'
        '<div class="ed-guide-num">03 · Grounded Intelligence</div>'
        '<div class="ed-guide-title">Decision-Ready Brief</div>'
        '<div class="ed-guide-copy">Delivers P25–P75 annual pay bands, top skills, active employers, hiring outlook, and confidence-tagged insights.</div>'
        "</div>"
        "</div>"
    )


def render_summary_panel_html(
    summary: str,
    outlook: Optional[HiringOutlook],
    fallback_outlook: str,
) -> str:
    """Render editorial Executive Summary paired with flat semantic Hiring Outlook."""
    if outlook is not None:
        pill_cls = outlook_pill_class(outlook.rating)
        outlook_html = (
            f'<div class="ed-outlook-strip">'
            f'<span class="ed-pill {pill_cls}">{escape(outlook.rating)}</span>'
            f' &nbsp;{escape(outlook.reason)}'
            f"</div>"
        )
    else:
        outlook_html = (
            f'<div class="ed-outlook-strip"><strong>Outlook:</strong> {escape(fallback_outlook)}</div>'
        )
    return (
        f'<div class="ed-editorial-box">'
        f'<div class="ed-rec-k" style="margin-bottom:0.55rem;">Executive Summary</div>'
        f'<div class="ed-summary-lead">{escape(summary)}</div>'
        f"{outlook_html}"
        f"</div>"
    )


def render_recommendations_html(rec: BriefRecommendations) -> str:
    """Render structured client-ready JD Recommendations ledger."""
    tags = "".join(
        f'<span class="ed-skill-tag">{escape(skill)}</span>'
        for skill in rec.top_skills_to_lead_with
    )
    skills_block = (
        f'<div class="ed-skill-tags">{tags}</div>'
        if tags
        else '<div class="ed-rec-v">Confirm with hiring manager</div>'
    )
    return (
        f'<div class="ed-editorial-box">'
        f'<div class="ed-rec-k" style="margin-bottom:0.45rem;">Actionable Recommendations</div>'
        f'<div class="ed-rec-row">'
        f'<div class="ed-rec-k">Suggested Job Title</div>'
        f'<div class="ed-rec-v">{escape(rec.suggested_job_title)}</div>'
        f"</div>"
        f'<div class="ed-rec-row">'
        f'<div class="ed-rec-k">Recommended Salary Band</div>'
        f'<div class="ed-rec-v mono">{escape(rec.salary_band)}</div>'
        f"</div>"
        f'<div class="ed-rec-row">'
        f'<div class="ed-rec-k">Lead JD Skills</div>'
        f"{skills_block}"
        f"</div>"
        f'<div class="ed-rec-row">'
        f'<div class="ed-rec-k">Basis</div>'
        f'<div style="font-size:0.81rem;color:#5B5954;">{escape(rec.rationale)}</div>'
        f"</div>"
        f"</div>"
    )


def render_compensation_band_html(
    sal: SalaryStatistics,
    disclosure_pct: float,
    explicit_count: int,
    total_postings: int,
    predicted_count: int,
) -> str:
    """Render a Levels.fyi-inspired horizontal Min–P25–Median–P75–Max range bar."""
    curr = sal.currency or "Unspecified"
    period = sal.salary_period or "annual"
    min_v = sal.min_salary or 0.0
    max_v = sal.max_salary or min_v
    p25_v = sal.p25_salary if sal.p25_salary is not None else min_v
    med_v = sal.median_salary if sal.median_salary is not None else min_v
    p75_v = sal.p75_salary if sal.p75_salary is not None else max_v

    if max_v <= min_v:
        left_pct = 45.0
        width_pct = 10.0
        med_pct = 50.0
    else:
        span = max_v - min_v
        left_pct = max(0.0, min(96.0, ((p25_v - min_v) / span) * 100.0))
        right_pct = max(left_pct, min(100.0, ((p75_v - min_v) / span) * 100.0))
        width_pct = max(2.0, min(100.0 - left_pct, right_pct - left_pct))
        med_pct = max(1.5, min(98.5, ((med_v - min_v) / span) * 100.0))

    pred_clause = f" · {predicted_count} provider-estimated" if predicted_count > 0 else ""
    cohort_tag = "Predicted cohort" if sal.is_predicted is True else "Explicit employer pay"

    return (
        f'<div class="ed-comp-panel">'
        f'<div class="ed-comp-header">'
        f'<div>'
        f'<div class="ed-rec-k">Primary Annual Compensation ({escape(curr)} · {escape(period)} · {escape(cohort_tag)})</div>'
        f'<div class="ed-comp-median">{escape(curr)} {med_v:,.0f} <span style="font-size:0.82rem;font-weight:400;color:#78756E;">median (n={sal.sample_size})</span></div>'
        f"</div>"
        f'<div class="ed-comp-sub">Explicit disclosure: <strong>{disclosure_pct:.1f}%</strong> ({explicit_count}/{total_postings}){escape(pred_clause)}</div>'
        f"</div>"
        f'<div class="ed-range-track">'
        f'<div class="ed-range-iqr" style="left:{left_pct:.1f}%;width:{width_pct:.1f}%;"></div>'
        f'<div class="ed-range-median-dot" style="left:{med_pct:.1f}%;" title="Median"></div>'
        f"</div>"
        f'<div class="ed-comp-legend">'
        f'<span class="ed-legend-item"><span class="ed-legend-swatch"></span>Interquartile band (P25–P75)</span>'
        f'<span class="ed-legend-item"><span class="ed-legend-dot"></span>Median (P50)</span>'
        f"</div>"
        f'<div class="ed-comp-ticks">'
        f'<div><div class="ed-tick-k">Observed Min</div><div class="ed-tick-v">{min_v:,.0f}</div></div>'
        f'<div><div class="ed-tick-k">25th Pct (P25)</div><div class="ed-tick-v">{p25_v:,.0f}</div></div>'
        f'<div><div class="ed-tick-k">Median (P50)</div><div class="ed-tick-v">{med_v:,.0f}</div></div>'
        f'<div><div class="ed-tick-k">75th Pct (P75)</div><div class="ed-tick-v">{p75_v:,.0f}</div></div>'
        f'<div><div class="ed-tick-k">Observed Max</div><div class="ed-tick-v">{max_v:,.0f}</div></div>'
        f"</div>"
        f"</div>"
    )


def build_horizontal_bar_chart(
    df: pd.DataFrame,
    *,
    label_col: str,
    value_col: str,
    share_col: str,
    bar_color: str = "#1B4332",
    max_rows: int = 10,
) -> alt.Chart:
    """Build a crisp, monochrome editorial horizontal bar chart with direct labels."""
    subset = df.head(max_rows).copy()
    subset["_label_text"] = subset.apply(
        lambda r: f"{int(r[value_col])} ({r[share_col]:.1f}%)"
        if pd.notna(r[share_col])
        else f"{int(r[value_col])}",
        axis=1,
    )
    max_val = float(subset[value_col].max()) if not subset.empty else 1.0
    domain_max = max(max_val * 1.38, 1.0)
    chart_height = max(210, len(subset) * 30 + 22)

    base = alt.Chart(subset).encode(
        y=alt.Y(
            f"{label_col}:N",
            sort="-x",
            title=None,
            axis=alt.Axis(
                labelFont="Plus Jakarta Sans",
                labelFontSize=12,
                labelColor="#292826",
                labelLimit=165,
                ticks=False,
                domain=False,
                labelPadding=10,
            ),
        ),
        x=alt.X(
            f"{value_col}:Q",
            title=None,
            scale=alt.Scale(domain=[0, domain_max]),
            axis=alt.Axis(
                grid=True,
                gridColor="#EFECE6",
                gridDash=[2, 2],
                domain=False,
                ticks=False,
                labelFont="JetBrains Mono",
                labelFontSize=10,
                labelColor="#78756E",
            ),
        ),
        tooltip=[
            alt.Tooltip(f"{label_col}:N", title=label_col),
            alt.Tooltip(f"{value_col}:Q", title=value_col),
            alt.Tooltip(f"{share_col}:Q", title="Share (%)", format=".1f"),
        ],
    )

    bars = base.mark_bar(
        color=bar_color,
        cornerRadiusEnd=3,
        height=16,
    )
    labels = base.mark_text(
        align="left",
        baseline="middle",
        dx=6,
        font="JetBrains Mono",
        fontSize=11,
        color="#4A4945",
    ).encode(text="_label_text:N")

    return (
        (bars + labels)
        .properties(
            height=chart_height,
            background="transparent",
            padding={"left": 4, "top": 6, "right": 16, "bottom": 4},
        )
        .configure_view(strokeWidth=0, fill="transparent")
    )
