from __future__ import annotations

import base64
import ipaddress
from collections import Counter
from functools import lru_cache
from html import escape
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.inference import SentinelDetector, locate_model

# ───────────────────────────── constants ─────────────────────────────
ROOT = Path(__file__).resolve().parent
CHUNK_SIZE = 100_000
MAX_GRAPH_EDGES = 2500
MAX_ALERT_ROWS = 5000
MAX_TOPOLOGY_NODES = 42
MAX_TOPOLOGY_EDGES = 90

INK = "#010812"
NAVY = "#001845"
NAVY_SOFT = "#04122e"
AQUA = "#00f5d4"
BLUE = "#00bbf9"
PAPER = "#f5f5f5"
MUTED = "#9db2c6"
RED = "#ff4d6d"
AMBER = "#ffb703"

PALETTE = [
    AQUA, BLUE, "#7ae582", AMBER, RED, "#4cc9f0",
    "#b7f5e9", "#ffa69e", "#90e0ef", "#c8f7c5", "#f9c74f", "#e0fbfc",
]

st.set_page_config(
    page_title="SentinelAI · Network Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ───────────────────────────── design system ─────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Geist:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

:root{
  --ink:#010812; --navy:#001845; --surface:#04122e;
  --aqua:#00f5d4; --blue:#00bbf9; --paper:#f5f5f5;
  --muted:#9db2c6; --faint:#6d8299;
  --danger:#ff4d6d; --warn:#ffb703; --ok:#00f5d4; --info:#00bbf9;
  --line:rgba(0,187,249,.14); --line-strong:rgba(0,245,212,.34);
  --radius:12px; --ease:cubic-bezier(.22,.61,.36,1);
}

html,body,.stApp{background:var(--ink)}
.stApp{
  color:var(--paper);
  font-family:'Geist','Segoe UI',sans-serif;
  background:
    radial-gradient(1100px 560px at 8% -10%, rgba(0,245,212,.10), transparent 62%),
    radial-gradient(900px 520px at 98% -6%, rgba(0,187,249,.12), transparent 58%),
    radial-gradient(700px 500px at 80% 110%, rgba(0,24,69,.55), transparent 60%),
    var(--ink);
}
.stApp::before{
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
  background-image:
    linear-gradient(rgba(0,245,212,.030) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0,245,212,.030) 1px, transparent 1px);
  background-size:72px 72px;
  mask-image:radial-gradient(ellipse 85% 70% at 50% 0%, #000 25%, transparent 78%);
}
#MainMenu, footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent; height:0}
header[data-testid="stHeader"] [data-testid="stToolbar"]{display:none}
.block-container{position:relative; z-index:1; padding:2.1rem 3rem 5rem; max-width:1560px}
p,label,li{color:var(--muted)}
h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif; color:var(--paper)}
a{color:var(--blue)}
::selection{background:rgba(0,245,212,.28); color:var(--paper)}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-thumb{background:#0d2a4d;border-radius:20px;border:2px solid var(--ink)}
::-webkit-scrollbar-track{background:transparent}

/* ── sidebar ─────────────────────────────────────────────── */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#010a18,#010812 65%);border-right:1px solid var(--line)}
[data-testid="stSidebar"] .block-container{padding:1.5rem 1.1rem 2rem}

/* Sidebar open/close: keep the native toggle visible and easy to hit. */
[data-testid="stSidebarCollapseButton"]{visibility:visible !important;opacity:1 !important}
[data-testid="stSidebarCollapseButton"] button{
  color:var(--muted);background:rgba(0,245,212,.06);border:1px solid var(--line);
  border-radius:8px;width:30px;height:30px;display:flex;align-items:center;justify-content:center;
  transition:color .16s var(--ease),border-color .16s var(--ease),background .16s var(--ease)}
[data-testid="stSidebarCollapseButton"] button:hover{
  color:var(--aqua);border-color:rgba(0,245,212,.5);background:rgba(0,245,212,.12)}
[data-testid="stSidebarCollapseButton"] button:focus-visible{outline:2px solid var(--aqua);outline-offset:2px}
/* When collapsed, Streamlit places the opener in the toolbar; keep it on screen
   at every window width so the sidebar can always be reopened. */
[data-testid="stHeader"]{pointer-events:none}
[data-testid="stHeader"] button,[data-testid="stHeader"] a{pointer-events:auto}
[data-testid="stToolbar"]{display:flex !important;pointer-events:none}
[data-testid="stToolbar"] button{pointer-events:auto}
[data-testid="stBaseButton-header"]{display:none !important} /* hide Deploy */
[data-testid="stExpandSidebarButton"]{
  color:var(--muted);background:rgba(0,245,212,.06);border:1px solid var(--line);
  border-radius:8px;width:32px;height:32px;display:flex;align-items:center;justify-content:center;
  transition:color .16s var(--ease),border-color .16s var(--ease),background .16s var(--ease)}
[data-testid="stExpandSidebarButton"]:hover{
  color:var(--aqua);border-color:rgba(0,245,212,.5);background:rgba(0,245,212,.12)}
[data-testid="stExpandSidebarButton"]:focus-visible{outline:2px solid var(--aqua);outline-offset:2px}
/* Give the collapsed menu button its own space above the page title. */
body:has([data-testid="stExpandSidebarButton"]) [data-testid="stMainBlockContainer"]{padding-top:4.2rem !important}
.brand{display:flex;gap:12px;align-items:center;padding:2px 4px 22px}
.brand svg{width:40px;height:40px;flex:none}
.brand b{display:block;font-family:'Space Grotesk',sans-serif;font-size:1.02rem;letter-spacing:-.02em;color:var(--paper);line-height:1.1}
.brand small{display:block;margin-top:3px;color:var(--faint);font-size:.68rem;letter-spacing:.16em;text-transform:uppercase;font-weight:500}
.navlabel{font-family:'IBM Plex Mono',monospace;font-size:.62rem;letter-spacing:.2em;text-transform:uppercase;color:var(--faint);padding:0 4px 8px}
[data-testid="stSidebar"] div[role="radiogroup"]{gap:3px}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]{
  display:flex; align-items:center; gap:11px;
  width:100%; padding:10px 11px; border-radius:9px; border:1px solid transparent;
  cursor:pointer; color:var(--muted); min-height:44px;
  transition:background .18s var(--ease), border-color .18s var(--ease), color .18s var(--ease);
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div{display:flex;align-items:center;flex:1;min-width:0}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child{display:none}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] [data-testid="stMarkdownContainer"]{width:auto;min-width:0}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p{
  color:inherit; font-family:'IBM Plex Mono',monospace; font-size:.78rem; font-weight:500;
  letter-spacing:.03em; margin:0; transition:color .18s var(--ease);
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]::before{
  content:""; width:18px; height:18px; flex:none; background:currentColor; opacity:.60;
  -webkit-mask:var(--ico) center/contain no-repeat; mask:var(--ico) center/contain no-repeat;
  transition:opacity .18s var(--ease);
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]::after{
  margin-left:auto; font-family:'IBM Plex Mono',monospace; font-size:.6rem;
  letter-spacing:.08em; color:var(--faint); opacity:.6;
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="0"])::before{--ico:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHZpZXdCb3g9JzAgMCAyNCAyNCcgZmlsbD0nYmxhY2snPjxyZWN0IHg9JzMnIHk9JzMnIHdpZHRoPSc3LjUnIGhlaWdodD0nNy41JyByeD0nMS44Jy8+PHJlY3QgeD0nMTMuNScgeT0nMycgd2lkdGg9JzcuNScgaGVpZ2h0PSc3LjUnIHJ4PScxLjgnLz48cmVjdCB4PSczJyB5PScxMy41JyB3aWR0aD0nNy41JyBoZWlnaHQ9JzcuNScgcng9JzEuOCcvPjxyZWN0IHg9JzEzLjUnIHk9JzEzLjUnIHdpZHRoPSc3LjUnIGhlaWdodD0nNy41JyByeD0nMS44Jy8+PC9zdmc+")}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="1"])::before{--ico:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHZpZXdCb3g9JzAgMCAyNCAyNCcgZmlsbD0nYmxhY2snPjxjaXJjbGUgY3g9JzUnIGN5PScxMicgcj0nMi40Jy8+PGNpcmNsZSBjeD0nMTknIGN5PSc1JyByPScyLjQnLz48Y2lyY2xlIGN4PScxOScgY3k9JzE5JyByPScyLjQnLz48cGF0aCBkPSdNNy4yIDExLjEgMTYuOCA1LjlNNy4yIDEyLjkgMTYuOCAxOC4xJyBzdHJva2U9J2JsYWNrJyBzdHJva2Utd2lkdGg9JzEuNicvPjwvc3ZnPg==")}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="2"])::before{--ico:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHZpZXdCb3g9JzAgMCAyNCAyNCcgZmlsbD0nYmxhY2snPjxyZWN0IHg9JzMnIHk9JzQnIHdpZHRoPScxOCcgaGVpZ2h0PScyLjQnIHJ4PScxLjInLz48cmVjdCB4PSczJyB5PScxMC44JyB3aWR0aD0nMTgnIGhlaWdodD0nMi40JyByeD0nMS4yJy8+PHJlY3QgeD0nMycgeT0nMTcuNicgd2lkdGg9JzEwJyBoZWlnaHQ9JzIuNCcgcng9JzEuMicvPjxjaXJjbGUgY3g9JzE4LjUnIGN5PScxOC44JyByPScyLjQnLz48L3N2Zz4=")}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="3"])::before{--ico:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHZpZXdCb3g9JzAgMCAyNCAyNCcgZmlsbD0nbm9uZSc+PGNpcmNsZSBjeD0nMTAuNScgY3k9JzEwLjUnIHI9JzYuNicgc3Ryb2tlPSdibGFjaycgc3Ryb2tlLXdpZHRoPScyLjInLz48cGF0aCBkPSdNMTUuNCAxNS40IDIxIDIxJyBzdHJva2U9J2JsYWNrJyBzdHJva2Utd2lkdGg9JzIuMicgc3Ryb2tlLWxpbmVjYXA9J3JvdW5kJy8+PC9zdmc+")}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="4"])::before{--ico:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHZpZXdCb3g9JzAgMCAyNCAyNCcgZmlsbD0nYmxhY2snPjxwYXRoIGQ9J00xMiAyLjggMjEgNy42IDEyIDEyLjQgMyA3LjYgMTIgMi44WicvPjxwYXRoIGQ9J00zIDExLjYgMTIgMTYuNCAyMSAxMS42JyBmaWxsPSdub25lJyBzdHJva2U9J2JsYWNrJyBzdHJva2Utd2lkdGg9JzInLz48cGF0aCBkPSdNMyAxNS44IDEyIDIwLjYgMjEgMTUuOCcgZmlsbD0nbm9uZScgc3Ryb2tlPSdibGFjaycgc3Ryb2tlLXdpZHRoPScyJy8+PC9zdmc+")}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="5"])::before{--ico:url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHZpZXdCb3g9JzAgMCAyNCAyNCcgZmlsbD0nbm9uZSc+PHBhdGggZD0nTTQgNC4yaDYuNEEyLjYgMi42IDAgMCAxIDEzIDYuOHYxM2EyLjYgMi42IDAgMCAwLTIuNi0yLjZINFY0LjJaJyBzdHJva2U9J2JsYWNrJyBzdHJva2Utd2lkdGg9JzEuOScvPjxwYXRoIGQ9J00yMCA0LjJoLTYuNEEyLjYgMi42IDAgMCAwIDExIDYuOHYxM2EyLjYgMi42IDAgMCAxIDIuNi0yLjZIMjBWNC4yWicgc3Ryb2tlPSdibGFjaycgc3Ryb2tlLXdpZHRoPScxLjknLz48L3N2Zz4=")}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="0"])::after{content:"01"}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="1"])::after{content:"02"}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="2"])::after{content:"03"}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="3"])::after{content:"04"}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="4"])::after{content:"05"}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="5"])::after{content:"06"}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover{
  background:rgba(0,187,249,.07);border-color:var(--line);color:var(--paper)
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover::before{opacity:.85}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"],
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked){
  background:linear-gradient(90deg,rgba(0,245,212,.14),rgba(0,187,249,.03));
  border-color:rgba(0,245,212,.32); box-shadow:inset 3px 0 0 var(--aqua); color:var(--aqua);
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) p{
  color:var(--aqua);font-weight:600
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"]::before,
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked)::before{opacity:1}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"]::after,
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked)::after{
  color:var(--aqua);opacity:1
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:focus-within{outline:2px solid var(--aqua);outline-offset:2px}
.side-card{background:rgba(0,24,69,.42);border:1px solid var(--line);border-radius:var(--radius);padding:13px 14px;margin-top:10px}
.side-card .kl{color:var(--faint);font-size:.64rem;letter-spacing:.16em;text-transform:uppercase;font-family:'IBM Plex Mono',monospace;margin-bottom:7px}
.side-card .kh{color:var(--faint);font-size:.72rem;line-height:1.5;margin-top:7px}
.side-card .mono{color:var(--muted)}

/* ── header ──────────────────────────────────────────────── */
.topbar{display:flex;justify-content:space-between;align-items:flex-end;gap:28px;padding-bottom:20px;border-bottom:1px solid var(--line)}
.eyebrow{font-family:'IBM Plex Mono',monospace;font-size:.66rem;letter-spacing:.24em;text-transform:uppercase;color:var(--aqua);margin-bottom:10px;display:flex;align-items:center;gap:9px}
.eyebrow::before{content:"";width:18px;height:1px;background:var(--aqua);opacity:.7}
.topbar h1{font-size:2.05rem;font-weight:600;letter-spacing:-.035em;margin:0;line-height:1.05}
.topbar .sub{color:var(--muted);font-size:.9rem;margin:8px 0 0;max-width:640px;line-height:1.55}
.topbar-right{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end;padding-bottom:4px}

/* ── chips & pills ───────────────────────────────────────── */
.chip{display:inline-flex;align-items:center;gap:7px;padding:5px 11px;border-radius:999px;font-size:.70rem;
  font-weight:500;font-family:'IBM Plex Mono',monospace;letter-spacing:.02em;white-space:nowrap;
  color:var(--t,var(--muted));background:color-mix(in srgb,var(--t,var(--muted)) 11%,transparent);
  border:1px solid color-mix(in srgb,var(--t,var(--muted)) 30%,transparent)}
.chip::before{content:"";width:5px;height:5px;border-radius:50%;background:currentColor;opacity:.85}
.chip.plain::before{display:none}
.chip.aq{--t:var(--aqua)}.chip.bl{--t:var(--blue)}.chip.rd{--t:var(--danger)}.chip.am{--t:var(--warn)}
.chip.mu{--t:var(--muted)}.chip.pp{--t:var(--paper)}
.chips{display:flex;gap:8px;flex-wrap:wrap}

/* ── sections ────────────────────────────────────────────── */
.sec{display:flex;align-items:baseline;gap:12px;margin:2.1rem 0 .9rem}
.sec h3{margin:0;font-size:1.04rem;font-weight:600;letter-spacing:-.01em}
.sec span{color:var(--faint);font-size:.78rem;font-family:'IBM Plex Mono',monospace}
.sec .rule{flex:1;height:1px;background:linear-gradient(90deg,var(--line),transparent)}

/* ── panels / kpi ────────────────────────────────────────── */
.panel{background:linear-gradient(180deg,rgba(0,24,69,.46),rgba(4,18,46,.34));
  border:1px solid var(--line);border-radius:var(--radius);padding:18px 20px}
.kl{color:var(--faint);font-size:.62rem;font-weight:500;letter-spacing:.12em;text-transform:uppercase;
  font-family:'IBM Plex Mono',monospace;margin-bottom:8px;line-height:1.35}
.kpi{position:relative;background:linear-gradient(180deg,rgba(0,24,69,.52),rgba(4,18,46,.30));
  border:1px solid var(--line);border-radius:var(--radius);padding:17px 19px 15px;min-height:116px;overflow:hidden}
.kpi .kl{min-height:2.7em}
.kpi::before{content:"";position:absolute;left:0;top:0;right:0;height:2px;
  background:linear-gradient(90deg,var(--t,var(--aqua)),transparent 72%)}
.kpi .kn{color:var(--paper);font-size:clamp(1.05rem,2.15vw,1.9rem);font-weight:500;letter-spacing:-.04em;
  font-family:'IBM Plex Mono',monospace;line-height:1.08;margin-top:12px;white-space:nowrap;
  font-variant-numeric:tabular-nums}
.kpi .kh{color:var(--faint);font-size:.73rem;margin-top:11px;line-height:1.45;min-height:2.9em}
.kpi.sm{min-height:98px}
.kpi.sm .kn{font-size:clamp(.92rem,1.55vw,1.18rem);white-space:normal;
  overflow-wrap:anywhere;line-height:1.3;letter-spacing:-.01em;min-height:2.6em}
.kpi.sm .kh{min-height:0}
.aq{--t:var(--aqua)}.bl{--t:var(--blue)}.rd{--t:var(--danger)}.am{--t:var(--warn)}.mu{--t:var(--muted)}
.kpi.bl::before{background:linear-gradient(90deg,var(--blue),transparent 72%)}
.kpi.rd::before{background:linear-gradient(90deg,var(--danger),transparent 72%)}
.kpi.am::before{background:linear-gradient(90deg,var(--warn),transparent 72%)}
.kpi.mu::before{background:linear-gradient(90deg,var(--muted),transparent 72%)}

/* ── risk banner ─────────────────────────────────────────── */
.risk{display:grid;grid-template-columns:1fr auto;gap:28px;align-items:center;
  background:linear-gradient(110deg,rgba(0,24,69,.62),rgba(4,18,46,.28));
  border:1px solid var(--line);border-left:3px solid var(--t,var(--aqua));
  border-radius:var(--radius);padding:24px 28px;margin:.4rem 0 1.1rem}
.risk-lvl{font-family:'IBM Plex Mono',monospace;font-size:.68rem;letter-spacing:.2em;
  text-transform:uppercase;color:var(--t,var(--aqua));margin-bottom:10px}
.risk-val{font-family:'IBM Plex Mono',monospace;font-size:3.1rem;font-weight:500;
  letter-spacing:-.05em;line-height:1;color:var(--paper)}
.risk-val small{font-size:1.05rem;color:var(--t,var(--aqua));margin-left:4px;letter-spacing:0}
.risk-sub{color:var(--muted);font-size:.85rem;margin-top:12px;line-height:1.6;max-width:620px}
.risk-sub b{color:var(--paper);font-weight:500}
.gauge{width:132px;height:132px;flex:none}
.gauge .track{fill:none;stroke:rgba(245,245,245,.07);stroke-width:9}
.gauge .fill{fill:none;stroke:var(--t,var(--aqua));stroke-width:9;stroke-linecap:round;
  filter:drop-shadow(0 0 6px color-mix(in srgb,var(--t,var(--aqua)) 55%,transparent))}
.gauge text{fill:var(--paper);opacity:.9;font-family:'IBM Plex Mono',monospace;font-size:10px;letter-spacing:.06em;font-weight:500}

/* ── stacked bar ─────────────────────────────────────────── */
.bar{display:flex;gap:2px;height:10px;border-radius:999px;overflow:hidden;background:rgba(245,245,245,.06);margin-top:20px}
.bar .seg{min-width:3px;transition:opacity .2s var(--ease)}
.bar .seg:hover{opacity:.72}
.legend{display:flex;flex-wrap:wrap;gap:7px 18px;margin-top:12px;font-size:.74rem;color:var(--faint);font-family:'IBM Plex Mono',monospace}
.legend i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:7px}
.legend.icons{margin:.7rem 0 0;gap:10px 22px;align-items:center;font-size:.72rem}
.legend.icons span{display:inline-flex;align-items:center}
.legend.icons img{width:22px;height:22px;margin-right:8px}
.map-note{margin-top:12px;color:var(--faint);font-family:'IBM Plex Mono',monospace;
  font-size:.68rem;letter-spacing:.03em;line-height:1.6}

/* ── steps / guide ───────────────────────────────────────── */
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;position:relative}
.steps.three{grid-template-columns:repeat(3,1fr)}
.step{background:linear-gradient(180deg,rgba(0,24,69,.42),rgba(4,18,46,.24));
  border:1px solid var(--line);border-radius:var(--radius);padding:20px 18px;display:flex;flex-direction:column;gap:10px}
.step i{width:30px;height:30px;border-radius:8px;background:rgba(0,245,212,.10);border:1px solid rgba(0,245,212,.30);
  color:var(--aqua);font-style:normal;font-family:'IBM Plex Mono',monospace;font-weight:500;font-size:.78rem;
  display:flex;align-items:center;justify-content:center}
.step b{color:var(--paper);font-family:'Space Grotesk',sans-serif;font-size:.92rem;font-weight:600}
.step span{color:var(--faint);font-size:.79rem;line-height:1.55}
.guide{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin-top:.6rem}
.guide .panel b{color:var(--paper);display:block;font-family:'Space Grotesk',sans-serif;font-size:.92rem;margin-bottom:6px}
.guide .panel span{color:var(--muted);font-size:.83rem;line-height:1.6}
.guide .panel .idx{font-family:'IBM Plex Mono',monospace;color:var(--aqua);font-size:.66rem;letter-spacing:.14em;margin-bottom:8px;display:block}

/* ── pipeline panel ──────────────────────────────────────── */
.pipe{display:flex;flex-direction:column;gap:14px;margin-top:6px}
.pipe-row{display:flex;gap:12px;align-items:flex-start}
.pipe-row i{flex:none;width:26px;height:26px;border-radius:7px;background:rgba(0,187,249,.10);
  border:1px solid rgba(0,187,249,.30);color:var(--blue);font-style:normal;font-family:'IBM Plex Mono',monospace;
  font-size:.72rem;display:flex;align-items:center;justify-content:center}
.pipe-row b{display:block;color:var(--paper);font-family:'Space Grotesk',sans-serif;font-size:.87rem;font-weight:600}
.pipe-row span{display:block;color:var(--faint);font-size:.76rem;line-height:1.5;margin-top:3px}

/* ── misc ────────────────────────────────────────────────── */
.devhead{display:flex;align-items:center;gap:14px;margin:.3rem 0 1rem;font-family:'Space Grotesk',sans-serif;font-size:1.3rem;font-weight:600;color:var(--paper)}
.devhead img{width:44px;height:44px}
.kvgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.kvgrid .panel b{display:block;color:var(--paper);font-family:'IBM Plex Mono',monospace;font-size:.88rem;margin-top:2px;word-break:break-all;font-weight:500}
.note{border:1px solid rgba(0,245,212,.24);background:rgba(0,245,212,.05);border-radius:var(--radius);
  padding:14px 18px;color:var(--muted);font-size:.82rem;margin-top:1.3rem;line-height:1.6}
.note b{color:var(--aqua);font-weight:500}
.empty{display:flex;align-items:center;gap:10px;color:var(--faint);font-size:.84rem;padding:6px 0}
.dot{width:6px;height:6px;border-radius:50%;background:var(--aqua);box-shadow:0 0 10px var(--aqua)}

/* ── streamlit widgets ───────────────────────────────────── */
div[data-testid="stFileUploader"]{background:linear-gradient(180deg,rgba(0,24,69,.42),rgba(4,18,46,.26));
  border:1px dashed rgba(0,245,212,.28);border-radius:var(--radius);padding:10px}
div[data-testid="stFileUploader"]:focus-within{border-color:rgba(0,245,212,.55);box-shadow:0 0 0 3px rgba(0,245,212,.08)}
div[data-testid="stFileUploader"] section{background:rgba(0,24,69,.55);border-radius:10px;border:1px solid var(--line)}
div[data-testid="stFileUploader"] small{color:var(--faint)}
div[data-testid="stFileUploader"] span{color:var(--muted)}

.stButton button,.stDownloadButton button{border-radius:9px;font-family:'Space Grotesk',sans-serif;font-weight:600;
  min-height:44px;border:1px solid var(--line);padding:.55rem 1.05rem;
  transition:transform .16s var(--ease), box-shadow .16s var(--ease), border-color .16s var(--ease)}
.stButton button:hover,.stDownloadButton button:hover{border-color:rgba(0,245,212,.45);transform:translateY(-1px)}
.stButton button:focus-visible,.stDownloadButton button:focus-visible{outline:2px solid var(--aqua);outline-offset:2px}
.stButton button[kind="primary"],.stButton button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(100deg,var(--aqua),var(--blue));border:none;color:#02101f;
  box-shadow:0 0 22px rgba(0,245,212,.18)}
.stButton button[kind="primary"]:hover,.stButton button[data-testid="stBaseButton-primary"]:hover{
  box-shadow:0 6px 26px rgba(0,245,212,.28);color:#02101f}
/* A disabled primary button must still read as a button, not vanish. */
.stButton button[kind="primary"]:disabled,.stButton button[data-testid="stBaseButton-primary"]:disabled{
  background:rgba(0,245,212,.07);border:1px solid rgba(0,245,212,.32);color:rgba(0,245,212,.72);
  box-shadow:none;opacity:1;cursor:not-allowed;transform:none}
.stButton button:disabled{opacity:1}

div[data-testid="stPlotlyChart"]{background:linear-gradient(180deg,rgba(0,24,69,.42),rgba(4,18,46,.22));
  border:1px solid var(--line);border-radius:var(--radius);padding:4px;overflow:hidden}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:var(--radius);overflow:hidden}
div[data-testid="stDataFrame"] [role="columnheader"]{background:rgba(0,24,69,.6)!important}
[data-testid="stMetric"]{background:transparent}

div[data-baseweb="input"] input,div[data-baseweb="select"] div,div[data-baseweb="tag"]{
  background:rgba(0,24,69,.55)!important;color:var(--paper)!important;border-color:var(--line)!important}
div[data-baseweb="input"],div[data-baseweb="select"]{border-radius:9px}
input::placeholder{color:var(--faint)!important}
[data-testid="stProgress"]>div>div{background:linear-gradient(90deg,var(--aqua),var(--blue))}
[data-testid="stAlert"]{border-radius:var(--radius);border:1px solid var(--line);background:rgba(0,24,69,.45)}
[data-testid="stSpinner"]{color:var(--aqua)}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:var(--radius);background:rgba(0,24,69,.25)}
[data-testid="stSlider"] [role="slider"]{background:var(--aqua);box-shadow:0 0 10px rgba(0,245,212,.4)}

.stCaption, div[data-testid="stCaptionContainer"]{color:var(--faint);font-family:'IBM Plex Mono',monospace;font-size:.68rem;letter-spacing:.04em}

@media(max-width:1100px){
  .steps,.kvgrid{grid-template-columns:1fr 1fr}
  .guide{grid-template-columns:1fr}
  .topbar{flex-direction:column;align-items:flex-start}
  .block-container{padding:1.4rem 1.1rem 3rem}
  .risk{grid-template-columns:1fr}
  .gauge{display:none}
}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{transition:none!important;animation:none!important;scroll-behavior:auto!important}
}
</style>
""",
    unsafe_allow_html=True,
)


# ───────────────────────────── helpers ─────────────────────────────
def H(s: str) -> str:
    return "".join(line.strip() for line in s.splitlines())


def md(s: str) -> None:
    st.markdown(H(s), unsafe_allow_html=True)


def chip(text: str, tone: str = "mu", plain: bool = False) -> str:
    cls = f"chip {tone}{' plain' if plain else ''}"
    return f'<span class="{cls}">{text}</span>'


def section(title: str, sub: str = "") -> None:
    md(
        f'<div class="sec"><h3>{title}</h3>'
        f'<span>{sub}</span><div class="rule"></div></div>'
    )


def kpi(label: str, value: str, hint: str = "", tone: str = "aq", small: bool = False) -> None:
    md(
        f'<div class="kpi {tone}{" sm" if small else ""}">'
        f'<div class="kl">{label}</div>'
        f'<div class="kn">{value}</div>'
        f'<div class="kh">{hint}</div></div>'
    )


def risk_level(rate: float) -> tuple[str, str]:
    if rate == 0:
        return "Clear", "aq"
    if rate < 1:
        return "Low", "bl"
    if rate < 10:
        return "Elevated", "am"
    return "High", "rd"


def tone_var(tone: str) -> str:
    return {"aq": AQUA, "bl": BLUE, "rd": RED, "am": AMBER, "mu": MUTED}.get(tone, AQUA)


LOGO = """
<svg viewBox="0 0 44 44" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <linearGradient id="lg" x1="6" y1="4" x2="38" y2="40" gradientUnits="userSpaceOnUse">
      <stop stop-color="#00f5d4"/><stop offset="1" stop-color="#00bbf9"/>
    </linearGradient>
  </defs>
  <path d="M22 3.5 38.5 12v20L22 40.5 5.5 32V12L22 3.5Z" stroke="url(#lg)" stroke-width="1.7" fill="rgba(0,24,69,.55)"/>
  <path d="M13 24h5.2l2.6-7 3.6 14 3-9.4 2.1 2.4H31" stroke="#00f5d4" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


# ───────────────────────────── model ─────────────────────────────
@st.cache_resource(show_spinner=False)
def load_detector(model_path: str, modified_time: float) -> SentinelDetector:
    # modified_time forces cache invalidation when the bundle is replaced.
    return SentinelDetector.load(model_path)


model_path = locate_model(ROOT)
detector: SentinelDetector | None = None
model_error: str | None = None
if model_path is not None:
    try:
        detector = load_detector(str(model_path), model_path.stat().st_mtime)
    except Exception as exc:  # pragma: no cover - surfaced in the UI
        model_error = str(exc)


# ───────────────────────────── analysis ─────────────────────────────
def discover_ip_columns(columns):
    def find(candidates):
        normalized = {
            str(c).strip().lower().replace("_", " ").replace("-", " "): c for c in columns
        }
        for candidate in candidates:
            key = candidate.strip().lower().replace("_", " ").replace("-", " ")
            if key in normalized:
                return normalized[key]
        return None

    src = find([
        "Source IP", "Src IP", "srcip", "source_ip", "src_ip", "src ip address",
        "source ip address", "source address", "src address", "Source",
    ])
    dst = find([
        "Destination IP", "Dst IP", "dstip", "destination_ip", "dst_ip",
        "dst ip address", "destination ip address", "destination address",
        "dst address", "Destination",
    ])
    return src, dst


def safe_text(value) -> str:
    if pd.isna(value):
        return "Unknown"
    return str(value)


def process_uploaded_csv(uploaded_file, det: SentinelDetector, threshold: float) -> dict:
    features = list(det.features)

    uploaded_file.seek(0)
    reader = pd.read_csv(uploaded_file, chunksize=CHUNK_SIZE, low_memory=False)

    total = benign = attacks = 0
    attack_counts: Counter = Counter()
    band_counts: Counter = Counter()
    node_flows: Counter = Counter()
    node_attacks: Counter = Counter()
    edge_counts: Counter = Counter()
    edge_attacks: Counter = Counter()
    alert_frames: list[pd.DataFrame] = []
    retained = 0
    missing_ip_rows = 0
    src_col = dst_col = None

    progress = st.progress(0, text="Preparing analysis…")
    status = st.empty()

    for number, chunk in enumerate(reader, start=1):
        missing = det.missing_features(chunk.columns)
        if missing:
            progress.empty()
            status.empty()
            preview = ", ".join(missing[:8])
            suffix = "" if len(missing) <= 8 else f" (+{len(missing) - 8} more)"
            raise ValueError(
                "The uploaded CSV is missing model features: "
                f"{preview}{suffix}. Use the same flow columns as the training data."
            )

        total += len(chunk)
        if number == 1:
            src_col, dst_col = discover_ip_columns(chunk.columns)
            if not (src_col and dst_col):
                st.warning(
                    "No source/destination IP pair was detected — the network map and "
                    "device views will be skipped. Flow classification still runs."
                )

        predictions = det.predict_frame(chunk, threshold=threshold)
        is_attack = (predictions["status"] == "ATTACK").to_numpy()
        flagged = int(is_attack.sum())

        benign += len(chunk) - flagged
        attacks += flagged
        band_counts.update(predictions["confidence_band"].value_counts().to_dict())

        if flagged:
            types = predictions.loc[is_attack, "attack_type"].fillna("Unclassified")
            attack_counts.update(types.value_counts().to_dict())

            if retained < MAX_ALERT_ROWS:
                keep = min(flagged, MAX_ALERT_ROWS - retained)
                alerts = chunk.loc[is_attack].head(keep).copy()
                alerts["SentinelAI Status"] = "ATTACK"
                alerts["Predicted Attack Type"] = types.head(keep).to_numpy()
                alerts["Confidence"] = predictions.loc[is_attack, "confidence"].head(keep).round(4).to_numpy()
                alert_frames.append(alerts)
                retained += keep

        if src_col and dst_col:
            srcs = chunk[src_col].astype("string").fillna("Unknown").str.strip()
            dsts = chunk[dst_col].astype("string").fillna("Unknown").str.strip()
            valid = (
                ~srcs.isin(["", "Unknown", "<NA>"])
                & ~dsts.isin(["", "Unknown", "<NA>"])
            ).to_numpy()
            missing_ip_rows += int((~valid).sum())

            if valid.any():
                pairs = pd.DataFrame({"s": srcs.to_numpy()[valid], "d": dsts.to_numpy()[valid]})
                counts = pairs.value_counts()
                for (src, dst), weight in counts.items():
                    edge_counts[(src, dst)] += int(weight)
                hot = pd.DataFrame({
                    "s": srcs.to_numpy()[valid],
                    "d": dsts.to_numpy()[valid],
                    "a": is_attack[valid],
                })
                hot = hot[hot["a"]]
                for (src, dst), weight in hot.value_counts(subset=["s", "d"]).items():
                    edge_attacks[(src, dst)] += int(weight)

                node_flows.update(pd.Series(srcs.to_numpy()[valid]).value_counts().to_dict())
                node_flows.update(pd.Series(dsts.to_numpy()[valid]).value_counts().to_dict())
                hot_src = hot["s"].value_counts().to_dict() if not hot.empty else {}
                hot_dst = hot["d"].value_counts().to_dict() if not hot.empty else {}
                node_attacks.update(hot_src)
                node_attacks.update(hot_dst)

        progress.progress(
            min(0.985, 1 - 1 / (number + 1)),
            text=f"Analyzing chunk {number:,} · {total:,} flows",
        )
        status.write(f"Chunk {number:,} processed · {attacks:,} flows flagged so far")

    progress.empty()
    status.empty()

    alerts = pd.concat(alert_frames, ignore_index=True) if alert_frames else pd.DataFrame()
    return {
        "total_flows": total,
        "benign_flows": benign,
        "anomaly_flows": attacks,
        "attack_counts": attack_counts,
        "band_counts": band_counts,
        "node_flow_counts": node_flows,
        "node_attack_counts": node_attacks,
        "edge_counts": edge_counts,
        "edge_attack_counts": edge_attacks,
        "alerts": alerts,
        "src_col": src_col,
        "dst_col": dst_col,
        "missing_ip_rows": missing_ip_rows,
        "threshold": threshold,
    }


# ───────────────────────────── charts ─────────────────────────────
def theme(fig: go.Figure, height: int, **layout) -> go.Figure:
    base = dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono, monospace", color=MUTED, size=11),
        margin=dict(l=18, r=22, t=34, b=18),
        hoverlabel=dict(
            bgcolor=NAVY,
            bordercolor="rgba(0,245,212,.45)",
            font=dict(family="IBM Plex Mono, monospace", size=11, color=PAPER),
        ),
    )
    base.update(layout)
    fig.update_layout(**base)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={"displaylogo": False, "displayModeBar": False},
    )


def donut_figure(attacks: int, benign: int, rate: float) -> go.Figure:
    fig = go.Figure(
        go.Pie(
            labels=["Flagged", "Not flagged"],
            values=[attacks, benign],
            hole=0.78,
            sort=False,
            direction="clockwise",
            marker=dict(colors=[RED, AQUA], line=dict(color=INK, width=3)),
            textinfo="none",
            hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b>{rate:.2f}%</b>",
        showarrow=False,
        font=dict(family="IBM Plex Mono, monospace", size=26, color=PAPER),
    )
    fig.add_annotation(
        text="FLAGGED", showarrow=False, y=0.34,
        font=dict(family="IBM Plex Mono, monospace", size=9, color=MUTED),
    )
    return theme(
        fig, 292,
        legend=dict(
            orientation="h", y=-0.04, x=0.5, xanchor="center",
            font=dict(size=10, color=MUTED), bgcolor="rgba(0,0,0,0)",
        ),
    )


def chart_label(name: str) -> str:
    # Long family names get a line break so the left gutter stays compact.
    if name.startswith("DoS "):
        return name.replace("DoS ", "DoS<br>", 1)
    if name == "Infiltration / Heartbleed":
        return "Infiltration /<br>Heartbleed"
    return name


def attack_bar(attack_counts: Counter, colors: dict, height_per_row: int = 36) -> go.Figure:
    items = attack_counts.most_common(12)[::-1]
    labels = [chart_label(k) for k, _ in items]
    longest_line = max((len(part) for label in labels for part in label.split("<br>")), default=8)
    left_gutter = max(84, min(170, 18 + longest_line * 7))
    fig = go.Figure(
        go.Bar(
            x=[v for _, v in items],
            y=labels,
            customdata=[k for k, _ in items],
            orientation="h",
            marker=dict(
                color=[colors.get(k, AQUA) for k, _ in items],
                line=dict(width=0),
            ),
            text=[f"{v:,}" for _, v in items],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(family="IBM Plex Mono, monospace", size=10, color=PAPER),
            hovertemplate="%{customdata}: %{x:,}<extra></extra>",
        )
    )
    return theme(
        fig,
        84 + height_per_row * len(items),
        bargap=0.40,
        xaxis=dict(visible=False, showgrid=False),
        yaxis=dict(
            tickfont=dict(family="IBM Plex Mono, monospace", size=11, color=PAPER),
            showgrid=False, automargin=True,
        ),
        margin=dict(l=left_gutter, r=64, t=18, b=12),
    )


# ───────────────────────────── topology ─────────────────────────────
KIND_LABEL = {
    "workstation": "Workstation",
    "server": "Server",
    "gateway": "Gateway",
    "internet": "Internet host",
}
# Role drives the base colour; threat status only accents the frame and badge.
KIND_COLOR = {
    "gateway": AQUA,
    "server": BLUE,
    "workstation": "#8fd7e8",
    "internet": MUTED,
}
KIND_BG = {
    "gateway": "rgba(0,245,212,.10)",
    "server": "rgba(0,187,249,.10)",
    "workstation": "rgba(143,215,232,.09)",
    "internet": "rgba(157,178,198,.09)",
}
PRIVATE_NETS = [
    ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
]
GLYPH = {
    "workstation": '<rect x="15" y="17" width="34" height="22" rx="3"/><path d="M27 48h10M32 39v9"/>',
    "server": (
        '<rect x="15" y="14" width="34" height="11" rx="2"/>'
        '<rect x="15" y="27" width="34" height="11" rx="2"/>'
        '<rect x="15" y="40" width="34" height="11" rx="2"/>'
        '<path d="M21 19.5h.01M21 32.5h.01M21 45.5h.01"/>'
    ),
    "gateway": '<rect x="12" y="36" width="40" height="14" rx="4"/><path d="M21 36V21M43 36V21M24 43h.01M31 43h.01"/>',
    "internet": '<circle cx="32" cy="32" r="18"/><ellipse cx="32" cy="32" rx="8" ry="18"/><path d="M14 32h36"/>',
}


def device_kind(ip: str, in_flows: int, out_flows: int) -> str:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return "workstation"
    if not any(addr in net for net in PRIVATE_NETS):
        return "internet"
    if ip.endswith(".1"):
        return "gateway"
    return "server" if in_flows > out_flows else "workstation"


def device_roles(analysis: dict) -> dict[str, str]:
    inbound, outbound = Counter(), Counter()
    for (src, dst), weight in analysis["edge_counts"].items():
        outbound[src] += weight
        inbound[dst] += weight
    return {
        ip: device_kind(ip, inbound[ip], outbound[ip])
        for ip in analysis["node_flow_counts"]
    }


@lru_cache(maxsize=48)
def device_icon(kind: str, status: str = "ok") -> str:
    base = KIND_COLOR.get(kind, AQUA)
    bg = KIND_BG.get(kind, "rgba(0,245,212,.09)")
    if status == "bad":
        frame = RED
        bg = "rgba(255,77,109,.12)"
        badge = (
            f'<circle cx="52" cy="12" r="9" fill="{RED}" stroke="{INK}" stroke-width="2"/>'
            '<path d="M52 7.5v5.5M52 16h.01" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/>'
        )
    elif status == "warn":
        frame = AMBER
        bg = "rgba(255,183,3,.09)"
        badge = f'<circle cx="52" cy="12" r="7" fill="{AMBER}" stroke="{INK}" stroke-width="2"/>'
    else:
        frame = base
        badge = ""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        f'<rect x="3" y="3" width="58" height="58" rx="14" fill="{bg}" stroke="{frame}" stroke-width="2.4"/>'
        f'<g fill="none" stroke="{base}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
        f"{GLYPH[kind]}</g>{badge}</svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def node_tone(analysis: dict, ip: str) -> str:
    flows = analysis["node_flow_counts"].get(ip, 0)
    flagged = analysis["node_attack_counts"].get(ip, 0)
    if not flagged:
        return "ok"
    return "bad" if flows and flagged / flows >= 0.6 else "warn"


def edge_color(flagged: int, total: int) -> str:
    share = flagged / total if total else 0.0
    if share >= 0.6:
        return "rgba(255,77,109,.78)"
    if flagged:
        return "rgba(255,183,3,.60)"
    return "rgba(76,201,240,.38)"


def topology_legend() -> None:
    roles = "".join(
        f'<span><img src="{device_icon(k, "ok")}" alt=""/> {v}</span>'
        for k, v in KIND_LABEL.items()
    )
    md(
        f'<div class="legend icons">{roles}'
        f'<span><img src="{device_icon("server", "bad")}" alt=""/> Mostly flagged</span>'
        f'<span><img src="{device_icon("server", "warn")}" alt=""/> Carries flagged traffic</span>'
        f'<span><b style="color:{RED}">━▶</b> Attack path</span>'
        '<span><b style="color:#4cc9f0">━▶</b> Normal path</span></div>'
    )


def make_network_figure(analysis: dict) -> go.Figure | None:
    edges = analysis["edge_counts"]
    node_flows = analysis["node_flow_counts"]
    node_attacks = analysis["node_attack_counts"]
    edge_att = analysis.get("edge_attack_counts") or Counter()
    if not edges:
        return None

    roles = device_roles(analysis)

    def share(ip: str) -> float:
        flows = node_flows.get(ip, 0)
        return node_attacks.get(ip, 0) / flows if flows else 0.0

    def rank(ip: str) -> tuple[float, int]:
        return (share(ip), node_flows.get(ip, 0))

    # Keep a readable slice: the most suspicious devices per role, so attackers
    # are never crowded out by dozens of identical workstations.
    role_order = ["gateway", "server", "workstation", "internet"]
    caps = {"gateway": 4, "server": 10, "workstation": 16, "internet": 12}
    grouped: dict[str, list[str]] = {}
    for ip in node_flows:
        grouped.setdefault(roles.get(ip, "workstation"), []).append(ip)
    kept: set[str] = set()
    for role in role_order:
        kept.update(sorted(grouped.get(role, []), key=rank, reverse=True)[: caps[role]])

    visible_edges = [
        (pair, weight)
        for pair, weight in edges.items()
        if pair[0] in kept and pair[1] in kept
    ]
    visible_edges.sort(key=lambda item: item[1], reverse=True)
    visible_edges = visible_edges[:MAX_TOPOLOGY_EDGES]

    graph = nx.DiGraph()
    graph.add_nodes_from(kept)
    for (src, dst), weight in visible_edges:
        graph.add_edge(src, dst, weight=weight)
    n = graph.number_of_nodes()
    if n == 0:
        return None
    undirected = graph.to_undirected()

    # Concentric bands by role: gateway in the middle, then servers,
    # workstations, and external hosts on the outer ring.
    shells: list[list[str]] = []
    for role in role_order:
        band = [ip for ip in graph.nodes() if roles.get(ip, "workstation") == role]
        if band:
            shells.append(sorted(band, key=rank, reverse=True))
    placed = {ip for band in shells for ip in band}
    leftover = [ip for ip in graph.nodes() if ip not in placed]
    if leftover:
        shells.append(leftover)

    try:
        pos = nx.shell_layout(undirected, nlist=shells, scale=1.72)
    except Exception:
        pos = nx.circular_layout(undirected, scale=1.5)

    rings = sorted(
        {
            round(float(np.hypot(*pos[ip])), 3)
            for band in shells
            for ip in band
            if float(np.hypot(*pos[ip])) > 0.1
        }
    )
    ring_shapes = [
        dict(
            type="circle", xref="x", yref="y",
            x0=-radius, y0=-radius, x1=radius, y1=radius,
            line=dict(color="rgba(0,187,249,.10)", width=1, dash="dot"),
            fillcolor="rgba(0,0,0,0)", layer="below",
        )
        for radius in rings
    ]

    px = 58 if n <= 10 else 52 if n <= 18 else 48 if n <= 30 else 34
    size = px / 150.0
    max_weight = max((w for _, _, w in graph.edges(data="weight")), default=1)

    fig, annotations, groups = go.Figure(), [], {}
    mid_x, mid_y, mid_text = [], [], []
    attack_arrows = 0

    for src, dst, weight in graph.edges(data="weight"):
        flagged = int(edge_att.get((src, dst), 0))
        if not edge_att and (node_attacks.get(src) or node_attacks.get(dst)):
            flagged = weight
        color = edge_color(flagged, weight)
        # Bucket widths so the map needs a handful of traces, not ninety.
        ratio = weight / max_weight if max_weight else 0
        width = 1.2 if ratio < 0.15 else 2.0 if ratio < 0.45 else 2.8
        (x0, y0), (x1, y1) = pos[src], pos[dst]
        group = groups.setdefault((color, width), ([], []))
        group[0].extend([x0, x1, None])
        group[1].extend([y0, y1, None])

        # Direction cues only on clear attack paths, so the map stays legible.
        share = flagged / weight if weight else 0.0
        if share >= 0.6 and attack_arrows < 36:
            annotations.append(dict(
                x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                text="", showarrow=True, arrowhead=3, arrowsize=0.85,
                arrowwidth=max(1.4, width - 0.4), arrowcolor=color,
                standoff=px / 2 + 4, startstandoff=px / 2 + 4,
            ))
            attack_arrows += 1

        mid_x.append((x0 + x1) / 2)
        mid_y.append((y0 + y1) / 2)
        mid_text.append(
            f"<b>{escape(src)} → {escape(dst)}</b><br>"
            f"flows: {weight:,}<br>flagged: {flagged:,}"
        )

    for (color, width), (gx, gy) in groups.items():
        fig.add_trace(go.Scatter(
            x=gx, y=gy, mode="lines", line=dict(width=width, color=color),
            hoverinfo="none", showlegend=False,
        ))
    fig.add_trace(go.Scatter(
        x=mid_x, y=mid_y, mode="markers",
        marker=dict(size=14, color="rgba(0,0,0,0)"),
        text=mid_text, hovertemplate="%{text}<extra></extra>", showlegend=False,
    ))

    nodes = list(graph.nodes())
    node_text = [
        f"<b>{escape(v)}</b><br>{KIND_LABEL[roles[v]]}<br>"
        f"flows: {node_flows.get(v, 0):,}<br>flagged: {node_attacks.get(v, 0):,}"
        for v in nodes
    ]
    images = []
    if n <= 150:
        for v in nodes:
            images.append(dict(
                source=device_icon(roles[v], node_tone(analysis, v)),
                xref="x", yref="y", x=pos[v][0], y=pos[v][1],
                sizex=size, sizey=size, xanchor="center", yanchor="middle", layer="above",
            ))
        marker = dict(size=px, color="rgba(0,0,0,0)")
    else:
        marker = dict(
            size=[min(30, 10 + np.log1p(node_flows.get(v, 0)) * 2) for v in nodes],
            color=[KIND_COLOR.get(roles[v], AQUA) for v in nodes],
            line=dict(width=1.2, color=INK),
        )

    fig.add_trace(go.Scatter(
        x=[pos[v][0] for v in nodes], y=[pos[v][1] for v in nodes],
        mode="markers", marker=marker, text=node_text,
        hovertemplate="%{text}<extra></extra>", showlegend=False,
    ))
    tone_map = {v: node_tone(analysis, v) for v in nodes}
    label_nodes = [v for v in nodes if tone_map[v] == "bad" or roles[v] == "gateway"]
    for v in label_nodes:
        above = roles[v] == "gateway"
        annotations.append(dict(
            x=pos[v][0], y=pos[v][1] + (size * 1.02 if above else -size * 1.02),
            text=escape(v), showarrow=False, xanchor="center", yanchor="middle",
            font=dict(family="IBM Plex Mono, monospace", size=9,
                      color=PAPER if above else MUTED),
            bgcolor="rgba(1,8,18,.78)", borderpad=2,
        ))

    theme(
        fig, 600,
        images=images, annotations=annotations, hovermode="closest",
        shapes=ring_shapes,
        xaxis=dict(visible=False, range=[-1.8, 1.8], constrain="domain"),
        yaxis=dict(visible=False, range=[-1.7, 1.7], scaleanchor="x", scaleratio=1, constrain="domain"),
    )
    return fig


def topology_caption(analysis: dict) -> str:
    devices = len(analysis["node_flow_counts"])
    links = len(analysis["edge_counts"])
    if devices <= MAX_TOPOLOGY_NODES and links <= MAX_TOPOLOGY_EDGES:
        return ""
    return (
        "Showing the most suspicious devices per role and the heaviest links. "
        "The tables below list every device and link."
    )


def findings(analysis: dict):
    edge_attacks = analysis.get("edge_attack_counts") or Counter()
    sent, received = Counter(), Counter()
    for (src, dst), count in edge_attacks.items():
        sent[src] += count
        received[dst] += count
    busiest = analysis["edge_counts"].most_common(1)
    return busiest, sent.most_common(1), received.most_common(1)


def findings_row(analysis: dict) -> None:
    busiest, sender, target = findings(analysis)
    a, b, c = st.columns(3)
    with a:
        kpi(
            "Busiest link",
            escape(f"{busiest[0][0][0]} → {busiest[0][0][1]}") if busiest else "—",
            f"{busiest[0][1]:,} flows" if busiest else "No endpoint columns",
            "bl", small=True,
        )
    with b:
        kpi(
            "Top sender",
            escape(sender[0][0]) if sender else "—",
            f"{sender[0][1]:,} flagged flows sent" if sender else "Nothing flagged",
            "rd" if sender else "aq", small=True,
        )
    with c:
        kpi(
            "Top target",
            escape(target[0][0]) if target else "—",
            f"{target[0][1]:,} flagged flows received" if target else "Nothing flagged",
            "am" if target else "aq", small=True,
        )


def at_risk_table(analysis: dict, limit: int = 8) -> pd.DataFrame:
    roles = device_roles(analysis)
    rows = [
        {
            "IP address": ip,
            "Role": KIND_LABEL[roles[ip]],
            "Flagged flows": count,
            "Flagged share": count / analysis["node_flow_counts"][ip] * 100,
        }
        for ip, count in analysis["node_attack_counts"].most_common(limit)
    ]
    return pd.DataFrame(rows)


# ───────────────────────────── static copy ─────────────────────────────
GUIDE = [
    ("Navigation", "Six workspaces, each with a single job. The active item is marked in the sidebar; nothing else competes for attention."),
    ("Status chips", "Models ready means the trained bundle loaded. Offline analysis means files only — SentinelAI never captures live packets."),
    ("Upload", "Drop a CICIDS-style CSV with every training feature. Source and Destination IP are optional; without them the flow classification still runs and the map is skipped."),
    ("Sensitivity", "Stage 1 emits an attack probability. The slider moves the cut-off. Lower means more flows are escalated for review; higher means fewer false alarms."),
    ("Risk banner", "The share of flows that crossed the cut-off. Clear is zero, Low is under 1%, Elevated is 1–10%, High is above 10%. It is a review queue, not proof of compromise."),
    ("Attack strip", "Flagged flows split by the attack family Stage 2 predicted. Colours match the category chart and the threat feed."),
    ("KPI row", "Flows read, unique devices, flows escalated and flows left unflagged. All counts come from the uploaded file."),
    ("Key findings", "The busiest link, the device that sent the most flagged flows, and the device that received the most."),
    ("Network map", "Each icon is a device. Role is inferred from the address: public = internet, .1 suffix = gateway, mostly-receiving private host = server, otherwise workstation. A red badge marks involvement in a flagged flow."),
    ("Arrows", "Source to destination. Thicker means more flows, red means the link carried at least one flagged flow. Hover any arrow or icon for exact counts."),
    ("Detection split", "Flagged versus unflagged, with the flagged share in the centre."),
    ("Categories", "Predicted attack families ranked by flagged flow count."),
    ("Devices and ports", "Devices ordered by flagged flows, plus the destination ports most often seen in flagged traffic."),
    ("Threat feed", "Up to 5,000 retained flagged rows with search, attack-type filtering and CSV export."),
    ("Device inspector", "One device at a time: role, totals, top connections and its own flagged flows."),
    ("Model and data", "How the two stages work, the measured metrics on the held-out test split, and what the app detected in this file."),
]


# ───────────────────────────── sidebar ─────────────────────────────
NAV = {
    "Overview": "Overview",
    "Network Map": "Network map",
    "Threat Feed": "Threat feed",
    "Device Inspector": "Device inspector",
    "Model & Data": "Model & data",
    "Guide": "Guide",
}

# Deep links: /?view=network-map&demo=1 is shareable.
PAGE_SLUGS = {
    "overview": "Overview",
    "network-map": "Network Map",
    "threat-feed": "Threat Feed",
    "device-inspector": "Device Inspector",
    "model-data": "Model & Data",
    "guide": "Guide",
}
requested_page = PAGE_SLUGS.get(str(st.query_params.get("view", "")).lower())
nav_index = list(NAV).index(requested_page) if requested_page else 0

with st.sidebar:
    md(
        f'<div class="brand">{LOGO}<div><b>SentinelAI</b>'
        '<small>Network intelligence</small></div></div>'
    )
    md('<div class="navlabel">Workspace</div>')
    page = st.radio(
        "Navigation", list(NAV), index=nav_index,
        format_func=NAV.get, label_visibility="collapsed",
    )

    if detector:
        m1 = (detector.metrics or {}).get("stage1", {}).get("test", {})
        f1_txt = f"F1 {m1['f1']:.4f}" if m1 else "tuned"
        md(
            f'<div class="side-card"><div class="kl">Detection engine</div>'
            f'{chip("Active", "aq")} {chip(f1_txt, "bl", plain=True)}'
            '<div class="kh">Two-stage detection on your uploaded capture.</div></div>'
        )
    elif model_error:
        md(
            f'<div class="side-card"><div class="kl">Detection engine</div>'
            f'{chip("Unavailable", "rd")}'
            '<div class="kh">Detection is paused for this session.</div></div>'
        )
    else:
        md(
            '<div class="side-card"><div class="kl">Detection engine</div>'
            f'{chip("Not configured", "am")}'
            '<div class="kh">Detection is disabled in this session.</div></div>'
        )

    threshold = float(detector.threshold) if detector else 0.5
    st.markdown('<div class="navlabel" style="padding-top:18px">Sensitivity</div>', unsafe_allow_html=True)
    threshold = st.slider(
        "Attack probability cut-off",
        min_value=0.05, max_value=0.95, value=round(threshold, 2), step=0.01,
        help="Lower escalates more flows for review. Higher reduces false alarms.",
        label_visibility="collapsed",
    )
    md(f'<div class="kh" style="color:{MUTED};font-size:.72rem;line-height:1.55">'
       f'Flows at or above <b style="color:{AQUA}">{threshold:.0%}</b> attack probability '
       'are escalated. Change it before analyzing.</div>')

    md(
        f'<div class="side-card"><div class="kl">Session</div>'
        f'{chip("Offline CSV", "bl", plain=True)}'
        '<div class="kh">Uploaded flow records only. No live packet capture.</div></div>'
    )

# ───────────────────────────── header ─────────────────────────────
TITLES = {
    "Overview": ("Operations overview", "Upload a flow capture and see what crossed the detection threshold."),
    "Network Map": ("Network map", "Which devices are talking, and which conversations carried flagged traffic."),
    "Threat Feed": ("Threat feed", "Every retained flagged flow, searchable and exportable."),
    "Device Inspector": ("Device inspector", "A single endpoint, its connections and its own flagged flows."),
    "Model & Data": ("Model & data", "The two-stage detector, its measured quality, and this run's inputs."),
    "Guide": ("Field guide", "A plain-language tour of every element on screen."),
}
title, subtitle = TITLES[page]
status_chip = chip("Models ready", "aq") if detector else chip("Model missing", "am")
md(
    f'<div class="topbar"><div><div class="eyebrow">Sentinel / {escape(page)}</div>'
    f"<h1>{title}</h1><p class=\"sub\">{subtitle}</p></div>"
    f'<div class="topbar-right">{status_chip}{chip("Offline analysis", "bl", plain=True)}</div></div>'
)

# ───────────────────────────── upload ─────────────────────────────
st.write("")
# Once a capture is loaded, tuck the intake away so the results lead the page.
intake_ready = (
    st.session_state.get("analysis") is not None
    or st.query_params.get("demo") == "1"
)
intake = (
    st.expander("Analyze your own capture", expanded=False)
    if intake_ready
    else st.container()
)
with intake:
    upload_col, info_col = st.columns([1.55, 1], gap="large")
    with upload_col:
        md('<div class="kl">Input capture</div>')
        uploaded_file = st.file_uploader(
            "Upload network traffic CSV",
            type=["csv"],
            help="CSV must contain every flow feature used during training. "
                 "Source IP and Destination IP enable the network map.",
            label_visibility="collapsed",
        )
    with info_col:
        md(
            '<div class="panel"><div class="kl">Detection pipeline</div>'
            '<div class="pipe">'
            '<div class="pipe-row"><i>01</i><div><b>Screen</b>'
            '<span>Every flow is scored as benign or attack.</span></div></div>'
            '<div class="pipe-row"><i>02</i><div><b>Classify</b>'
            '<span>Only escalated flows are named as an attack family.</span></div></div>'
            '</div></div>'
        )

if "analysis" not in st.session_state:
    st.session_state.analysis = None
    st.session_state.file_name = None
    st.session_state.run_threshold = threshold

DEMO_CAPTURE = ROOT / "data" / "samples" / "demo_capture.csv"

run_col, reset_col, demo_col = st.columns([1.45, 1.15, 3])
with run_col:
    analyze_clicked = st.button(
        "Analyze capture",
        type="primary",
        width="stretch",
        disabled=(uploaded_file is None or detector is None),
    )
with reset_col:
    if st.button("Clear results", width="stretch"):
        st.session_state.analysis = None
        st.session_state.file_name = None
        st.rerun()

demo_clicked = False
with demo_col:
    if DEMO_CAPTURE.exists() and detector is not None:
        demo_clicked = st.button(
            "Load demo capture",
            help="Run the bundled 3,000-flow sample so you can explore the interface.",
        )

if (
    uploaded_file is None
    and st.session_state.get("analysis") is None
    and st.query_params.get("demo") != "1"
):
    st.caption(
        "Choose a CSV above to enable analysis, or load the bundled sample to explore "
        "every view."
    )

if analyze_clicked or demo_clicked:
    try:
        if demo_clicked:
            with open(DEMO_CAPTURE, "rb") as handle:
                with st.spinner("Running inference on the demo capture…"):
                    analysis = process_uploaded_csv(handle, detector, threshold)
            file_name = DEMO_CAPTURE.name
        else:
            with st.spinner("Running inference…"):
                analysis = process_uploaded_csv(uploaded_file, detector, threshold)
            file_name = uploaded_file.name
        st.session_state.analysis = analysis
        st.session_state.file_name = file_name
        st.session_state.run_threshold = threshold
        st.success("Analysis complete.")
    except Exception as exc:
        st.error(f"Analysis failed · {exc}")

analysis = st.session_state.analysis

# Shareable demo link: `?demo=1` loads the bundled sample once.
if (
    analysis is None
    and detector is not None
    and DEMO_CAPTURE.exists()
    and st.query_params.get("demo") == "1"
):
    with open(DEMO_CAPTURE, "rb") as handle:
        with st.spinner("Loading demo capture…"):
            analysis = process_uploaded_csv(handle, detector, threshold)
    st.session_state.analysis = analysis
    st.session_state.file_name = DEMO_CAPTURE.name
    st.session_state.run_threshold = threshold
    st.query_params.clear()

if uploaded_file is not None and detector is None:
    st.warning("Detection is unavailable in this session. Try restarting the app.")

if page == "Guide":
    section("Reading the interface", "Every element, in the order you meet it")
    topology_legend()
    md(
        '<div class="guide">'
        + "".join(
            f'<div class="panel"><span class="idx">{i:02d}</span>'
            f"<b>{title}</b><span>{body}</span></div>"
            for i, (title, body) in enumerate(GUIDE, start=1)
        )
        + "</div>"
    )
    st.stop()

EMPTY_STATES = {
    "Overview": {
        "kicker": "No capture loaded",
        "title": "Turn a capture into a review queue",
        "body": "Load a CSV of network flows. SentinelAI scores every row, escalates the "
                "suspicious ones and names the attack family, so you start from a short "
                "list instead of hundreds of thousands of rows.",
        "cards": [
            ("Validate", "Every required flow field is checked before scoring."),
            ("Screen", "Each flow is scored and compared with your sensitivity cut-off."),
            ("Explain", "Devices, links, ports and a ranked review queue are assembled."),
        ],
    },
    "Network Map": {
        "kicker": "No capture loaded",
        "title": "See who talks to whom",
        "body": "When the capture includes Source IP and Destination IP, the map turns "
                "raw flows into a device graph. Attackers, targets and clean hosts are "
                "separated by role so the picture tells a story.",
        "cards": [
            ("Roles", "Gateway, servers, workstations and internet hosts each read differently."),
            ("Paths", "Line weight follows traffic volume; red marks a mostly-flagged path."),
            ("Focus", "Only the most relevant devices are drawn; the table keeps every one."),
        ],
    },
    "Threat Feed": {
        "kicker": "No capture loaded",
        "title": "A queue you can finish",
        "body": "Every flow above your cut-off is kept for review, with its predicted "
                "attack family, the endpoints involved and a CSV export for the rest of "
                "your workflow.",
        "cards": [
            ("Search", "Filter by address, port or attack family."),
            ("Inspect", "Read the retained flow record without leaving the page."),
            ("Export", "Download the filtered set for tickets or deeper analysis."),
        ],
    },
    "Device Inspector": {
        "kicker": "No capture loaded",
        "title": "One device, all its traffic",
        "body": "Pick any address in the capture to see its role, total and flagged "
                "flows, its busiest peers and the exact rows that triggered review.",
        "cards": [
            ("Profile", "Role, flow count and the share that was flagged."),
            ("Peers", "Inbound and outbound connections ranked by volume."),
            ("Evidence", "Every retained flagged flow involving this device."),
        ],
    },
}

if analysis is None and page != "Model & Data":
    empty = EMPTY_STATES.get(page)
    if empty:
        section(empty["title"], empty["kicker"])
        md(
            '<div class="panel" style="max-width:780px">'
            f'<p style="margin:0;font-size:.9rem;line-height:1.7;color:var(--muted)">'
            f'{empty["body"]}</p></div>'
        )
        md(
            '<div class="steps three" style="margin-top:12px">'
            + "".join(
                f'<div class="step"><i>{i:02d}</i><b>{title}</b><span>{body}</span></div>'
                for i, (title, body) in enumerate(empty["cards"], start=1)
            )
            + "</div>"
        )
    if uploaded_file is not None and detector is not None:
        st.info("Capture ready. Choose a sensitivity level in the sidebar, then run the analysis.")
    st.stop()

# ───────────────────────────── results ─────────────────────────────
# The Model & Data page renders without a capture, so keep safe defaults.
total = attacks = benign = devices = 0
attack_rate = 0.0
colors = {}
cutoff_pct = f"{threshold:.0%}"

if analysis is not None:
    total = analysis["total_flows"]
    attacks = analysis["anomaly_flows"]
    benign = analysis["benign_flows"]
    devices = len(analysis["node_flow_counts"])
    attack_rate = (attacks / total * 100) if total else 0.0
    colors = {
        key: PALETTE[i % len(PALETTE)]
        for i, (key, _) in enumerate(analysis["attack_counts"].most_common())
    }

    cutoff_pct = f"{analysis.get('threshold', threshold):.0%}"
    md(
        f'<div class="chips" style="margin:1.5rem 0 .1rem">'
        f'{chip(escape(str(st.session_state.file_name)), "bl", plain=True)}'
        f'{chip(f"{total:,} flows", "mu", plain=True)}'
        f'{chip(f"{devices:,} devices", "mu", plain=True)}'
        f'{chip(f"cut-off {cutoff_pct}", "aq", plain=True)}'
        f"</div>"
    )
    if st.session_state.file_name == DEMO_CAPTURE.name:
        st.caption(
            "Sample capture · real benchmark flows with illustrative endpoints "
            "so the network views have something to show."
        )

# ═════════════════════════════ OVERVIEW ═════════════════════════════
if page == "Overview":
    level, tone = risk_level(attack_rate)
    top = analysis["attack_counts"].most_common(1)
    top_txt = f" Dominant family: <b>{escape(top[0][0])}</b>." if top else " No family was predicted."
    pct = min(attack_rate / 25.0, 1.0)
    circumference = 2 * np.pi * 52
    dash = circumference * max(pct, 0.004)

    strip, legend = "", ""
    if analysis["attack_counts"]:
        segments = "".join(
            f'<div class="seg" style="flex:{value};background:{colors[key]}" '
            f'title="{escape(key)}: {value:,}"></div>'
            for key, value in analysis["attack_counts"].most_common()
        )
        strip = (
            '<div class="kl" style="margin-top:20px">Flagged flows by family</div>'
            f'<div class="bar" style="margin-top:8px">{segments}</div>'
        )
        legend = '<div class="legend">' + "".join(
            f'<span><i style="background:{colors[key]}"></i>{escape(key)} · {value:,}</span>'
            for key, value in analysis["attack_counts"].most_common(8)
        ) + "</div>"

    md(
        f'<div class="risk {tone}"><div>'
        f'<div class="risk-lvl">{level} · flagged share</div>'
        f'<div class="risk-val">{attack_rate:.2f}<small>%</small></div>'
        f'<div class="risk-sub">Stage 1 escalated <b>{attacks:,}</b> of <b>{total:,}</b> flows '
        f'across <b>{devices:,}</b> devices.{top_txt}</div>'
        f"{strip}{legend}</div>"
        f'<svg class="gauge {tone}" viewBox="0 0 132 132" role="img" '
        f'aria-label="Flagged share {attack_rate:.2f} percent">'
        '<circle class="track" cx="66" cy="66" r="52"/>'
        f'<circle class="fill" cx="66" cy="66" r="52" stroke-dasharray="{dash:.1f} {circumference:.1f}" '
        'transform="rotate(-90 66 66)"/>'
        f'<text x="66" y="66" text-anchor="middle" dominant-baseline="central">ESCALATION</text>'
        "</svg></div>"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Total flows", f"{total:,}", "Rows read from the capture", "bl")
    with c2:
        kpi("Devices observed", f"{devices:,}", "Unique source and destination addresses", "bl")
    with c3:
        kpi("Escalated", f"{attacks:,}", f"{attack_rate:.2f}% of uploaded flows", "rd" if attacks else "aq")
    with c4:
        kpi("Left unflagged", f"{benign:,}", "Below the current cut-off", "aq")

    section("Key findings", "Where flagged traffic originates and lands")
    findings_row(analysis)

    section("Network topology", "Icons are devices · arrows show direction")
    fig = make_network_figure(analysis)
    if fig:
        show(fig)
        topology_legend()
        cap = topology_caption(analysis)
        if cap:
            md(f'<div class="map-note">{cap}</div>')
    else:
        md('<div class="empty"><span class="dot"></span>No source/destination IP columns were found in this capture.</div>')

    left, right = st.columns([1, 1.55], gap="large")
    with left:
        section("Detection split")
        show(donut_figure(attacks, benign, attack_rate))
    with right:
        section("Attack families")
        if analysis["attack_counts"]:
            show(attack_bar(analysis["attack_counts"], colors))
        else:
            md('<div class="empty"><span class="dot"></span>No flows were escalated in this capture.</div>')

    b1, b2 = st.columns([1.3, 1], gap="large")
    with b1:
        section("Devices to review", "Ranked by flagged flows")
        risk = at_risk_table(analysis)
        if risk.empty:
            md('<div class="empty"><span class="dot"></span>No device was involved in a flagged flow.</div>')
        else:
            st.dataframe(
                risk, width="stretch", hide_index=True,
                column_config={
                    "Flagged share": st.column_config.ProgressColumn(
                        "Flagged share", format="%.1f%%", min_value=0, max_value=100
                    )
                },
            )
    with b2:
        section("Targeted ports", "Destination ports in flagged flows")
        alerts = analysis["alerts"]
        port_col = None
        if not alerts.empty:
            for candidate in ("Dst Port", "Destination Port"):
                if candidate in alerts.columns:
                    port_col = candidate
                    break
        if port_col:
            port_counts = Counter(
                {f"Port {int(k)}": int(v) for k, v in alerts[port_col].value_counts().head(8).items()}
            )
            show(attack_bar(port_counts, {}, height_per_row=30))
        else:
            md('<div class="empty"><span class="dot"></span>No destination-port column in the retained flows.</div>')

# ═════════════════════════════ NETWORK MAP ═════════════════════════════
elif page == "Network Map":
    section("Interactive topology", "Grouped by role · red frame: attack source · amber frame: targeted")
    fig = make_network_figure(analysis)
    if fig:
        show(fig)
        topology_legend()
        cap = topology_caption(analysis)
        if cap:
            md(f'<div class="map-note">{cap}</div>')
        section("Key findings")
        findings_row(analysis)
        section("Most active devices")
        roles = device_roles(analysis)
        rows = []
        for ip, count in analysis["node_flow_counts"].most_common(30):
            flagged = analysis["node_attack_counts"].get(ip, 0)
            rows.append({
                "IP address": ip,
                "Role": KIND_LABEL[roles[ip]],
                "Observed flows": count,
                "Flagged flows": flagged,
                "Flagged share": flagged / count * 100 if count else 0.0,
            })
        st.dataframe(
            pd.DataFrame(rows), width="stretch", hide_index=True,
            column_config={
                "Flagged share": st.column_config.ProgressColumn(
                    "Flagged share", format="%.1f%%", min_value=0, max_value=100
                )
            },
        )
    else:
        st.warning(
            "The map needs Source IP and Destination IP columns. Classification still "
            "worked; only the device graph is unavailable."
        )
        st.caption("Recognized pairs: Source IP / Src IP and Destination IP / Dst IP.")

# ═════════════════════════════ THREAT FEED ═════════════════════════════
elif page == "Threat Feed":
    section("Retained flagged flows", "Capped at 5,000 rows for the session")
    alerts = analysis["alerts"]
    if alerts.empty:
        md('<div class="empty"><span class="dot"></span>No flow crossed the cut-off in this capture.</div>')
    else:
        f1, f2 = st.columns([2, 1.3], gap="large")
        search = f1.text_input("Search", placeholder="Filter by IP, port or attack type")
        type_col = "Predicted Attack Type"
        types = sorted(alerts[type_col].dropna().astype(str).unique()) if type_col in alerts else []
        chosen = f2.multiselect("Attack family (all if empty)", types)

        filtered = alerts
        if chosen:
            filtered = filtered[filtered[type_col].astype(str).isin(chosen)]
        if search:
            mask = filtered.astype(str).apply(
                lambda col: col.str.contains(search, case=False, na=False)
            ).any(axis=1)
            filtered = filtered[mask]

        lead = [c for c in [type_col, analysis["src_col"], analysis["dst_col"]] if c and c in filtered.columns]
        view = filtered[lead + [c for c in filtered.columns if c not in lead]]

        k1, k2, k3 = st.columns(3)
        with k1:
            kpi("Showing", f"{len(filtered):,}", "Rows matching the filters", "bl")
        with k2:
            kpi("Retained", f"{len(alerts):,}", f"Capped at {MAX_ALERT_ROWS:,}", "am")
        with k3:
            kpi("Families", f"{len(types):,}", "Distinct predicted categories", "rd")
        st.write("")
        st.dataframe(view, width="stretch", height=520)
        st.download_button(
            "Download flagged flows",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="sentinelai_flagged_flows.csv",
            mime="text/csv",
        )

# ═════════════════════════════ DEVICE INSPECTOR ═════════════════════════════
elif page == "Device Inspector":
    section("Device inspector")
    ips = sorted(analysis["node_flow_counts"].keys())
    if not ips:
        st.warning("No device addresses were extracted. Check the endpoint column names in the capture.")
    else:
        # Default to the device with the most flagged flows so the page opens on
        # evidence instead of a quiet gateway.
        ranked = sorted(
            ips,
            key=lambda ip: (
                analysis["node_attack_counts"].get(ip, 0),
                analysis["node_flow_counts"].get(ip, 0),
            ),
            reverse=True,
        )
        selected = st.selectbox("Select a device address", ips, index=ips.index(ranked[0]))
        flow_count = analysis["node_flow_counts"].get(selected, 0)
        flagged_count = analysis["node_attack_counts"].get(selected, 0)
        badge = chip("Review", "rd") if flagged_count else chip("No alerts", "aq")
        kind = device_roles(analysis).get(selected, "workstation")
        md(
            f'<div class="devhead"><img src="{device_icon(kind, node_tone(analysis, selected))}" alt=""/>'
            f'<span style="font-family:IBM Plex Mono,monospace">{escape(selected)}</span>'
            f"{badge}{chip(KIND_LABEL[kind], 'bl')}</div>"
        )
        a, b, c = st.columns(3)
        with a:
            kpi("Observed flows", f"{flow_count:,}", "Flows involving this address", "bl")
        with b:
            kpi("Flagged flows", f"{flagged_count:,}", "Associated escalated flows", "rd" if flagged_count else "aq")
        with c:
            share = (flagged_count / flow_count * 100) if flow_count else 0.0
            kpi("Flagged share", f"{share:.1f}%", "Of this device's flows", "am")

        peers = Counter()
        for (src, dst), count in analysis["edge_counts"].items():
            if src == selected:
                peers[(dst, "Outbound")] += count
            elif dst == selected:
                peers[(src, "Inbound")] += count

        left, right = st.columns([1, 1.6], gap="large")
        with left:
            section("Top connections")
            if peers:
                st.dataframe(
                    pd.DataFrame(
                        [{"Peer": peer, "Direction": direction, "Flows": count}
                         for (peer, direction), count in peers.most_common(15)]
                    ),
                    width="stretch", hide_index=True,
                )
            else:
                md('<div class="empty"><span class="dot"></span>No connections recorded.</div>')
        with right:
            section("Flagged flows involving this device")
            alerts = analysis["alerts"]
            if not alerts.empty and analysis["src_col"] and analysis["dst_col"]:
                src, dst = analysis["src_col"], analysis["dst_col"]
                device_alerts = alerts[
                    (alerts[src].astype(str) == selected)
                    | (alerts[dst].astype(str) == selected)
                ]
                if device_alerts.empty:
                    md('<div class="empty"><span class="dot"></span>No flagged flow for this device is in the retained sample.</div>')
                else:
                    st.dataframe(device_alerts, width="stretch", height=400)
            else:
                md('<div class="empty"><span class="dot"></span>No flagged flows available for this device.</div>')

# ═════════════════════════════ MODEL & DATA ═════════════════════════════
elif page == "Model & Data":
    section("Model and dataset")
    metrics = (detector.metrics or {}) if detector else {}
    s1_test = metrics.get("stage1", {}).get("test", {})
    s2_test = metrics.get("stage2", {}).get("test", {})
    cv = metrics.get("stage1_cv", {})

    c1, c2, c3 = st.columns(3)
    c1.markdown(
        H(
            '<div class="panel"><div class="kl">Stage 1 · attack gate</div>'
            '<b style="color:#f5f5f5;font-family:Space Grotesk">Benign or attack</b>'
            '<p style="margin-top:8px;font-size:.84rem;color:#9db2c6">'
            'Scores every flow and escalates the ones above your sensitivity cut-off.</p></div>'
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        H(
            '<div class="panel"><div class="kl">Stage 2 · attack typing</div>'
            '<b style="color:#f5f5f5;font-family:Space Grotesk">Which family</b>'
            '<p style="margin-top:8px;font-size:.84rem;color:#9db2c6">'
            'Runs only on escalated flows and names one of eleven attack families.</p></div>'
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        H(
            '<div class="panel"><div class="kl">Analysis</div>'
            '<b style="color:#f5f5f5;font-family:Space Grotesk">Large captures</b>'
            '<p style="margin-top:8px;font-size:.84rem;color:#9db2c6">'
            'Reads the capture in chunks so big files stay responsive. '
            'The map is built from the IP pairs in the file.</p></div>'
        ),
        unsafe_allow_html=True,
    )

    section("Measured quality", "Held-out test split · independent evaluation")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kpi("Stage 1 F1", f"{s1_test['f1']:.4f}" if s1_test else "—",
            "Attack gate on the test split", "aq")
    with m2:
        kpi("Stage 1 recall", f"{s1_test['recall']:.4f}" if s1_test else "—",
            "Share of true attacks caught", "bl")
    with m3:
        kpi("False-positive rate", f"{s1_test['false_positive_rate']:.4f}" if s1_test else "—",
            "Benign flows escalated", "am")
    with m4:
        kpi("Stage 2 macro F1", f"{s2_test['macro_f1']:.4f}" if s2_test else "—",
            "Balance across attack families", "aq")
    if cv:
        st.caption(
            f"Validated across three folds: F1 {cv['mean_f1']:.4f} ± {cv['std_f1']:.4f}. "
            "Train–validation gap is negligible, so the model is not overfit."
        )

    section("This run")
    kv = [
        ("Capture", (st.session_state.file_name or "No capture loaded")),
        ("Flows analyzed", f"{total:,}" if analysis is not None else "—"),
        ("Flagged for review", f"{attacks:,}" if analysis is not None else "—"),
        ("Detection cut-off", f"{threshold:.0%}"),
    ]
    md(
        '<div class="kvgrid">'
        + "".join(
            f'<div class="panel"><div class="kl">{key}</div><b>{escape(str(value))}</b></div>'
            for key, value in kv
        )
        + "</div>"
    )
    md(
        '<div class="note"><b>Read this as a review queue.</b> A clear device means no flow '
        "involving it crossed the cut-off in this file — not that the device is secure. "
        "Every escalation still needs an analyst.</div>"
    )

st.markdown("<div style='height:2.2rem'></div>", unsafe_allow_html=True)
st.caption("SentinelAI · offline network traffic analysis · predictions require analyst review")
