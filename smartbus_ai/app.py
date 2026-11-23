"""
SmartTransit AI — An AI-Driven Bus Crowding Prediction System
Professional Urban Mobility Web Platform
"""

import base64
import os
import sys
import warnings
from datetime import date
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.config import CROWD_LOW_THRESHOLD, CROWD_HIGH_THRESHOLD
from src.map_helpers import (
    build_corridor_predictions,
    create_corridor_deck,
    create_network_overview_deck,
    CROWD_HEX,
    CROWD_RGB,
    STOP_COORDINATES,
)
from src.routing_helpers import find_all_bus_allocations
from src.dataset_manager import (
    get_active_config,
    get_active_dataset_and_meta,
    get_models_for_active_dataset,
    validate_transit_dataset,
    activate_uploaded_dataset,
    restore_template_dataset,
    COIMBATORE_CSV,
    TEMPLATE_CSV,
)

V3_CAPACITY = 50

st.set_page_config(
    page_title="SmartTransit AI — Public Transportation Crowding Prediction",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD CLEAN HERO ASSET (NO FAKE SEARCH BAR, CLEAN ROAD & BUS)
# ─────────────────────────────────────────────────────────────────────────────
HERO_CLEAN_PATH = os.path.join(ROOT, "assets", "hero_clean_bg.jpg")
if os.path.exists(HERO_CLEAN_PATH):
    with open(HERO_CLEAN_PATH, "rb") as f:
        HERO_B64 = base64.b64encode(f.read()).decode("utf-8")
else:
    HERO_B64 = ""

# ─────────────────────────────────────────────────────────────────────────────
# PROFESSIONAL URBAN MOBILITY CSS (Inter Typography, Transit Blue & Navy)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

*, *::before, *::after {{
    box-sizing: border-box;
}}

html, body {{
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    overflow-x: hidden;
    background-color: #F8FAFC !important;
}}

.stApp {{
    background-color: #F8FAFC !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}

[data-testid="stAppViewContainer"] {{
    background-color: #F8FAFC !important;
    color: #0F172A;
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    max-width: 100% !important;
}}

/* Kill Streamlit default chrome & paddings across all versions */
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
header[data-testid="stHeader"],
[data-testid="stHeader"],
header.stHeader,
.stApp > header,
#MainMenu,
footer {{
    display: none !important;
    height: 0 !important;
    min-height: 0 !important;
    max-height: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    opacity: 0 !important;
    visibility: hidden !important;
    pointer-events: none !important;
}}

/* Eliminate all default block-container and main padding/margin that causes top whitespace gap */
.block-container,
[data-testid="stMainBlockContainer"],
[data-testid="block-container"],
div[class*="block-container"],
div[class*="stMainBlockContainer"],
.stMainBlockContainer,
[data-testid="stAppViewContainer"] .block-container,
[data-testid="stAppViewContainer"] [data-testid="stMainBlockContainer"],
[data-testid="stMain"] .block-container,
[data-testid="stMain"] [data-testid="stMainBlockContainer"],
section.main .block-container,
[data-testid="stAppViewContainer"] > .main > .block-container {{
    padding-top: 0 !important;
    padding-bottom: 0 !important;
    padding-left: 0 !important;
    padding-right: 0 !important;
    margin-top: 0 !important;
    margin-bottom: 0 !important;
    max-width: 100% !important;
    width: 100% !important;
}}

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section[data-testid="stMain"],
section.main,
.main,
[data-testid="stAppViewContainer"] > .main,
[data-testid="stAppViewContainer"] > section {{
    padding-top: 0 !important;
    margin-top: 0 !important;
    padding-left: 0 !important;
    padding-right: 0 !important;
    padding-bottom: 0 !important;
    width: 100% !important;
    top: 0 !important;
}}

/* Eliminate empty space from style-injection containers and gap in vertical blocks */
div[data-testid="stElementContainer"]:has(style),
.element-container:has(style),
div:has(> div > style:only-child),
div:has(> style:only-child) {{
    display: none !important;
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}}

[data-testid="stVerticalBlock"],
[data-testid="stVerticalBlock"]:first-child,
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
.block-container > [data-testid="stVerticalBlock"] {{
    gap: 0 !important;
    padding-top: 0 !important;
    margin-top: 0 !important;
}}

.element-container,
div[data-testid="stElementContainer"] {{
    margin: 0 !important;
    padding: 0 !important;
}}

/* Prevent default h1/h2/p inside HTML markdown from inheriting Streamlit theme fonts twice */
.hero-wrapper h1, .hero-wrapper p {{ font-family: 'Inter', sans-serif !important; }}

/* ══════════════════════════════════════════
   1. WHITE NAVIGATION HEADER
══════════════════════════════════════════ */
.site-header {{
    background: #FFFFFF;
    border-bottom: 1px solid #E2E8F0;
    height: 68px;
    padding: 0 44px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    left: 0;
    right: 0;
    width: 100%;
    margin-top: 0 !important;
    z-index: 1000;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03);
}}
/* Ensure branding title & tagline are NEVER underlined across all states */
a.site-brand,
a.site-brand:link,
a.site-brand:visited,
a.site-brand:hover,
a.site-brand:active,
a.site-brand:focus,
.site-brand,
.site-brand:hover,
.site-brand:focus,
.site-brand *,
.site-brand span,
.site-logo-text,
.site-logo-text *,
.site-title,
.site-subtitle {{
    text-decoration: none !important;
    text-decoration-line: none !important;
    border-bottom: none !important;
}}

.site-brand {{
    display: flex;
    align-items: center;
    gap: 12px;
    text-decoration: none !important;
    cursor: pointer;
}}
.site-logo-icon {{
    background: #0284C7;
    border-radius: 8px;
    width: 38px;
    height: 38px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF;
    flex-shrink: 0;
}}
.site-logo-text {{
    display: flex;
    flex-direction: column;
    text-decoration: none !important;
}}
.site-title {{
    color: #0F172A;
    font-size: 1.15rem;
    font-weight: 800;
    letter-spacing: -0.01em;
    line-height: 1.15;
    text-decoration: none !important;
}}
.site-subtitle {{
    color: #64748B;
    font-size: 0.72rem;
    font-weight: 500;
    margin-top: 1px;
    text-decoration: none !important;
}}

.nav-menu {{
    display: flex;
    align-items: center;
    gap: 22px;
    height: 68px;
}}
.nav-link-item {{
    color: #475569;
    text-decoration: none !important;
    font-size: 0.88rem;
    font-weight: 500;
    height: 68px;
    display: flex;
    align-items: center;
    border-bottom: 3px solid transparent;
    transition: color 0.15s ease, border-color 0.15s ease;
    white-space: nowrap;
}}
.nav-link-item:hover {{
    color: #0284C7;
    text-decoration: none !important;
}}
.nav-link-item.active {{
    color: #0284C7;
    font-weight: 700;
    border-bottom: 3px solid #0284C7;
}}

.header-actions {{
    display: flex;
    align-items: center;
    gap: 16px;
}}
.theme-icon-btn {{
    color: #64748B;
    background: transparent;
    border: none;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    padding: 6px;
}}
.login-btn {{
    background: #0284C7;
    color: #FFFFFF !important;
    border-radius: 8px;
    padding: 8px 18px;
    font-size: 0.84rem;
    font-weight: 600;
    text-decoration: none !important;
    display: flex;
    align-items: center;
    gap: 7px;
    transition: background 0.15s ease;
}}
.login-btn:hover {{
    background: #0369A1;
    color: #FFFFFF !important;
}}

/* ══════════════════════════════════════════
   2. HERO BANNER
══════════════════════════════════════════ */
.hero-wrapper {{
    position: relative;
    width: 100%;
    min-height: 360px;
    background-image:
        linear-gradient(to right,
            rgba(11, 24, 42, 0.95) 0%,
            rgba(11, 24, 42, 0.78) 40%,
            rgba(11, 24, 42, 0.15) 65%,
            rgba(11, 24, 42, 0.0) 100%),
        url('data:image/jpeg;base64,{HERO_B64}');
    background-size: cover;
    background-position: center center;
    background-repeat: no-repeat;
    display: flex;
    align-items: center;
    padding: 48px 52px 80px;
    overflow: hidden;
}}
/* Eliminate any pseudo-element ghost text from browser */
.hero-wrapper::before, .hero-wrapper::after {{ display: none !important; content: none !important; }}
/* Suppress any extra Streamlit-injected p/h tags inside the hero markdown container */
.hero-wrapper > div > p,
.hero-wrapper > div > h1,
.hero-wrapper > div > h2,
.hero-wrapper > div > h3 {{
    display: none !important;
}}
.hero-text-block {{
    max-width: 580px;
    border-left: 4px solid #00B4D8;
    padding-left: 20px;
    position: relative;
    z-index: 2;
}}
.hero-heading {{
    color: #FFFFFF !important;
    font-size: 2.75rem;
    font-weight: 800;
    line-height: 1.18;
    letter-spacing: -0.02em;
    margin: 0 0 14px 0;
    text-shadow: none !important;
    /* Explicitly reset any inherited Streamlit heading styles */
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}
.hero-heading .hl-word {{
    color: #00B4D8 !important;
}}
.hero-lead {{
    color: #E2E8F0 !important;
    font-size: 1.0rem;
    line-height: 1.6;
    margin: 0;
    text-shadow: none !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}

/* ══════════════════════════════════════════
   3. SINGLE FLOATING SEARCH PANEL
   IMPORTANT: Do NOT apply journey_planner styles
   to stVerticalBlockBorderWrapper globally —
   that would overlay every card on the hero
   with negative margin (the grey block bug).
   Scope exclusively to st-key-journey_planner.
══════════════════════════════════════════ */
div[class*="st-key-journey_planner"] {{
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    box-shadow: 0 10px 32px rgba(15, 23, 42, 0.10) !important;
    max-width: 1340px !important;
    margin: -52px auto 0 auto !important;
    padding: 22px 28px 20px !important;
    position: relative !important;
    z-index: 200 !important;
}}

.search-panel-title {{
    display: flex;
    align-items: center;
    gap: 8px;
    color: #0F172A;
    font-size: 1.02rem;
    font-weight: 700;
    margin-bottom: 12px;
}}

/* Input controls styling — FORCE PURE WHITE on select & date inputs */
/* NOTE: Do NOT set height:42px on select div — it clips dropdown list items */
div[data-baseweb="select"] > div:first-child {{
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    min-height: 42px !important;
    box-shadow: none !important;
}}
div[data-testid="stDateInput"] > div,
div[data-testid="stDateInput"] > div > div {{
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    min-height: 42px !important;
    box-shadow: none !important;
}}
div[data-testid="stDateInput"] input {{
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    border: none !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
}}

div[data-baseweb="select"] span,
div[data-baseweb="select"] > div > div {{
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    background-color: transparent !important;
}}

div[data-baseweb="input"] svg,
div[data-baseweb="select"] svg,
div[data-testid="stDateInput"] svg {{
    fill: #64748B !important;
    color: #64748B !important;
}}

[data-testid="stSelectbox"] label,
[data-testid="stDateInput"] label {{
    color: #475569 !important;
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    margin-bottom: 4px !important;
}}

/* Primary Action Button — scoped only to stButton inside journey_planner */
div[class*="st-key-journey_planner"] div[data-testid="stButton"] > button {{
    min-height: 42px !important;
    border-radius: 8px !important;
    background: #0284C7 !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 0.90rem !important;
    border: none !important;
    box-shadow: 0 2px 8px rgba(2, 132, 199, 0.28) !important;
    width: 100% !important;
    transition: background 0.15s ease !important;
    margin-top: 20px !important;
}}
div[class*="st-key-journey_planner"] div[data-testid="stButton"] > button:hover {{
    background: #0369A1 !important;
}}
/* General stButton (other pages) */
div[data-testid="stButton"] > button {{
    border-radius: 8px !important;
    background: #0284C7 !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 0.90rem !important;
    border: none !important;
    box-shadow: 0 2px 8px rgba(2, 132, 199, 0.28) !important;
    transition: background 0.15s ease !important;
}}
div[data-testid="stButton"] > button:hover {{
    background: #0369A1 !important;
}}

/* ══════════════════════════════════════════
   4. HOMEPAGE GRID & CARDS
══════════════════════════════════════════ */
div[class*="st-key-content_grid"] {{
    max-width: 1380px !important;
    margin: 24px auto 0 auto !important;
    padding: 0 40px 36px !important;
}}

/* Give the content_grid's inner columns top gap from journey planner */
div[class*="st-key-content_grid"] > div[data-testid="stHorizontalBlock"] {{
    gap: 20px !important;
    align-items: stretch !important;
}}

/* Bordered cards inside content grid — proper white card styling without negative margin */
div[class*="st-key-content_grid"] div[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
    padding: 20px !important;
    height: 100% !important;
    overflow: visible !important;
}}

.card-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
}}
.card-heading {{
    color: #0F172A;
    font-size: 1.0rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 8px;
}}
.card-action-link {{
    color: #0284C7;
    font-size: 0.80rem;
    font-weight: 600;
    text-decoration: none;
}}
.card-action-link:hover {{
    text-decoration: underline;
}}

/* Crowd summary 3-column items — compact, professional */
.crowd-stat-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 2px;
}}
.crowd-stat-card {{
    border-radius: 10px;
    padding: 14px 6px 12px;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 2px;
}}
.csc-low {{
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
}}
.csc-med {{
    background: #FFFBEB;
    border: 1px solid #FDE68A;
}}
.csc-high {{
    background: #FEF2F2;
    border: 1px solid #FECACA;
}}

.csc-val {{
    font-size: 1.75rem;
    font-weight: 800;
    line-height: 1.1;
    margin: 4px 0 3px;
}}
.csc-val-low  {{ color: #065F46; }}
.csc-val-med  {{ color: #92400E; }}
.csc-val-high {{ color: #991B1B; }}

.csc-badge {{
    border-radius: 6px;
    padding: 2px 7px;
    font-size: 0.68rem;
    font-weight: 700;
    display: inline-block;
}}
.c-badge-low  {{ background: #D1FAE5; color: #065F46; }}
.c-badge-med  {{ background: #FEF3C7; color: #92400E; }}
.c-badge-high {{ background: #FEE2E2; color: #991B1B; }}

.csc-caption {{
    font-size: 0.72rem;
    color: #64748B;
    font-weight: 500;
}}

/* Feature Nav Links List */
.feature-nav-list {{
    display: flex;
    flex-direction: column;
    gap: 8px;
}}
.feature-nav-item {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 9px 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    text-decoration: none !important;
    transition: background 0.15s ease, border-color 0.15s ease;
}}
.feature-nav-item:hover {{
    background: #FFFFFF;
    border-color: #0284C7;
}}
.fn-left {{
    display: flex;
    align-items: center;
    gap: 10px;
}}
.fn-icon {{
    width: 28px;
    height: 28px;
    border-radius: 6px;
    background: #E0F2FE;
    color: #0284C7;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.fn-title {{
    color: #0F172A;
    font-size: 0.86rem;
    font-weight: 700;
}}
.fn-desc {{
    color: #64748B;
    font-size: 0.72rem;
}}
.fn-arrow {{
    color: #94A3B8;
    font-size: 1.1rem;
    font-weight: 600;
}}

/* Map Legend */
.map-legend-row {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 16px;
    margin-top: 8px;
    font-size: 0.78rem;
    color: #475569;
}}

/* ══════════════════════════════════════════
   5. BOTTOM MOBILITY BANNER
══════════════════════════════════════════ */
.bottom-mobility-banner {{
    background: linear-gradient(90deg, #E0F2FE 0%, #F0F9FF 55%, #E0F2FE 100%);
    border: 1px solid #BAE6FD;
    border-radius: 12px;
    padding: 18px 24px;
    margin-top: 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: relative;
    overflow: hidden;
}}
.bmb-left {{
    display: flex;
    align-items: center;
    gap: 16px;
    position: relative;
    z-index: 2;
}}
.bmb-icon {{
    background: #0284C7;
    border-radius: 8px;
    width: 42px;
    height: 42px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF;
    flex-shrink: 0;
}}
.bmb-title {{
    color: #0F172A;
    font-size: 0.98rem;
    font-weight: 700;
    line-height: 1.3;
}}
.bmb-subtitle {{
    color: #0284C7;
    font-size: 0.78rem;
    font-weight: 600;
    margin-top: 2px;
}}
.bmb-skyline {{
    position: absolute;
    right: 0;
    bottom: 0;
    height: 100%;
    opacity: 0.35;
    pointer-events: none;
}}

/* ══════════════════════════════════════════
   6. INNER PAGE SYSTEM COMPONENTS
══════════════════════════════════════════ */
.page-title-card {{
    background: #FFFFFF;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    padding: 22px 26px;
    margin: 22px 0 20px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
}}
.page-title-card h1 {{
    color: #0F172A;
    font-size: 1.55rem;
    font-weight: 800;
    margin: 0 0 4px 0;
}}
.page-title-card p {{
    color: #64748B;
    font-size: 0.88rem;
    margin: 0;
}}

.stat-metric-card {{
    background: #FFFFFF;
    border-radius: 10px;
    border: 1px solid #E2E8F0;
    padding: 18px 20px;
    height: 100%;
}}
.smc-label {{
    font-size: 0.72rem;
    font-weight: 700;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 4px;
}}
.smc-val {{
    font-size: 1.85rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.1;
}}
.smc-sub {{
    font-size: 0.74rem;
    color: #94A3B8;
    margin-top: 4px;
}}

.footer-bar {{
    text-align: center;
    color: #94A3B8;
    font-size: 0.76rem;
    padding: 24px 0 14px;
    border-top: 1px solid #E2E8F0;
    margin-top: 32px;
    line-height: 1.6;
}}

/* ══════════════════════════════════════════
   7. MAP HEIGHT FIX — consistent 280px in homepage card
══════════════════════════════════════════ */
/* Home map preview: 280px */
div[class*="st-key-home_network_card"] div[data-testid="stDeckGlJsonChart"],
div[class*="st-key-home_network_card"] canvas {{
    min-height: 280px !important;
    height: 280px !important;
    border-radius: 8px !important;
    overflow: hidden !important;
}}

/* Live Crowd Map: full 520px height as main visual focus */
div[class*="st-key-live_map_page"] div[data-testid="stDeckGlJsonChart"],
div[class*="st-key-live_map_page"] canvas {{
    min-height: 520px !important;
    height: 520px !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}}

div[data-testid="stDeckGlJsonChart"],
div[data-testid="stDeckGlJsonChart"] canvas {{
    border-radius: 8px !important;
}}

/* Force clean white light backgrounds for expanders and charts — eliminates black boxes */
[data-testid="stExpander"] {{
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03) !important;
    margin-top: 14px !important;
}}
[data-testid="stExpander"] summary {{
    color: #0F172A !important;
    font-weight: 700 !important;
    font-size: 0.92rem !important;
}}
div[data-testid="stPyplot"] {{
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
    padding: 12px 14px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.02) !important;
    margin-bottom: 12px !important;
}}
div[data-testid="stDataFrame"] {{
    border-radius: 8px !important;
    overflow: hidden !important;
}}

/* ══════════════════════════════════════════
   8. RESPONSIVE — prevent nav / planner overflow
══════════════════════════════════════════ */
@media (max-width: 1100px) {{
    .nav-menu {{ gap: 14px !important; }}
    .nav-link-item {{ font-size: 0.80rem !important; }}
    .site-header {{ padding: 0 24px !important; }}
    div[class*="st-key-journey_planner"] {{ padding: 16px 18px 14px !important; }}
}}
@media (max-width: 860px) {{
    .nav-menu {{ display: none !important; }}
    .site-header {{ padding: 0 18px !important; }}
    .hero-wrapper {{ padding: 32px 24px 60px !important; min-height: 280px !important; }}
    .hero-heading {{ font-size: 1.9rem !important; }}
    div[class*="st-key-journey_planner"] {{
        margin: -32px 12px 0 12px !important;
        padding: 14px 14px 12px !important;
    }}
    div[class*="st-key-content_grid"] {{ padding: 0 12px 24px !important; }}
}}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PATHS & DATA ACCESS
# ─────────────────────────────────────────────────────────────────────────────
V3_DATA      = os.path.join(ROOT, "data", "processed", "local_v3", "coimbatore_longdistance_v3.csv")
LOCAL_DATA   = os.path.join(ROOT, "data", "processed", "local", "coimbatore_smartbus_dataset.csv")
LOCAL_STOPS  = os.path.join(ROOT, "data", "processed", "local", "coimbatore_stops.csv")
REAL_SAMPLE  = os.path.join(ROOT, "data", "processed", "real", "ac_transit_sample_40k.csv")

MODELS = {
    "p12_boardings":    os.path.join(ROOT, "models", "phase12", "local_v3", "boardings_model.joblib"),
    "p12_alightings":   os.path.join(ROOT, "models", "phase12", "local_v3", "alightings_model.joblib"),
    "p12_occ_pct":      os.path.join(ROOT, "models", "phase12", "local_v3", "occupancy_pct_model.joblib"),
    "p12_demand_level": os.path.join(ROOT, "models", "phase12", "local_v3", "demand_level_model.joblib"),
    "real_boardings":   os.path.join(ROOT, "models", "phase12", "real_v2", "boardings_model.joblib"),
    "real_alightings":  os.path.join(ROOT, "models", "phase12", "real_v2", "alightings_model.joblib"),
}

REPORTS = {
    "local_boardings_reg":  os.path.join(ROOT, "reports", "phase12", "local_v3_boardings_reg.csv"),
    "local_alightings_reg": os.path.join(ROOT, "reports", "phase12", "eval_local_v3_alightings.csv"),
    "local_occ_reg":        os.path.join(ROOT, "reports", "phase12", "local_v3_occupancy_pct_reg.csv"),
    "local_demand_clf":     os.path.join(ROOT, "reports", "phase12", "local_v3_demand_clf.csv"),
    "local_per_class":      os.path.join(ROOT, "reports", "phase12", "local_v3_demand_per_class.csv"),
    "local_boardings_png":  os.path.join(ROOT, "reports", "phase12", "local_v3_boardings_reg.png"),
    "local_alightings_png": os.path.join(ROOT, "reports", "phase12", "local_v3_alightings_reg.png"),
    "local_occ_png":        os.path.join(ROOT, "reports", "phase12", "local_v3_occupancy_pct_reg.png"),
    "local_cm_png":         os.path.join(ROOT, "reports", "phase12", "local_v3_demand_confusion_matrix.png"),
    "real_boardings_reg":   os.path.join(ROOT, "reports", "phase12", "real_v2_boardings_reg.csv"),
    "real_alightings_reg":  os.path.join(ROOT, "reports", "phase12", "real_v2_alightings_reg.csv"),
    "real_boardings_png":   os.path.join(ROOT, "reports", "phase12", "real_v2_boardings_reg.png"),
    "real_alightings_png":  os.path.join(ROOT, "reports", "phase12", "real_v2_alightings_reg.png"),
}

@st.cache_data(show_spinner=False)
def load_active_dataset():
    df, meta = get_active_dataset_and_meta()
    if "route_id" in df.columns and "corridor_id" not in df.columns:
        df = df.rename(columns={"route_id": "corridor_id"})
    return df

def load_v3():
    return load_active_dataset()

@st.cache_data(show_spinner=False)
def load_local(): return pd.read_csv(LOCAL_DATA)

@st.cache_data(show_spinner=False)
def load_stops(): return pd.read_csv(LOCAL_STOPS)

@st.cache_data(show_spinner=False)
def load_real():
    df = pd.read_csv(REAL_SAMPLE)
    df["route_id"] = df["route_id"].astype(str)
    df["stop_id"]  = df["stop_id"].astype(str)
    return df

@st.cache_resource(show_spinner=False)
def get_all_models():
    return get_models_for_active_dataset()

def get_model(key: str):
    return get_all_models().get(key)

@st.cache_data(show_spinner=False)
def get_report(key: str):
    path = REPORTS.get(key, "")
    if path and os.path.exists(path):
        return pd.read_csv(path)
    return None

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
V3_HOURS  = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]

def get_tod(h: int) -> str:
    if 5 <= h <= 11:  return "Morning"
    if 12 <= h <= 16: return "Afternoon"
    if 17 <= h <= 20: return "Evening"
    return "Night"

def clean_stop(name: str) -> str:
    return name.replace(" [sim]", "").replace("[sim]", "").strip()

def build_row(corridor_id: str, stop_id: str, stop_seq: int, hour: int, dow: int, is_we: int) -> pd.DataFrame:
    return pd.DataFrame([{
        "stop_sequence": int(stop_seq),
        "hour": int(hour),
        "day_of_week": int(dow),
        "is_weekend": int(is_we),
        "corridor_id": str(corridor_id),
        "stop_id": str(stop_id),
        "time_of_day": get_tod(hour),
    }])

def get_badge_markup(level: str) -> str:
    cls = {"Low": "c-badge-low", "Medium": "c-badge-med", "High": "c-badge-high"}.get(level, "c-badge-low")
    return f'<span class="csc-badge {cls}">{level} Crowd</span>'

def render_metric(label: str, val: str, sub: str = ""):
    sub_html = f'<div class="smc-sub">{sub}</div>' if sub else ""
    st.markdown(f"""
    <div class="stat-metric-card">
        <div class="smc-label">{label}</div>
        <div class="smc-val">{val}</div>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# NAVIGATION BAR (Synced with URL Query Params)
# ─────────────────────────────────────────────────────────────────────────────
NAV_ITEMS = [
    ("home", "Home"),
    ("plan", "Plan Your Journey"),
    ("crowd", "Check Bus Crowding"),
    ("map", "Live Crowd Map"),
    ("insights", "Route Insights"),
    ("about", "About & Help"),
]

query_p = st.query_params.get("p", "home").lower()
# Backwards compatibility redirects
if query_p == "route":
    query_p = "plan"
elif query_p in ["accuracy", "data"]:
    query_p = "technical"

valid_public_keys = [k for k, _ in NAV_ITEMS]
if query_p not in valid_public_keys and query_p not in ["technical", "datasets"]:
    query_p = "home"

# Generate clean horizontal navbar items
nav_links_html = "".join([
    f'<a href="?p={k}" target="_self" class="nav-link-item {"active" if k == query_p else ""}">{label}</a>'
    for k, label in NAV_ITEMS
])

st.markdown(f"""
<div class="site-header">
    <a href="?p=home" target="_self" class="site-brand" style="text-decoration:none !important; border:none !important;">
        <div class="site-logo-icon">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <rect x="3" y="4" width="18" height="15" rx="2"/>
                <path d="M4 11h16"/>
                <path d="M8 15h.01"/>
                <path d="M16 15h.01"/>
                <path d="M6 19v2"/>
                <path d="M18 19v2"/>
            </svg>
        </div>
        <div class="site-logo-text" style="text-decoration:none !important;">
            <span class="site-title" style="text-decoration:none !important;">SMARTTRANSIT AI</span>
            <span class="site-subtitle" style="text-decoration:none !important;">Smarter Buses. Happier Journeys.</span>
        </div>
    </a>
    <div class="nav-menu">
        {nav_links_html}
    </div>
    <div class="header-actions">
        <div class="theme-icon-btn" title="Light theme active">
            <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
                <circle cx="12" cy="12" r="5"/>
                <line x1="12" y1="1" x2="12" y2="3"/>
                <line x1="12" y1="21" x2="12" y2="23"/>
                <line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/>
                <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/>
                <line x1="1" y1="12" x2="3" y2="12"/>
                <line x1="21" y1="12" x2="23" y2="12"/>
                <line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/>
                <line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/>
            </svg>
        </div>
        <a href="?p=datasets" target="_self" class="login-btn" style="background:#7C3AED !important; border:none !important; text-decoration:none !important;" title="Dataset Management & Upload">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <ellipse cx="12" cy="5" rx="9" ry="3"/>
                <path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/>
                <path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>
            </svg>
            <span>⚙️ Dataset Management</span>
        </a>
        <a href="?p=about" target="_self" class="login-btn">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
                <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>
                <circle cx="12" cy="7" r="4"/>
            </svg>
            <span>Login</span>
        </a>
    </div>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# 1. PAGE — HOME
# =============================================================================
if query_p == "home":
    # Hero Banner
    st.markdown("""
    <div class="hero-wrapper" role="banner">
        <div class="hero-text-block">
            <div class="hero-heading">
                Know the crowd<br>
                <span class="hl-word">before</span> you board.
            </div>
            <div class="hero-lead">
                Predict bus occupancy, explore routes and<br>travel smarter with SmartTransit AI.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    df_v3 = load_v3()
    all_stops = (df_v3[["stop_id", "stop_name", "stop_sequence", "corridor_id"]]
                 .drop_duplicates()
                 .sort_values(["corridor_id", "stop_sequence"]))
    stop_map: dict = {}
    for _, r in all_stops.iterrows():
        cn = clean_stop(r["stop_name"])
        stop_map.setdefault(cn, []).append((r["corridor_id"], r["stop_id"], int(r["stop_sequence"])))
    all_stop_names = sorted(stop_map.keys())

    # Floating Journey Planner Overlapping Hero Banner
    with st.container(key="journey_planner"):
        st.markdown("""
        <div class="search-panel-title">
            <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#0284C7" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <rect x="3" y="4" width="18" height="15" rx="2"/>
                <path d="M4 11h16"/>
                <path d="M8 15h.01"/>
                <path d="M16 15h.01"/>
                <path d="M6 19v2"/>
                <path d="M18 19v2"/>
            </svg>
            <span>Plan Your Journey</span>
        </div>
        """, unsafe_allow_html=True)

        sc1, sc2, sc3, sc4, sc5 = st.columns([2.3, 2.3, 1.5, 1.5, 1.8], gap="medium", vertical_alignment="bottom")
        with sc1:
            s_from = st.selectbox("From (Origin)", all_stop_names, index=0, key="hp_from")
        with sc2:
            dest_opts = [s for s in all_stop_names if s != s_from]
            s_to = st.selectbox("To (Destination)", dest_opts, index=min(4, len(dest_opts)-1), key="hp_to")
        with sc3:
            s_date = st.date_input("Date", value=date.today(), key="hp_date")
        with sc4:
            s_time = st.selectbox("Time", V3_HOURS, format_func=lambda h: f"{h:02d}:00 AM" if h < 12 else f"{h-12 if h > 12 else 12:02d}:00 PM", index=1, key="hp_time")
        with sc5:
            find_btn = st.button("Find Buses →", type="primary", use_container_width=True, key="hp_search_btn")

        if find_btn:
            dow = s_date.weekday()
            is_we = int(dow >= 5)
            mb = get_model("p12_boardings")
            ma = get_model("p12_alightings")
            mo = get_model("p12_occ_pct")
            md = get_model("p12_demand_level")

            candidates = find_all_bus_allocations(
                df_v3, stop_map, s_from, s_to, s_time, dow, is_we, mb, ma, mo, md, V3_CAPACITY
            )

            if not candidates:
                st.warning(f"No transit service currently available between **{s_from}** and **{s_to}**.")
            else:
                top = candidates[0]
                r_color = top["color"]
                pred_o = top["occupancy"]
                pred_d = top["demand"]
                pax_onboard = top["pax"]

                if top["is_connecting"]:
                    leg1 = top["leg1"]
                    leg2 = top["leg2"]
                    st.markdown(f"""
                    <div style="background:#F8FAFC;border:1.5px solid {r_color};border-radius:12px;padding:16px 20px;margin-top:16px;">
                        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:14px;">
                            <div>
                                <span style="background:#0F172A;color:#FFF;font-size:0.75rem;font-weight:800;padding:2px 8px;border-radius:6px;">Connecting Transit Route</span>
                                <span style="font-size:1.05rem;font-weight:700;color:#0F172A;margin-left:8px;">{s_from} &rarr; {s_to} (Via {top['hub']})</span>
                                <div style="color:#64748B;font-size:0.84rem;margin-top:4px;">
                                    Departure: <b>{s_time:02d}:00</b> &middot; Total Stops: <b>{top['stops']} stops</b> &middot; Transfer: <b>{top['hub']}</b>
                                </div>
                                <div style="font-size:0.80rem;color:#475569;margin-top:6px;">
                                    <b>Leg 1:</b> {leg1['cid']} ({s_from} &rarr; {top['hub']}, {leg1['stops']} stops, {leg1['occupancy']:.0f}% occ) &bull;
                                    <b>Leg 2:</b> {leg2['cid']} ({top['hub']} &rarr; {s_to}, {leg2['stops']} stops, {leg2['occupancy']:.0f}% occ)
                                </div>
                            </div>
                            <div style="display:flex;align-items:center;gap:18px;">
                                <div style="text-align:right;">
                                    <div style="font-size:1.85rem;font-weight:800;color:{r_color};line-height:1;">{pred_o:.0f}%</div>
                                    <div style="font-size:0.68rem;font-weight:700;color:#94A3B8;letter-spacing:0.05em;text-transform:uppercase;">AVG OCCUPANCY</div>
                                </div>
                                <div>{get_badge_markup(pred_d)}</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="background:#F8FAFC;border:1.5px solid {r_color};border-radius:12px;padding:16px 20px;margin-top:16px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:16px;">
                        <div>
                            <span style="background:#0F172A;color:#FFF;font-size:0.75rem;font-weight:800;padding:2px 8px;border-radius:6px;">Corridor {top['cid']}</span>
                            <span style="font-size:1.05rem;font-weight:700;color:#0F172A;margin-left:8px;">{top['rname']} &middot; {s_from} &rarr; {s_to}</span>
                            <div style="color:#64748B;font-size:0.84rem;margin-top:4px;">
                                Departure: <b>{s_time:02d}:00</b> &middot; {top['stops']} intermediate stops &middot; Est. Onboard: <b>{pax_onboard} / {V3_CAPACITY} seats</b> &middot; Boarding: <b>{top['boardings']:.1f} pax</b>
                            </div>
                        </div>
                        <div style="display:flex;align-items:center;gap:18px;">
                            <div style="text-align:right;">
                                <div style="font-size:1.85rem;font-weight:800;color:{r_color};line-height:1;">{pred_o:.0f}%</div>
                                <div style="font-size:0.68rem;font-weight:700;color:#94A3B8;letter-spacing:0.05em;text-transform:uppercase;">OCCUPANCY</div>
                            </div>
                            <div>{get_badge_markup(pred_d)}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                st.link_button("View Full Journey Comparison & Timetable →", f"?p=plan&from={s_from}&to={s_to}&time={s_time}", use_container_width=True)

    # Clean, Welcoming Home Content: Introduction & Network Overview
    with st.container(key="content_grid"):
        col_intro, col_net = st.columns([1.1, 1.2], gap="large")

        with col_intro:
            with st.container(border=True):
                st.markdown("""
                <div style="padding:4px 0;">
                    <div style="font-size:1.25rem;font-weight:800;color:#0F172A;margin-bottom:8px;">
                        Intelligent Urban Transit Prediction
                    </div>
                    <p style="color:#475569;font-size:0.92rem;line-height:1.65;margin-bottom:16px;">
                        <b>SmartTransit AI</b> predicts passenger occupancy across transit corridors before you travel.
                        By learning commuter patterns from route topologies, stops, and schedules, the system helps you choose less crowded departure times and travel comfortably.
                    </p>
                    <div style="display:flex;flex-direction:column;gap:12px;margin-bottom:20px;">
                        <div style="display:flex;align-items:flex-start;gap:12px;">
                            <div style="background:#E0F2FE;color:#0284C7;border-radius:8px;width:32px;height:32px;display:flex;align-items:center;justify-content:center;font-weight:800;flex-shrink:0;">✓</div>
                            <div>
                                <div style="font-weight:700;font-size:0.90rem;color:#0F172A;">Accurate Crowd Forecasts</div>
                                <div style="font-size:0.80rem;color:#64748B;">Trained machine learning models forecast occupancy and boarding counts stop-by-stop.</div>
                            </div>
                        </div>
                        <div style="display:flex;align-items:flex-start;gap:12px;">
                            <div style="background:#E0F2FE;color:#0284C7;border-radius:8px;width:32px;height:32px;display:flex;align-items:center;justify-content:center;font-weight:800;flex-shrink:0;">⏱</div>
                            <div>
                                <div style="font-weight:700;font-size:0.90rem;color:#0F172A;">Smart Departure Suggestions</div>
                                <div style="font-size:0.80rem;color:#64748B;">Compare morning, afternoon, and evening departures to identify less-crowded travel windows.</div>
                            </div>
                        </div>
                        <div style="display:flex;align-items:flex-start;gap:12px;">
                            <div style="background:#E0F2FE;color:#0284C7;border-radius:8px;width:32px;height:32px;display:flex;align-items:center;justify-content:center;font-weight:800;flex-shrink:0;">🗺</div>
                            <div>
                                <div style="font-weight:700;font-size:0.90rem;color:#0F172A;">Interactive Map Visualization</div>
                                <div style="font-size:0.80rem;color:#64748B;">Explore color-coded crowding levels along active transit corridors.</div>
                            </div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.link_button("Plan Your Journey →", "?p=plan", type="primary", use_container_width=True)

        with col_net:
            with st.container(key="home_network_card", border=True):
                st.markdown("""
                <div class="card-top">
                    <div class="card-heading">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0284C7" stroke-width="2.2"><polygon points="1 6 1 22 8 18 16 22 23 18 23 2 16 6 8 2 1 6"/><line x1="8" y1="2" x2="8" y2="18"/><line x1="16" y1="6" x2="16" y2="22"/></svg>
                        Transit Route Network
                    </div>
                    <a href="?p=map" target="_self" class="card-action-link">Open Full Map →</a>
                </div>
                """, unsafe_allow_html=True)

                mb = get_model("p12_boardings")
                ma = get_model("p12_alightings")
                mo = get_model("p12_occ_pct")
                md = get_model("p12_demand_level")

                all_dfs = []
                for cid in sorted(df_v3["corridor_id"].unique()):
                    all_dfs.append(build_corridor_predictions(df_v3, cid, 8, 2, 0, mb, ma, mo, md))
                net_df = pd.concat(all_dfs, ignore_index=True)
                mini_deck = create_network_overview_deck(net_df)
                if mini_deck:
                    st.pydeck_chart(mini_deck, use_container_width=True)

                st.markdown("""
                <div class="map-legend-row" style="margin-top:10px;">
                    <span><span style="color:#10B981;font-weight:800;">●</span> Low Crowd (&lt;40%)</span>
                    <span><span style="color:#F59E0B;font-weight:800;">●</span> Medium Crowd (40-70%)</span>
                    <span><span style="color:#EF4444;font-weight:800;">●</span> High Crowd (&gt;70%)</span>
                </div>
                """, unsafe_allow_html=True)


# =============================================================================
# 2. PAGE — PLAN YOUR JOURNEY (Primary Passenger Workflow)
# =============================================================================
elif query_p == "plan":
    with st.container(key="content_grid"):
        st.markdown("""
        <div class="page-title-card">
            <h1>Plan Your Journey</h1>
            <p>Discover available transit corridors between your stops, compare predicted crowd levels, and choose the most comfortable bus service.</p>
        </div>
        """, unsafe_allow_html=True)

        df_v3 = load_v3()
        all_stops = (df_v3[["stop_id", "stop_name", "stop_sequence", "corridor_id"]]
                     .drop_duplicates()
                     .sort_values(["corridor_id", "stop_sequence"]))
        s_map: dict = {}
        for _, r in all_stops.iterrows():
            cn = clean_stop(r["stop_name"])
            s_map.setdefault(cn, []).append((r["corridor_id"], r["stop_id"], int(r["stop_sequence"])))
        names = sorted(s_map.keys())

        # Read URL pre-fills if arriving from Home search
        url_from = st.query_params.get("from", names[0])
        url_to = st.query_params.get("to", names[min(4, len(names)-1)])
        from_idx = names.index(url_from) if url_from in names else 0

        # Step 1: Search Form
        with st.container(border=True):
            st.markdown("""
            <div style="font-weight:700;font-size:1.02rem;color:#0F172A;margin-bottom:12px;display:flex;align-items:center;gap:8px;">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0284C7" stroke-width="2.2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
                <span>Step 1: Search Journey</span>
            </div>
            """, unsafe_allow_html=True)

            r1, r2 = st.columns(2)
            with r1:
                orig = st.selectbox("Starting Location / Origin Stop", names, index=from_idx, key="pj_orig")
            with r2:
                dest_opts = [s for s in names if s != orig]
                to_idx = dest_opts.index(url_to) if url_to in dest_opts else min(4, len(dest_opts)-1)
                dest = st.selectbox("Destination Stop", dest_opts, index=to_idx, key="pj_dest")

            r3, r4, r5 = st.columns([1.5, 1.5, 1.2], vertical_alignment="bottom")
            with r3:
                f_date = st.date_input("Travel Date", value=date.today(), key="pj_date")
            with r4:
                f_hour = st.selectbox("Preferred Departure Time", V3_HOURS, format_func=lambda h: f"{h:02d}:00 ({get_tod(h)})", index=1, key="pj_hour")
            with r5:
                find_btn = st.button("Find Buses →", type="primary", use_container_width=True, key="pj_btn")

        dow = f_date.weekday()
        is_we = int(dow >= 5)
        st.markdown("<br>", unsafe_allow_html=True)

        mb = get_model("p12_boardings")
        ma = get_model("p12_alightings")
        mo = get_model("p12_occ_pct")
        md = get_model("p12_demand_level")

        candidates = find_all_bus_allocations(
            df_v3, s_map, orig, dest, f_hour, dow, is_we, mb, ma, mo, md, V3_CAPACITY
        )

        if not candidates:
            st.warning(f"No transit services found between **{orig}** and **{dest}**.")
        else:
            min_occ = min(c["occupancy"] for c in candidates)
            st.markdown(f"### Available Bus Options ({len(candidates)} matching service{'s' if len(candidates) > 1 else ''})")
            st.caption(f"Transit services connecting **{orig}** to **{dest}** at **{f_hour:02d}:00** on {f_date}. Standard {V3_CAPACITY}-seat city buses.")

            for i, c in enumerate(candidates):
                is_recommended = (c["occupancy"] == min_occ)
                rec_badge = '<span style="background:#ECFDF5;color:#065F46;border:1px solid #A7F3D0;font-weight:700;font-size:0.72rem;padding:3px 9px;border-radius:6px;margin-left:8px;">★ Recommended Choice</span>' if is_recommended else ''

                if c.get("is_connecting"):
                    leg1 = c["leg1"]
                    leg2 = c["leg2"]
                    st.markdown(f"""
                    <div style="background:#FFFFFF;border:1px solid {'#10B981' if is_recommended else '#E2E8F0'};border-left:5px solid {c['color']};border-radius:10px;padding:18px 22px;margin-bottom:14px;box-shadow:0 2px 8px rgba(15,23,42,0.03);">
                        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:14px;">
                            <div style="flex:1;min-width:280px;">
                                <div style="display:flex;align-items:center;flex-wrap:wrap;gap:8px;">
                                    <span style="background:#0F172A;color:#FFFFFF;font-weight:800;font-size:0.78rem;padding:3px 8px;border-radius:6px;">Connecting Route</span>
                                    <span style="font-size:1.10rem;font-weight:700;color:#0F172A;">Via {c['hub']}</span>
                                    {rec_badge}
                                </div>
                                <div style="color:#475569;font-size:0.86rem;margin-top:6px;">
                                    <b>{orig}</b> &rarr; Transfer at <b>{c['hub']}</b> &rarr; <b>{dest}</b> ({c['stops']} total stops)
                                </div>
                                <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:10px 14px;margin-top:10px;font-size:0.82rem;color:#334155;">
                                    <div><b>Bus 1 ({leg1['cid']}):</b> {orig} &rarr; {c['hub']} &middot; Departs: <b>{f_hour:02d}:00</b> &middot; {leg1['stops']} stops &middot; Est. Crowd: <b>{leg1['occupancy']:.0f}%</b> ({leg1['demand']})</div>
                                    <div style="margin-top:4px;"><b>Bus 2 ({leg2['cid']}):</b> {c['hub']} &rarr; {dest} &middot; Departs: <b>~{leg2['hour']:02d}:00</b> &middot; {leg2['stops']} stops &middot; Est. Crowd: <b>{leg2['occupancy']:.0f}%</b> ({leg2['demand']})</div>
                                </div>
                            </div>
                            <div style="min-width:190px;text-align:right;">
                                <div style="display:flex;align-items:center;justify-content:flex-end;gap:12px;">
                                    <div>
                                        <div style="font-size:1.8rem;font-weight:800;color:#0F172A;line-height:1;">{c['occupancy']:.0f}%</div>
                                        <div style="font-size:0.72rem;color:#64748B;margin-top:2px;">Avg Journey Occupancy</div>
                                    </div>
                                    <div>{get_badge_markup(c['demand'])}</div>
                                </div>
                                <div style="background:#F1F5F9;border-radius:5px;height:8px;overflow:hidden;margin-top:8px;width:100%;">
                                    <div style="width:{min(100.0, c['occupancy']):.1f}%;background:{c['color']};height:100%;border-radius:5px;"></div>
                                </div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="background:#FFFFFF;border:1px solid {'#10B981' if is_recommended else '#E2E8F0'};border-left:5px solid {c['color']};border-radius:10px;padding:18px 22px;margin-bottom:14px;box-shadow:0 2px 8px rgba(15,23,42,0.03);">
                        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:14px;">
                            <div style="flex:1;min-width:280px;">
                                <div style="display:flex;align-items:center;flex-wrap:wrap;gap:8px;">
                                    <span style="background:#0F172A;color:#FFFFFF;font-weight:800;font-size:0.78rem;padding:3px 8px;border-radius:6px;">Corridor {c['cid']}</span>
                                    <span style="font-size:1.10rem;font-weight:700;color:#0F172A;">{c['rname']}</span>
                                    {rec_badge}
                                </div>
                                <div style="color:#475569;font-size:0.86rem;margin-top:6px;">
                                    Boarding at <b>{orig}</b> &rarr; Destination <b>{dest}</b> ({c['stops']} intermediate stops)
                                </div>
                                <div style="color:#64748B;font-size:0.82rem;margin-top:3px;">
                                    Departure: <b>{f_hour:02d}:00</b> &middot; Expected Boarding: <b>{c['boardings']:.1f} pax</b> &middot; Alighting: <b>{c['alightings']:.1f} pax</b>
                                </div>
                                <div style="margin-top:8px;">
                                    <a href="?p=crowd" style="font-size:0.80rem;font-weight:600;color:#0284C7;text-decoration:none;">View Stop-by-Stop Crowd Forecast &rarr;</a>
                                </div>
                            </div>
                            <div style="min-width:190px;text-align:right;">
                                <div style="display:flex;align-items:center;justify-content:flex-end;gap:12px;">
                                    <div>
                                        <div style="font-size:1.8rem;font-weight:800;color:#0F172A;line-height:1;">{c['occupancy']:.0f}%</div>
                                        <div style="font-size:0.72rem;color:#64748B;margin-top:2px;">{c['pax']} / {V3_CAPACITY} seats occupied</div>
                                    </div>
                                    <div>{get_badge_markup(c['demand'])}</div>
                                </div>
                                <div style="background:#F1F5F9;border-radius:5px;height:8px;overflow:hidden;margin-top:8px;width:100%;">
                                    <div style="width:{min(100.0, c['occupancy']):.1f}%;background:{c['color']};height:100%;border-radius:5px;"></div>
                                </div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Step 3: Compare Alternative Departure Times (Secondary Section)
                st.markdown("<br>", unsafe_allow_html=True)
                with st.expander("Compare Alternative Departure Times for this Route", expanded=True):
                    st.markdown(f"Check expected passenger occupancy on **{candidates[0]['cid']} ({candidates[0]['rname']})** across the day to choose a less-crowded departure window:")

                    hourly_rows = []
                    best_c = candidates[0]
                    chart_hours = []
                    chart_occs = []
                    chart_colors = []
                    chart_pax = []

                    for h in V3_HOURS:
                        r = build_row(best_c["cid"], best_c["ost"], best_c["oseq"], h, dow, is_we)
                        o_val = max(0.0, min(100.0, float(mo.predict(r)[0]))) if mo else 40.0
                        d_val = str(md.predict(r)[0]) if md else ("Low" if o_val < 40 else ("Medium" if o_val < 70 else "High"))
                        pax_v = int(round(o_val * V3_CAPACITY / 100))
                        adv = "Plenty of seating available" if o_val < 40 else ("Moderate commuter volume" if o_val < 70 else "Peak rush — standing room only")
                        hourly_rows.append({
                            "Departure": f"{h:02d}:00",
                            "Time Period": get_tod(h),
                            "Est. Occupancy": f"{o_val:.0f}%",
                            "Seats Occupied": f"{pax_v} / {V3_CAPACITY}",
                            "Crowd Category": d_val,
                            "Passenger Guidance": adv,
                        })
                        chart_hours.append(f"{h:02d}:00")
                        chart_occs.append(o_val)
                        chart_colors.append(CROWD_HEX.get(d_val, "#0284C7"))
                        chart_pax.append(pax_v)

                    # Light-Themed Visual Departure Timetable Chart
                    fig_time, ax_time = plt.subplots(figsize=(9.2, 3.2), dpi=120)
                    fig_time.patch.set_facecolor("#FFFFFF")
                    ax_time.set_facecolor("#FFFFFF")

                    bars = ax_time.bar(chart_hours, chart_occs, color=chart_colors, width=0.45, edgecolor="none", zorder=3)
                    ax_time.set_ylim(0, 105)
                    ax_time.set_ylabel("Occupancy (%)", fontsize=9, fontweight=600, color="#0F172A")
                    ax_time.set_title(f"Expected Occupancy by Departure Time — Corridor {best_c['cid']} ({best_c['rname']})", fontsize=10.5, fontweight=700, color="#0F172A", pad=12)

                    ax_time.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1", zorder=0)
                    for sp in ax_time.spines.values():
                        sp.set_color("#CBD5E1")
                    ax_time.tick_params(colors="#0F172A", labelsize=9)

                    # Threshold guide lines
                    ax_time.axhline(40, color="#10B981", linestyle=":", linewidth=1, alpha=0.7)
                    ax_time.axhline(70, color="#EF4444", linestyle=":", linewidth=1, alpha=0.7)

                    # Label values on bars
                    for bar, occ, px in zip(bars, chart_occs, chart_pax):
                        ax_time.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2.5, f"{occ:.0f}%\n({px} pax)",
                                    ha="center", va="bottom", fontsize=8, fontweight=700, color="#0F172A")

                    plt.tight_layout()
                    st.pyplot(fig_time, use_container_width=True)
                    plt.close()

                    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                    st.dataframe(pd.DataFrame(hourly_rows), use_container_width=True, hide_index=True)


# =============================================================================
# 3. PAGE — CHECK BUS CROWDING (Stop-by-Stop Crowd Prediction)
# =============================================================================
elif query_p == "crowd":
    with st.container(key="content_grid"):
        st.markdown("""
        <div class="page-title-card">
            <h1>Check Bus Crowding</h1>
            <p>Predict bus occupancy, passenger boardings, and alightings using trained machine learning models for any corridor, stop, and schedule.</p>
        </div>
        """, unsafe_allow_html=True)

        df_v3 = load_v3()
        corridors = df_v3[["corridor_id", "route_name"]].drop_duplicates().sort_values("corridor_id")
        corr_map = {r["corridor_id"]: f"{r['corridor_id']} — {r['route_name']}" for _, r in corridors.iterrows()}

        # Compact Input Controls
        with st.container(border=True):
            c1, c2 = st.columns(2)
            with c1:
                sel_c = st.selectbox("Transit Corridor", list(corr_map.keys()), format_func=lambda k: corr_map[k], key="cc_c")
            with c2:
                stops_in_c = (df_v3[df_v3["corridor_id"] == sel_c][["stop_id", "stop_name", "stop_sequence"]]
                              .drop_duplicates()
                              .sort_values("stop_sequence"))
                stop_map = {r["stop_id"]: f"Stop {r['stop_sequence']}: {clean_stop(r['stop_name'])}" for _, r in stops_in_c.iterrows()}
                sel_s = st.selectbox("Boarding Stop", list(stop_map.keys()), format_func=lambda k: stop_map[k], key="cc_s")

            c3, c4, c5 = st.columns([1.5, 1.5, 1.2], vertical_alignment="bottom")
            with c3:
                sel_d = st.date_input("Travel Date", value=date.today(), key="cc_d")
            with c4:
                sel_h = st.selectbox("Departure Time", V3_HOURS, format_func=lambda h: f"{h:02d}:00 ({get_tod(h)})", index=1, key="cc_h")
            with c5:
                chk_btn = st.button("Predict Crowd", type="primary", use_container_width=True, key="cc_btn")

        dow = sel_d.weekday()
        is_we = int(dow >= 5)
        s_row = stops_in_c[stops_in_c["stop_id"] == sel_s].iloc[0]
        seq = int(s_row["stop_sequence"])

        mb = get_model("p12_boardings")
        ma = get_model("p12_alightings")
        mo = get_model("p12_occ_pct")
        md = get_model("p12_demand_level")

        row = build_row(sel_c, sel_s, seq, sel_h, dow, is_we)
        pred_b = max(0.0, float(mb.predict(row)[0])) if mb else 7.5
        pred_a = max(0.0, float(ma.predict(row)[0])) if ma else 4.2
        pred_o = max(0.0, min(100.0, float(mo.predict(row)[0]))) if mo else 42.0
        pred_d = str(md.predict(row)[0]) if md else ("High" if pred_o >= 70 else ("Medium" if pred_o >= 40 else "Low"))
        pax_count = int(round(pred_o * V3_CAPACITY / 100))

        st.markdown("<br>", unsafe_allow_html=True)
        r1, r2, r3, r4 = st.columns(4)
        with r1: render_metric("Expected Occupancy", f"{pred_o:.1f}%", f"Capacity: {V3_CAPACITY} seats")
        with r2: render_metric("Estimated Onboard", f"{pax_count} pax", f"{V3_CAPACITY - pax_count} seats free")
        with r3: render_metric("Estimated Boardings", f"{pred_b:.1f} pax", "At this stop")
        with r4: render_metric("Estimated Alightings", f"{pred_a:.1f} pax", "At this stop")

        st.markdown("<br>", unsafe_allow_html=True)

        col_l, col_r = st.columns([1.2, 1])
        adv_title = {"Low": "Comfortable seating expected.", "Medium": "Moderate crowd; seats usually available.", "High": "Heavy passenger volume; standing room likely."}.get(pred_d, "")
        adv_desc = {"Low": "Board as scheduled with high comfort.", "Medium": "Normal commuter flow.", "High": "Consider travelling 30–60 minutes earlier or later to avoid peak rush."}.get(pred_d, "")

        with col_l:
            st.markdown(f"""
            <div style="background:#FFFFFF;border-radius:12px;border:1.5px solid {CROWD_HEX.get(pred_d, '#0284C7')};padding:22px;box-shadow:0 2px 8px rgba(15,23,42,0.04);height:100%;">
                <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;">
                    <div style="font-weight:700;font-size:1.05rem;color:#0F172A;">Crowd Status & Passenger Advisory</div>
                    <div>{get_badge_markup(pred_d)}</div>
                </div>
                <div style="font-size:2.6rem;font-weight:800;color:#0F172A;line-height:1;">
                    {pred_o:.0f}% <span style="font-size:0.92rem;color:#64748B;font-weight:500;">occupancy ({pax_count}/{V3_CAPACITY} seats)</span>
                </div>
                <div style="background:#F1F5F9;border-radius:6px;height:10px;overflow:hidden;margin:12px 0;">
                    <div style="width:{min(100.0, pred_o):.1f}%;background:{CROWD_HEX.get(pred_d, '#0284C7')};height:100%;border-radius:6px;"></div>
                </div>
                <div style="margin-top:12px;color:#0F172A;font-weight:700;font-size:0.92rem;">
                    {adv_title}
                </div>
                <div style="color:#64748B;font-size:0.85rem;margin-top:4px;">
                    {adv_desc}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_r:
            st.markdown(f"""
            <div style="background:#FFFFFF;border-radius:12px;border:1px solid #E2E8F0;padding:22px;box-shadow:0 2px 8px rgba(15,23,42,0.04);height:100%;">
                <div style="font-weight:700;font-size:1.05rem;color:#0F172A;margin-bottom:14px;">Stop & Journey Information</div>
                <div style="display:flex;flex-direction:column;gap:10px;font-size:0.86rem;color:#334155;">
                    <div><b>Corridor:</b> {corr_map[sel_c]}</div>
                    <div><b>Selected Stop:</b> {stop_map[sel_s]}</div>
                    <div><b>Stop Sequence:</b> Stop {seq} of {int(stops_in_c['stop_sequence'].max())}</div>
                    <div><b>Schedule:</b> {sel_h:02d}:00 &middot; {get_tod(sel_h)}</div>
                    <div><b>Service Date:</b> {DAY_NAMES[dow]}, {sel_d} ({'Weekend' if is_we else 'Weekday'})</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Stop-by-Stop Crowd Forecast along Corridor")
        st.caption("Inspect expected occupancy progression, boarding, and alighting volume from the first stop to terminus:")
        all_stops_pred = build_corridor_predictions(df_v3, sel_c, sel_h, dow, is_we, mb, ma, mo, md)

        # Light-Themed Visual Stop-by-Stop Forecast Chart
        fig_fore, ax_fore = plt.subplots(figsize=(10.5, 3.8), dpi=120)
        fig_fore.patch.set_facecolor("#FFFFFF")
        ax_fore.set_facecolor("#FFFFFF")

        stop_names = [r["clean_stop_name"] for _, r in all_stops_pred.iterrows()]
        x_positions = range(len(stop_names))
        occupancies = [float(r["occupancy_pct"]) for _, r in all_stops_pred.iterrows()]
        bar_colors = [CROWD_HEX.get(r["crowd_level"], "#0284C7") for _, r in all_stops_pred.iterrows()]

        bars = ax_fore.bar(x_positions, occupancies, color=bar_colors, width=0.5, edgecolor="none", zorder=3)
        ax_fore.set_ylim(0, 105)
        ax_fore.set_ylabel("Occupancy (%)", fontsize=9, fontweight=600, color="#0F172A")
        ax_fore.set_title(f"Predicted Occupancy Progression — Corridor {sel_c} ({corr_map[sel_c]}) at {sel_h:02d}:00", fontsize=11, fontweight=700, color="#0F172A", pad=12)

        ax_fore.set_xticks(x_positions)
        ax_fore.set_xticklabels(stop_names, rotation=35, ha="right", fontsize=8.5, color="#0F172A", fontweight=500)

        for bar, val in zip(bars, occupancies):
            ax_fore.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f"{val:.0f}%",
                        ha="center", va="bottom", fontsize=7.5, fontweight=700, color="#0F172A")

        ax_fore.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1", zorder=0)
        for sp in ax_fore.spines.values():
            sp.set_color("#CBD5E1")
        ax_fore.tick_params(colors="#0F172A", labelsize=8.5)

        ax_fore.axhline(40, color="#10B981", linestyle=":", linewidth=1, alpha=0.6)
        ax_fore.axhline(70, color="#EF4444", linestyle=":", linewidth=1, alpha=0.6)

        plt.tight_layout()
        st.pyplot(fig_fore, use_container_width=True)
        plt.close()

        tbl = all_stops_pred[["stop_sequence", "clean_stop_name", "boardings", "alightings", "occupancy_pct", "crowd_level"]].copy()
        tbl.columns = ["Stop #", "Stop Name", "Est. Boardings (pax)", "Est. Alightings (pax)", "Occupancy (%)", "Crowd Level"]

        with st.expander("View Stop-by-Stop Prediction Data Table", expanded=False):
            st.dataframe(tbl, use_container_width=True, hide_index=True)


# =============================================================================
# 4. PAGE — LIVE CROWD MAP (Geographic Visualization)
# =============================================================================
elif query_p == "map":
    with st.container(key="live_map_page"):
        st.markdown("""
        <div class="page-title-card">
            <h1>Live Crowd Map</h1>
            <p>Geographical visualization of transit corridors and stops with color-coded predicted crowding.<br>
            <span style="font-size:0.80rem;color:#64748B;">*Note: This platform displays machine learning crowding predictions based on historical patterns; it does not track live bus GPS.</span></p>
        </div>
        """, unsafe_allow_html=True)

        df_v3 = load_v3()
        corridors = df_v3[["corridor_id", "route_name"]].drop_duplicates().sort_values("corridor_id")
        corr_map = {r["corridor_id"]: f"{r['corridor_id']} — {r['route_name']}" for _, r in corridors.iterrows()}

        # Compact Map Controls
        with st.container(border=True):
            mc1, mc2, mc3, mc4 = st.columns([2.5, 1.5, 1.5, 1.2])
            with mc1:
                map_corr = st.selectbox("Corridor", list(corr_map.keys()), format_func=lambda k: corr_map[k], key="lcm_c")
            with mc2:
                map_date = st.date_input("Travel Date", value=date.today(), key="lcm_d")
            with mc3:
                map_hour = st.selectbox("Departure Time", V3_HOURS, format_func=lambda h: f"{h:02d}:00 ({get_tod(h)})", index=1, key="lcm_h")
            with mc4:
                map_zoom = st.slider("Zoom", 9, 13, 11, key="lcm_z")

        dow = map_date.weekday()
        is_we = int(dow >= 5)
        mb = get_model("p12_boardings")
        ma = get_model("p12_alightings")
        mo = get_model("p12_occ_pct")
        md = get_model("p12_demand_level")

        corr_df = build_corridor_predictions(df_v3, map_corr, map_hour, dow, is_we, mb, ma, mo, md)

        st.markdown("<br>", unsafe_allow_html=True)

        # The interactive map is the main visual focus
        deck = create_corridor_deck(corr_df, zoom=map_zoom)
        if deck:
            st.pydeck_chart(deck, use_container_width=True)

        # Simple Legend
        st.markdown("""
        <div style="display:flex;align-items:center;justify-content:center;gap:24px;margin:14px 0 20px;font-size:0.86rem;color:#475569;">
            <span><b style="color:#10B981;">● Low Crowding</b> (&lt; 40%)</span>
            <span><b style="color:#F59E0B;">● Medium Crowding</b> (40% &ndash; 70%)</span>
            <span><b style="color:#EF4444;">● High Crowding</b> (&gt; 70%)</span>
        </div>
        """, unsafe_allow_html=True)

        # Expandable Stop Details Table
        with st.expander("View Stop-by-Stop Prediction Data Table", expanded=False):
            tbl = corr_df[["stop_sequence", "clean_stop_name", "latitude", "longitude", "boardings", "alightings", "occupancy_pct", "crowd_level"]].copy()
            tbl.columns = ["Seq", "Stop Name", "Latitude", "Longitude", "Est. Boardings", "Est. Alightings", "Occupancy (%)", "Crowd Category"]
            st.dataframe(tbl, use_container_width=True, hide_index=True)


# =============================================================================
# 5. PAGE — ROUTE INSIGHTS (Passenger Transport Analytics)
# =============================================================================
elif query_p == "insights":
    with st.container(key="content_grid"):
        st.markdown("""
        <div class="page-title-card">
            <h1>Route Insights & Analytics</h1>
            <p>Explore passenger volume patterns, hourly crowding trends, corridor comparisons, and weekly transit shifts.</p>
        </div>
        """, unsafe_allow_html=True)

        df_v3 = load_v3()

        # Consistent Filter Controls
        with st.container(border=True):
            i1, i2, i3 = st.columns(3)
            with i1:
                corrs = sorted(df_v3["corridor_id"].unique())
                sel_c = st.multiselect("Select Corridors", corrs, default=corrs, key="ri_c")
            with i2:
                tods = ["Morning", "Afternoon", "Evening"]
                sel_tod = st.multiselect("Time of Day", tods, default=tods, key="ri_tod")
            with i3:
                dt_opts = {"All Days": [0, 1], "Weekdays Only": [0], "Weekends Only": [1]}
                sel_dt = st.selectbox("Day Type", list(dt_opts.keys()), key="ri_dt")

        fdf = df_v3.copy()
        if sel_c: fdf = fdf[fdf["corridor_id"].isin(sel_c)]
        if sel_tod: fdf = fdf[fdf["time_of_day"].isin(sel_tod)]
        fdf = fdf[fdf["is_weekend"].isin(dt_opts[sel_dt])]

        if fdf.empty:
            st.warning("No records match the selected filters.")
        else:
            t1, t2, t3, t4 = st.tabs([
                "Hourly Passenger Volume",
                "Corridor Occupancy Comparison",
                "Top Busy Stops",
                "Weekday vs Weekend Trends",
            ])

            with t1:
                st.subheader("Hourly Passenger Volume")
                st.caption("Average passenger boardings and alightings across operating hours:")
                hourly = fdf.groupby("hour")[["boardings", "alightings"]].mean().reset_index()
                fig, ax = plt.subplots(figsize=(10, 3.8))
                fig.patch.set_facecolor("#FFFFFF")
                ax.set_facecolor("#F8FAFC")
                x = np.arange(len(hourly["hour"]))
                w = 0.35
                ax.bar(x - w/2, hourly["boardings"], width=w, color="#0284C7", label="Boardings", edgecolor="none")
                ax.bar(x + w/2, hourly["alightings"], width=w, color="#38BDF8", label="Alightings", edgecolor="none")
                ax.set_xticks(x)
                ax.set_xticklabels([f"{h:02d}:00" for h in hourly["hour"]])
                ax.set_ylabel("Average Passengers")
                ax.legend()
                ax.grid(axis="y", linestyle="--", alpha=0.3)
                for sp in ax.spines.values(): sp.set_color("#E2E8F0")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

            with t2:
                st.subheader("Corridor Occupancy Comparison")
                st.caption("Comparison of average bus occupancy across corridors:")
                c_agg = fdf.groupby("corridor_id").agg(avg_o=("occupancy_pct", "mean"), avg_b=("boardings", "mean")).reset_index()
                fig, ax = plt.subplots(figsize=(9, 3.8))
                fig.patch.set_facecolor("#FFFFFF")
                ax.set_facecolor("#F8FAFC")
                ax.bar(c_agg["corridor_id"], c_agg["avg_o"], color="#0284C7", width=0.45, edgecolor="none")
                ax.set_ylabel("Average Occupancy (%)")
                ax.grid(axis="y", linestyle="--", alpha=0.3)
                for sp in ax.spines.values(): sp.set_color("#E2E8F0")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

            with t3:
                st.subheader("Top Busy Stops by Boarding Volume")
                st.caption("Transit stops with highest average boarding demand:")
                stop_rank = fdf.groupby("stop_name")["boardings"].mean().reset_index().sort_values("boardings", ascending=False).head(12)
                stop_rank["clean"] = stop_rank["stop_name"].apply(clean_stop)
                fig, ax = plt.subplots(figsize=(9, 4))
                fig.patch.set_facecolor("#FFFFFF")
                ax.set_facecolor("#F8FAFC")
                ax.barh(stop_rank["clean"][::-1], stop_rank["boardings"][::-1], color="#0284C7", edgecolor="none")
                ax.set_xlabel("Average Boardings (pax)")
                for sp in ax.spines.values(): sp.set_color("#E2E8F0")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

            with t4:
                st.subheader("Weekday vs Weekend Demand Patterns")
                st.caption("Differences in passenger load between working weekdays and weekends:")
                we = fdf.groupby("is_weekend")[["boardings", "occupancy_pct"]].mean().reset_index()
                we["label"] = we["is_weekend"].map({0: "Weekday", 1: "Weekend"})
                st.dataframe(we.rename(columns={"label": "Day Type", "boardings": "Avg Boardings (pax)", "occupancy_pct": "Avg Occupancy (%)"}), use_container_width=True, hide_index=True)


# =============================================================================
# 6. PAGE — ABOUT & HELP (Platform Guide & FAQs)
# =============================================================================
elif query_p == "about":
    with st.container(key="content_grid"):
        st.markdown("""
        <div class="page-title-card">
            <h1>About & Help</h1>
            <p>Everything you need to know about SmartTransit AI, how bus crowd prediction works, FAQs, and system guidelines.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="background:#FFFFFF;border-radius:12px;border:1px solid #E2E8F0;padding:22px;margin-bottom:18px;box-shadow:0 2px 8px rgba(15,23,42,0.03);">
            <h3 style="margin-top:0;color:#0F172A;font-size:1.15rem;">1. About SMARTTRANSIT AI</h3>
            <p style="color:#475569;line-height:1.65;font-size:0.92rem;margin:0;">
                <b>SmartTransit AI</b> is an intelligent urban mobility platform developed to predict public bus crowding before passengers board.
                Unpredictable bus crowding leads to commuter anxiety, extended waiting periods at stops, and uneven passenger distribution across bus services.
                SmartTransit AI analyzes historical boarding patterns, stop sequences, and temporal demand variations to deliver accurate occupancy predictions,
                empowering passengers to plan smoother, more comfortable daily journeys.
            </p>
        </div>

        <div style="background:#FFFFFF;border-radius:12px;border:1px solid #E2E8F0;padding:22px;margin-bottom:18px;box-shadow:0 2px 8px rgba(15,23,42,0.03);">
            <h3 style="margin-top:0;color:#0F172A;font-size:1.15rem;">2. How Bus Crowd Prediction Works</h3>
            <p style="color:#475569;line-height:1.65;font-size:0.92rem;">
                Our machine learning system follows an end-to-end data pipeline:
            </p>
            <div style="display:grid;grid-template-columns:repeat(auto-fit, minmax(220px, 1fr));gap:14px;margin-top:12px;">
                <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:14px;">
                    <div style="font-weight:700;color:#0284C7;font-size:0.86rem;margin-bottom:4px;">1. Commuter Records</div>
                    <div style="color:#64748B;font-size:0.80rem;line-height:1.5;">Ingests stop-level ticketing, route topology, and boarding/alighting counts.</div>
                </div>
                <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:14px;">
                    <div style="font-weight:700;color:#0284C7;font-size:0.86rem;margin-bottom:4px;">2. Feature Engineering</div>
                    <div style="color:#64748B;font-size:0.80rem;line-height:1.5;">Extracts hour of day, day of week, weekend flags, time of day, and stop sequence.</div>
                </div>
                <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:14px;">
                    <div style="font-weight:700;color:#0284C7;font-size:0.86rem;margin-bottom:4px;">3. Machine Learning Models</div>
                    <div style="color:#64748B;font-size:0.80rem;line-height:1.5;">Gradient Boosting Regressors predict occupancy %; Random Forests classify crowd level.</div>
                </div>
                <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:14px;">
                    <div style="font-weight:700;color:#0284C7;font-size:0.86rem;margin-bottom:4px;">4. Passenger Guidance</div>
                    <div style="color:#64748B;font-size:0.80rem;line-height:1.5;">Returns instant occupancy gauges, estimated seats, and less-crowded alternative routes.</div>
                </div>
            </div>
        </div>

        <div style="background:#FFFFFF;border-radius:12px;border:1px solid #E2E8F0;padding:22px;margin-bottom:18px;box-shadow:0 2px 8px rgba(15,23,42,0.03);">
            <h3 style="margin-top:0;color:#0F172A;font-size:1.15rem;">3. Understanding Crowd Levels</h3>
            <div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:14px;margin-top:12px;">
                <div style="background:#ECFDF5;border:1px solid #A7F3D0;border-radius:10px;padding:14px;">
                    <span class="csc-badge c-badge-low">Low Crowd (&lt; 40%)</span>
                    <div style="font-weight:700;color:#065F46;font-size:0.92rem;margin:8px 0 4px;">Comfortable Seating</div>
                    <div style="color:#047857;font-size:0.80rem;line-height:1.5;">Plenty of seats available. Boarding and alighting are quick and relaxed.</div>
                </div>
                <div style="background:#FFFBEB;border:1px solid #FDE68A;border-radius:10px;padding:14px;">
                    <span class="csc-badge c-badge-med">Medium Crowd (40% &ndash; 70%)</span>
                    <div style="font-weight:700;color:#92400E;font-size:0.92rem;margin:8px 0 4px;">Moderate Load</div>
                    <div style="color:#B45309;font-size:0.80rem;line-height:1.5;">Normal commuter volume. Most passengers find seating; limited standing room.</div>
                </div>
                <div style="background:#FEF2F2;border:1px solid #FECACA;border-radius:10px;padding:14px;">
                    <span class="csc-badge c-badge-high">High Crowd (&gt; 70%)</span>
                    <div style="font-weight:700;color:#991B1B;font-size:0.92rem;margin:8px 0 4px;">Peak Congestion</div>
                    <div style="color:#B91C1C;font-size:0.80rem;line-height:1.5;">Heavy passenger volume. Standing room only; consider travelling earlier or later.</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 4. Frequently Asked Questions (FAQ)")
        with st.expander("Does SmartTransit AI track live buses using GPS?"):
            st.write("No. SmartTransit AI is a machine learning prediction system, not a live GPS tracker. It calculates expected passenger crowding by analyzing historical ticketing demand, schedule sequences, and commuter trends across active corridors.")

        with st.expander("How can I find the least-crowded bus for my commute?"):
            st.write("Navigate to the **Plan Your Journey** page, select your starting stop and destination, and choose your departure date. The system automatically highlights the least-crowded bus with a 'Recommended Choice' badge and displays an hourly timetable comparison so you can choose the most comfortable travel window.")

        with st.expander("What bus capacity is assumed in the predictions?"):
            st.write(f"The system models standard urban city transit buses with a nominal capacity of {V3_CAPACITY} seated passengers. Occupancy percentages reflect the proportion of this capacity currently utilized.")

        with st.expander("How accurate are the predictions?"):
            st.write("The models achieve an R² score of 0.664 on passenger boardings and an overall crowd classification accuracy of 78.4% (with 74.6% recall on High Crowd peak scenarios) evaluated on independent test sets.")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style="background:#FFF7ED;border:1px solid #FFEDD5;border-radius:12px;padding:18px;margin-bottom:18px;">
            <div style="font-weight:700;color:#9A3412;font-size:0.92rem;margin-bottom:4px;">5. System Limitations & Disclaimer</div>
            <div style="color:#C2410C;font-size:0.82rem;line-height:1.6;">
                SmartTransit AI predictions represent expected passenger crowding under standard operating conditions.
                Actual on-board crowding may differ due to unexpected weather conditions, public holidays, regional festivals, road accidents, or temporary transit route diversions.
            </div>
        </div>

        <div style="background:#FFFFFF;border-radius:12px;border:1px solid #E2E8F0;padding:18px;box-shadow:0 2px 8px rgba(15,23,42,0.03);">
            <div style="font-weight:700;color:#0F172A;font-size:0.92rem;margin-bottom:6px;">6. Technology Stack</div>
            <div style="color:#64748B;font-size:0.82rem;line-height:1.6;">
                <b>Machine Learning:</b> Scikit-Learn (HistGradientBoostingRegressor & RandomForestClassifier)<br>
                <b>Web Framework:</b> Streamlit 1.x &bull; <b>Mapping:</b> PyDeck & Carto Light<br>
                <b>Data Processing:</b> Pandas, NumPy, Matplotlib &bull; <b>Design System:</b> Inter Typography, Transit Blue & Navy
            </div>
        </div>
        """, unsafe_allow_html=True)



# =============================================================================
# DATASET MANAGEMENT PAGE (Administrative / Technical)
# Accessible via top header "⚙️ Dataset Management" or footer link ?p=datasets
# =============================================================================
elif query_p == "datasets":
    with st.container(key="content_grid"):
        st.markdown("""
        <div style="max-width: 860px; margin: 0 auto;">
            <div class="page-title-card" style="margin: 20px 0 24px 0; padding: 22px 26px;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                    <div>
                        <h1 style="color:#0F172A; font-size:1.50rem; font-weight:800; margin:0 0 4px 0;">Dataset Management</h1>
                        <p style="color:#64748B; font-size:0.88rem; margin:0;">Select a preloaded dataset or upload a new one to update crowd predictions across the platform.</p>
                    </div>
                    <a href="?p=home" target="_self" style="color:#0284C7; font-size:0.84rem; font-weight:600; text-decoration:none;">&larr; Back to Home</a>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        cfg = get_active_config()
        active_type = cfg.get("dataset_type", "Template")
        is_template_active = "Template" in active_type
        is_cbe_active = "Coimbatore" in active_type
        is_custom_active = (not is_template_active) and (not is_cbe_active)

        st.markdown('<div style="max-width: 860px; margin: 0 auto;">', unsafe_allow_html=True)

        # ─────────────────────────────────────────────────────────────────────
        # 1. SECTION 1 — CHOOSE YOUR DATASET
        # ─────────────────────────────────────────────────────────────────────
        st.markdown("""
        <div style="margin-bottom:14px;">
            <div style="font-size:1.12rem; font-weight:700; color:#0F172A;">Choose Your Dataset</div>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2, gap="medium")

        # Card 1: Template Dataset
        with col1:
            active_badge_template = '<span style="background:#ECFDF5; color:#047857; font-size:0.72rem; font-weight:700; padding:3px 9px; border-radius:12px; border:1px solid #A7F3D0; float:right;">● Active</span>' if is_template_active else ''
            card_border_t = "#0284C7" if is_template_active else "#E2E8F0"
            st.markdown(f"""
            <div style="background:#FFFFFF; border:1.5px solid {card_border_t}; border-radius:12px; padding:18px 20px; min-height:105px; box-shadow:0 1px 3px rgba(15,23,42,0.03);">
                <div style="margin-bottom:6px;">
                    {active_badge_template}
                    <div style="font-weight:700; font-size:1.02rem; color:#0F172A;">Template Dataset</div>
                </div>
                <div style="color:#64748B; font-size:0.85rem; line-height:1.45;">
                    Default sample transit data.
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            if is_template_active:
                st.button("✓ Template Active", key="btn_template_active", disabled=True, use_container_width=True)
            else:
                if st.button("Use Template Dataset", key="btn_use_template", type="primary", use_container_width=True):
                    restore_template_dataset()
                    st.cache_data.clear()
                    st.cache_resource.clear()
                    st.session_state.pop("dm_uploaded_df", None)
                    st.session_state.pop("dm_validation_report", None)
                    st.session_state.pop("dm_validation_passed", None)
                    st.session_state.pop("dm_clean_df", None)
                    st.success("Template Dataset activated successfully.")
                    st.rerun()

        # Card 2: Coimbatore Dataset
        with col2:
            active_badge_cbe = '<span style="background:#ECFDF5; color:#047857; font-size:0.72rem; font-weight:700; padding:3px 9px; border-radius:12px; border:1px solid #A7F3D0; float:right;">● Active</span>' if is_cbe_active else ''
            card_border_c = "#0284C7" if is_cbe_active else "#E2E8F0"
            st.markdown(f"""
            <div style="background:#FFFFFF; border:1.5px solid {card_border_c}; border-radius:12px; padding:18px 20px; min-height:105px; box-shadow:0 1px 3px rgba(15,23,42,0.03);">
                <div style="margin-bottom:6px;">
                    {active_badge_cbe}
                    <div style="font-weight:700; font-size:1.02rem; color:#0F172A;">Coimbatore Dataset</div>
                </div>
                <div style="color:#64748B; font-size:0.85rem; line-height:1.45;">
                    Local prototype transit data.
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            if is_cbe_active:
                st.button("✓ Coimbatore Active", key="btn_cbe_active", disabled=True, use_container_width=True)
            else:
                if st.button("Use Coimbatore Dataset", key="btn_use_cbe", type="primary", use_container_width=True):
                    cbe_df = pd.read_csv(COIMBATORE_CSV)
                    is_valid, report, clean_df = validate_transit_dataset(cbe_df)
                    if is_valid:
                        activate_uploaded_dataset(clean_df, "coimbatore_longdistance_v3.csv")
                        st.cache_data.clear()
                        st.cache_resource.clear()
                        st.session_state.pop("dm_uploaded_df", None)
                        st.session_state.pop("dm_validation_report", None)
                        st.session_state.pop("dm_validation_passed", None)
                        st.session_state.pop("dm_clean_df", None)
                        st.success("Coimbatore Dataset activated successfully.")
                        st.rerun()

        # Optional Expandable Section: Dataset Details
        with st.expander("Dataset Details", expanded=False):
            try:
                df_active, meta_active = get_active_dataset_and_meta()
                st.markdown(f"""
                <div style="font-size:0.85rem; color:#475569; line-height:1.8;">
                    <b>Active Dataset:</b> {meta_active.get('dataset_name', 'Unknown')}<br>
                    <b>Dataset Type:</b> {meta_active.get('dataset_type', 'Unknown')}<br>
                    <b>Source File:</b> <code>{meta_active.get('source_filename', 'Unknown')}</code><br>
                    <b>Total Records:</b> {meta_active.get('total_records', 0):,}<br>
                    <b>Corridors ({meta_active.get('routes_count', 0)}):</b> {', '.join(meta_active.get('corridors', []))}<br>
                    <b>Unique Stops:</b> {meta_active.get('stops_count', 0)}<br>
                    <b>Status:</b> {meta_active.get('status', 'Active')}<br>
                    <b>Last Activated:</b> {meta_active.get('last_activated', 'Unknown')}
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.caption(f"Details unavailable: {e}")

        st.markdown("<hr style='border:0; border-top:1px solid #E2E8F0; margin:24px 0;'>", unsafe_allow_html=True)

        # ─────────────────────────────────────────────────────────────────────
        # 2. SECTION 2 — UPLOAD CUSTOM DATASET
        # ─────────────────────────────────────────────────────────────────────
        st.markdown("""
        <div style="margin-bottom:12px;">
            <div style="font-size:1.12rem; font-weight:700; color:#0F172A;">Upload Your Own Dataset</div>
            <div style="font-size:0.85rem; color:#64748B; margin-top:2px;">Upload a CSV file containing transit data.</div>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload CSV",
            type=["csv"],
            label_visibility="collapsed",
            key="simple_csv_uploader"
        )

        has_valid_upload = False

        if uploaded_file is not None:
            try:
                df_up = pd.read_csv(uploaded_file)
                st.session_state["dm_uploaded_df"] = df_up
                st.session_state["dm_uploaded_filename"] = uploaded_file.name

                is_valid, report, clean_df = validate_transit_dataset(df_up)
                st.session_state["dm_validation_report"] = report
                st.session_state["dm_validation_passed"] = is_valid
                st.session_state["dm_clean_df"] = clean_df

                if is_valid:
                    has_valid_upload = True
                    st.markdown(f"""
                    <div style="background:#ECFDF5; border:1px solid #A7F3D0; border-radius:10px; padding:12px 16px; margin:12px 0 10px 0; display:flex; align-items:center; gap:10px;">
                        <span style="color:#047857; font-size:1.1rem; font-weight:800;">✓</span>
                        <div>
                            <div style="color:#065F46; font-size:0.88rem; font-weight:700;">Dataset is valid and ready to activate.</div>
                            <div style="color:#047857; font-size:0.80rem;">{uploaded_file.name} &middot; {len(df_up):,} records &middot; {report.get('corridors_count', 0)} corridors detected</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.dataframe(df_up.head(3), use_container_width=True, hide_index=True)
                else:
                    st.markdown(f"""
                    <div style="background:#FEF2F2; border:1px solid #FECACA; border-radius:10px; padding:12px 16px; margin:12px 0 10px 0; display:flex; align-items:center; gap:10px;">
                        <span style="color:#B91C1C; font-size:1.1rem; font-weight:800;">✕</span>
                        <div>
                            <div style="color:#991B1B; font-size:0.88rem; font-weight:700;">Dataset has errors that must be corrected.</div>
                            <div style="color:#B91C1C; font-size:0.80rem;">{uploaded_file.name} could not be validated.</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    if report.get("errors"):
                        for err in report["errors"]:
                            st.markdown(f"<div style='color:#DC2626; font-size:0.82rem; margin-left:14px;'>• {err}</div>", unsafe_allow_html=True)

                if report.get("warnings") or report.get("detected_corridors"):
                    with st.expander("Validation Details", expanded=False):
                        if report.get("detected_corridors"):
                            st.caption(f"Detected Corridors: {', '.join(report['detected_corridors'])}")
                        if report.get("warnings"):
                            for w in report["warnings"]:
                                st.caption(f"• {w}")

            except Exception as e:
                st.error(f"Error reading CSV file: {e}")
        else:
            st.session_state.pop("dm_uploaded_df", None)
            st.session_state.pop("dm_uploaded_filename", None)
            st.session_state.pop("dm_validation_report", None)
            st.session_state.pop("dm_validation_passed", None)
            st.session_state.pop("dm_clean_df", None)

        st.markdown("<hr style='border:0; border-top:1px solid #E2E8F0; margin:24px 0;'>", unsafe_allow_html=True)

        # ─────────────────────────────────────────────────────────────────────
        # 3. SECTION 3 — ACTIVATE DATASET
        # ─────────────────────────────────────────────────────────────────────
        st.markdown("""
        <div style="margin-bottom:12px;">
            <div style="font-size:1.12rem; font-weight:700; color:#0F172A;">Activate Dataset</div>
        </div>
        """, unsafe_allow_html=True)

        if has_valid_upload and st.session_state.get("dm_clean_df") is not None:
            fname = st.session_state.get("dm_uploaded_filename", "custom_dataset.csv")
            if st.button("Activate Selected Dataset", type="primary", use_container_width=True, key="btn_activate_custom"):
                clean_df = st.session_state["dm_clean_df"]
                new_cfg = activate_uploaded_dataset(clean_df, fname)
                st.cache_data.clear()
                st.cache_resource.clear()
                st.session_state.pop("dm_uploaded_df", None)
                st.session_state.pop("dm_uploaded_filename", None)
                st.session_state.pop("dm_validation_report", None)
                st.session_state.pop("dm_validation_passed", None)
                st.session_state.pop("dm_clean_df", None)
                st.success(f"Dataset '{new_cfg['dataset_name']}' activated successfully.")
                st.rerun()
        else:
            st.button("Activate Selected Dataset", disabled=True, use_container_width=True, key="btn_activate_disabled")
            if is_custom_active:
                st.caption(f"Currently active custom dataset: {cfg.get('dataset_name')}")
            else:
                st.caption("Select a dataset above or upload a valid CSV file to activate.")

        st.markdown('</div>', unsafe_allow_html=True)

# =============================================================================
# 7. SEPARATE SECTION — DEVELOPER & ML EVALUATION (Technical Tools)
# =============================================================================
elif query_p == "technical":
    with st.container(key="content_grid"):
        st.markdown("""
        <div class="page-title-card">
            <h1>Developer & Machine Learning Evaluation</h1>
            <p>Technical evaluation metrics, regression performance, confusion matrices, and raw transport dataset exploration.</p>
        </div>
        """, unsafe_allow_html=True)

        t_eval, t_data = st.tabs(["Model Architecture & Performance", "Raw Transport Dataset Explorer"])

        with t_eval:
            m1, m2, m3, m4 = st.columns(4)
            with m1: render_metric("Boardings R²", "0.664", "HistGradientBoosting")
            with m2: render_metric("Alightings R²", "0.588", "Random Forest")
            with m3: render_metric("Occupancy MAE", "9.895%", "HistGradientBoosting")
            with m4: render_metric("Classification Acc.", "78.4%", "Random Forest Classifier")

            st.markdown("<br>", unsafe_allow_html=True)
            summary_data = [
                {"Target": "Passenger Boardings", "Technique": "HistGradientBoosting Regressor", "MAE": "2.155", "RMSE": "2.880", "R² Score": "0.664"},
                {"Target": "Passenger Alightings", "Technique": "Random Forest Regressor", "MAE": "2.281", "RMSE": "3.015", "R² Score": "0.588"},
                {"Target": "Bus Occupancy %", "Technique": "HistGradientBoosting Regressor", "MAE": "9.895%", "RMSE": "13.064%", "R² Score": "0.582"},
                {"Target": "Crowd Classification", "Technique": "Random Forest Classifier", "Accuracy": "78.4%", "Macro F1": "0.538", "High Recall": "74.6%"},
            ]
            st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

            if os.path.exists(REPORTS["local_boardings_png"]) or os.path.exists(REPORTS["local_cm_png"]):
                st.markdown("---")
                st.markdown("#### Regression & Confusion Matrix Visualizations")
                v1, v2 = st.columns(2)
                with v1:
                    if os.path.exists(REPORTS["local_boardings_png"]):
                        st.image(REPORTS["local_boardings_png"], caption="Boardings Regression (MAE / RMSE / R²)", use_container_width=True)
                with v2:
                    if os.path.exists(REPORTS["local_cm_png"]):
                        st.image(REPORTS["local_cm_png"], caption="Crowd Classification Confusion Matrix", use_container_width=True)

        with t_data:
            df_v3 = load_v3()
            with st.container(border=True):
                d1, d2, d3 = st.columns(3)
                with d1: sel_c = st.multiselect("Corridors", sorted(df_v3["corridor_id"].unique()), default=sorted(df_v3["corridor_id"].unique()), key="exp_c")
                with d2: sel_tod = st.multiselect("Time of Day", ["Morning", "Afternoon", "Evening"], default=["Morning", "Afternoon", "Evening"], key="exp_tod")
                with d3: sel_dem = st.multiselect("Crowd Level", ["Low", "Medium", "High"], default=["Low", "Medium", "High"], key="exp_dem")

            f_data = df_v3.copy()
            if sel_c: f_data = f_data[f_data["corridor_id"].isin(sel_c)]
            if sel_tod: f_data = f_data[f_data["time_of_day"].isin(sel_tod)]
            if sel_dem: f_data = f_data[f_data["demand_level"].isin(sel_dem)]

            st.caption(f"Showing {min(400, len(f_data)):,} of {len(f_data):,} records")
            show_cols = ["corridor_id", "route_name", "stop_sequence", "stop_name", "service_date", "hour", "time_of_day", "boardings", "alightings", "occupancy_pct", "demand_level"]
            st.dataframe(f_data[show_cols].head(400), use_container_width=True, hide_index=True)

            csv = f_data[show_cols].to_csv(index=False).encode("utf-8")
            st.download_button("Download Filtered Data (CSV)", data=csv, file_name="smarttransit_filtered_data.csv", mime="text/csv")


# ─────────────────────────────────────────────────────────────────────────────
# SHARED FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer-bar">
    <div><b>SmartTransit AI</b> &middot; Public Transportation Crowding Prediction System</div>
    <div style="margin-top:6px;font-size:0.78rem;color:#64748B;">
        <a href="?p=home" style="color:#64748B;text-decoration:none;margin:0 6px;">Home</a> &bull;
        <a href="?p=plan" style="color:#64748B;text-decoration:none;margin:0 6px;">Plan Your Journey</a> &bull;
        <a href="?p=crowd" style="color:#64748B;text-decoration:none;margin:0 6px;">Check Bus Crowding</a> &bull;
        <a href="?p=map" style="color:#64748B;text-decoration:none;margin:0 6px;">Live Crowd Map</a> &bull;
        <a href="?p=insights" style="color:#64748B;text-decoration:none;margin:0 6px;">Route Insights</a> &bull;
        <a href="?p=about" style="color:#64748B;text-decoration:none;margin:0 6px;">About & Help</a> &bull;
        <a href="?p=technical" style="color:#0284C7;font-weight:600;text-decoration:none;margin:0 6px;">Developer & ML Evaluation</a> &bull;
        <a href="?p=datasets" style="color:#9333EA;font-weight:600;text-decoration:none;margin:0 6px;">Dataset Management</a>
    </div>
    <div style="margin-top:6px;font-size:0.72rem;color:#94A3B8;">Powered by Scikit-Learn & PyDeck &middot; Urban Mobility AI Project</div>
</div>
""", unsafe_allow_html=True)
