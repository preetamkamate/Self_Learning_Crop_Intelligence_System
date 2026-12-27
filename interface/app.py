"""
Crop Intelligence System — Vibrant, Responsive Agritech Streamlit Interface.

Features:
- Clean, high-contrast header ("Crop Intelligence System") with top-right 3-dot (⋮)
  NPK & soil pH configuration popover.
- Responsive centered layout (max-width: 820px) tailored for both laptop and mobile.
- High-contrast assistant cards (#1E293B on #F0FDF4/#FFFFFF with #10B981 border)
  and user bubbles (#FFFFFF on emerald gradient).
- Fixed bottom chat input bar with embedded `+` attachment & drag-and-drop image upload,
  free of dark-mode clashes or double-box artifacts.
"""
from __future__ import annotations

import html
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from interface.motion_layer import (
    attach_parallax_controller,
    render_farm_backdrop,
    render_farm_hero,
)
from src.config import DEFAULT_MODEL, strip_emojis
from src.orchestrator.router import CropRouter
from src.rag.kb_retriever import KnowledgeBaseRetriever

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Crop Intelligence System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# High-contrast, responsive agritech CSS overriding dark/light browser defaults
st.markdown(
    """
    <style>
    :root {
        color-scheme: light; /* CHANGED */
        --cis-bg: #F8FAFC;
        --cis-surface: #FFFFFF;
        --cis-mint: #F0FDF4;
        --cis-emerald: #10B981;
        --cis-emerald-dark: #047857;
        --cis-teal: #0D9488;
        --cis-amber: #F59E0B;
        --cis-amber-bg: #FEF3C7;
        --cis-amber-text: #92400E;
        --cis-text: #1E293B;
        --cis-muted: #475569;
        --cis-border: #CBD5E1;
    }

    /* Hide sidebar control and footer while keeping header clean and light */
    [data-testid="collapsedControl"],
    [data-testid="stSidebar"],
    footer {
        display: none !important;
    }

    html,
    body,
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: linear-gradient(180deg, #ECFDF5 0%, #F8FAFC 26%, #F8FAFC 100%) !important;
        color: #1E293B !important;
        color-scheme: light !important; /* CHANGED */
        scroll-padding-bottom: calc(10.5rem + env(safe-area-inset-bottom, 0px)) !important; /* CHANGED */
        overflow-x: hidden !important;
    }

    /* Remove harsh black top bar; blend cleanly with botanical background */
    [data-testid="stHeader"] {
        background: rgba(248, 250, 252, 0.94) !important; /* CHANGED */
        backdrop-filter: blur(10px) !important;
        border-bottom: 1px solid rgba(16, 185, 129, 0.18) !important; /* CHANGED */
        color: #0F172A !important; /* CHANGED */
        z-index: 80 !important; /* CHANGED */
    }

    [data-testid="stToolbar"],
    [data-testid="stToolbar"] button,
    [data-testid="stToolbar"] svg {
        color: #0F172A !important; /* CHANGED */
        fill: #0F172A !important; /* CHANGED */
        opacity: 1 !important; /* CHANGED */
    }

    /* Full-width responsive main container aligned cleanly across all viewports */
    .block-container,
    [data-testid="stMainBlockContainer"] {
        max-width: 100% !important;
        width: 100% !important;
        padding: 4.5rem clamp(0.75rem, 2.5vw, 2.25rem) calc(10rem + env(safe-area-inset-bottom, 0px)) clamp(0.75rem, 2.5vw, 2.25rem) !important; /* CHANGED */
        margin: 0 auto !important;
        box-sizing: border-box !important;
    }

    /* Force legible text colors globally so dark-mode overrides never hide text */
    .stApp p,
    .stApp li,
    .stApp span,
    .stApp label,
    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp h4,
    [data-testid="stCaptionContainer"], /* CHANGED */
    [data-testid="stCaptionContainer"] *, /* CHANGED */
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] strong {
        color: #111827 !important; /* CHANGED */
    }

    .stApp a, /* CHANGED */
    [data-testid="stMarkdownContainer"] a { /* CHANGED */
        color: #047857 !important; /* CHANGED */
        text-decoration: underline !important; /* CHANGED */
    } /* CHANGED */

    /* High-contrast expanders & code blocks (override Streamlit dark-mode slate surfaces) */ /* CHANGED */
    [data-testid="stExpander"], /* CHANGED */
    [data-testid="stExpander"] details { /* CHANGED */
        background-color: #F8FAFC !important; /* CHANGED */
        border: 1px solid #CBD5E1 !important; /* CHANGED */
        border-radius: 12px !important; /* CHANGED */
        color: #0F172A !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stExpander"] summary, /* CHANGED */
    [data-testid="stExpander"] summary *, /* CHANGED */
    [data-testid="stExpander"] svg { /* CHANGED */
        color: #0F172A !important; /* CHANGED */
        fill: #0F172A !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stCode"], /* CHANGED */
    [data-testid="stCode"] pre, /* CHANGED */
    [data-testid="stCode"] code, /* CHANGED */
    .stApp pre, /* CHANGED */
    .stApp code { /* CHANGED */
        background-color: #F1F5F9 !important; /* CHANGED */
        color: #0F172A !important; /* CHANGED */
        border-color: #CBD5E1 !important; /* CHANGED */
    } /* CHANGED */

    /* Keep header horizontal row side-by-side on all viewports */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) {
        display: flex !important;
        flex-direction: row !important;
        align-items: center !important;
        justify-content: space-between !important;
        flex-wrap: nowrap !important;
        gap: 0.75rem !important;
        background: #FFFFFF !important;
        border: 1px solid #D1FAE5 !important;
        border-radius: 16px !important;
        padding: 0.85rem 1.1rem !important;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.08) !important;
        margin-bottom: 0.75rem !important;
        position: relative !important; /* CHANGED */
        z-index: 20 !important; /* CHANGED */
        overflow: visible !important; /* CHANGED */
    }

    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) > div:first-child {
        flex: 1 1 auto !important;
        min-width: 0 !important;
    }

    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) > div:nth-child(2), /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) > div:last-child {
        flex: 0 0 auto !important;
        width: auto !important;
        display: flex !important;
        justify-content: flex-end !important;
        align-items: center !important; /* CHANGED */
    }

    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"], /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[kind="secondary"] { /* CHANGED */
        background: #ECFDF5 !important; /* CHANGED */
        background-color: #ECFDF5 !important; /* CHANGED */
        border: 1.5px solid #047857 !important; /* CHANGED */
        color: #064E3B !important; /* CHANGED */
        border-radius: 999px !important; /* CHANGED */
        font-size: 0.82rem !important; /* CHANGED */
        font-weight: 700 !important; /* CHANGED */
        white-space: nowrap !important; /* CHANGED */
        min-height: 2.55rem !important; /* CHANGED */
        padding: 0.35rem 0.9rem !important; /* CHANGED */
        box-shadow: 0 2px 6px rgba(6, 78, 59, 0.14) !important; /* CHANGED */
        opacity: 1 !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button span, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button div, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"] p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"] span { /* CHANGED */
        color: #064E3B !important; /* CHANGED */
        opacity: 1 !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button:hover, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button:focus-visible, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"]:hover, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"]:focus-visible { /* CHANGED */
        background: #047857 !important; /* CHANGED */
        background-color: #047857 !important; /* CHANGED */
        border-color: #064E3B !important; /* CHANGED */
        color: #FFFFFF !important; /* CHANGED */
        outline: 3px solid #10B981 !important; /* CHANGED */
        outline-offset: 2px !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button:hover p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button:hover span, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"]:hover p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"]:hover span { /* CHANGED */
        color: #FFFFFF !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button:active { /* CHANGED */
        background: #064E3B !important; /* CHANGED */
        background-color: #064E3B !important; /* CHANGED */
        color: #ECFDF5 !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button:active p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button:active span { /* CHANGED */
        color: #ECFDF5 !important; /* CHANGED */
    } /* CHANGED */

    .cis-title {
        font-size: 1.4rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #064E3B !important;
        margin: 0;
        line-height: 1.25;
    }

    .cis-subtitle {
        font-size: 0.8rem;
        color: #475569 !important;
        margin-top: 0.2rem;
        line-height: 1.35;
    }

    .cis-npk-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.45rem;
    }

    .cis-amber-badge {
        display: inline-flex;
        align-items: center;
        background-color: #FEF3C7 !important;
        color: #92400E !important;
        border: 1px solid #F59E0B !important;
        border-radius: 999px;
        padding: 0.14rem 0.6rem;
        font-size: 0.74rem;
        font-weight: 600;
    }

    /* Top-right 3-dot (⋮) popover button */
    div[data-testid="stPopover"] { /* CHANGED */
        display: flex !important; /* CHANGED */
        justify-content: flex-end !important; /* CHANGED */
        overflow: visible !important; /* CHANGED */
    } /* CHANGED */

    div[data-testid="stPopover"] > button {
        display: inline-flex !important; /* CHANGED */
        align-items: center !important; /* CHANGED */
        justify-content: center !important; /* CHANGED */
        gap: 0.15rem !important; /* CHANGED */
        border-radius: 999px !important;
        border: 2px solid #047857 !important; /* CHANGED */
        background-color: #ECFDF5 !important;
        color: #064E3B !important; /* CHANGED */
        font-size: 1.35rem !important; /* CHANGED */
        font-weight: 700 !important;
        line-height: 1 !important; /* CHANGED */
        white-space: nowrap !important; /* CHANGED */
        min-height: 2.75rem !important; /* CHANGED */
        min-width: 2.75rem !important; /* CHANGED */
        width: auto !important; /* CHANGED */
        padding: 0 0.7rem !important; /* CHANGED */
        box-shadow: 0 2px 6px rgba(6, 78, 59, 0.18) !important; /* CHANGED */
        opacity: 1 !important; /* CHANGED */
        overflow: visible !important; /* CHANGED */
        transition: all 0.15s ease !important;
    }

    div[data-testid="stPopover"] > button:hover, /* CHANGED */
    div[data-testid="stPopover"] > button:focus-visible { /* CHANGED */
        background-color: #047857 !important; /* CHANGED */
        border-color: #064E3B !important; /* CHANGED */
        color: #FFFFFF !important;
    }

    div[data-testid="stPopover"] > button p,
    div[data-testid="stPopover"] > button span, /* CHANGED */
    div[data-testid="stPopover"] > button div { /* CHANGED */
        color: inherit !important;
        opacity: 1 !important; /* CHANGED */
    }

    div[data-testid="stPopover"] > button svg { /* CHANGED */
        color: inherit !important; /* CHANGED */
        fill: currentColor !important; /* CHANGED */
        stroke: currentColor !important; /* CHANGED */
        opacity: 1 !important; /* CHANGED */
    } /* CHANGED */

    /* Popover body contrast & inputs */
    [data-testid="stPopoverBody"] {
        background-color: #FFFFFF !important;
        color: #111827 !important; /* CHANGED */
        border: 1px solid #10B981 !important; /* CHANGED */
        border-radius: 16px !important;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.18) !important; /* CHANGED */
        z-index: 120 !important; /* CHANGED */
    }

    [data-testid="stPopoverBody"] label,
    [data-testid="stPopoverBody"] p,
    [data-testid="stPopoverBody"] h4,
    [data-testid="stPopoverBody"] span, /* CHANGED */
    [data-testid="stPopoverBody"] div { /* CHANGED */
        color: #111827 !important; /* CHANGED */
    }

    [data-testid="stPopoverBody"] input {
        background-color: #F8FAFC !important;
        color: #111827 !important; /* CHANGED */
        -webkit-text-fill-color: #111827 !important; /* CHANGED */
        border-color: #94A3B8 !important; /* CHANGED */
    }

    [data-testid="stPopoverBody"] button:not([kind="primary"]) { /* CHANGED */
        background-color: #F1F5F9 !important; /* CHANGED */
        color: #0F172A !important; /* CHANGED */
        border-color: #CBD5E1 !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stPopoverBody"] button:not([kind="primary"]) svg { /* CHANGED */
        fill: #0F172A !important; /* CHANGED */
        color: #0F172A !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stPopoverBody"] [data-testid="stNumberInputContainer"] { /* CHANGED */
        background-color: #F8FAFC !important; /* CHANGED */
        border-color: #94A3B8 !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stPopoverBody"] [data-baseweb="slider"] [role="slider"] { /* CHANGED */
        background-color: #047857 !important; /* CHANGED */
        border-color: #047857 !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stPopoverBody"] .stButton > button[kind="primary"], /* CHANGED */
    [data-testid="stPopoverBody"] .stButton > button[kind="primary"] * { /* CHANGED */
        background-color: #047857 !important; /* CHANGED */
        color: #FFFFFF !important; /* CHANGED */
    } /* CHANGED */

    /* Welcome Hero Card */
    .cis-welcome {
        text-align: center;
        background: #ffffff !important;
        background-color: #ffffff !important;
        opacity: 1 !important;
        border: 1.5px solid #10b981 !important;
        border-radius: 16px;
        padding: 2rem 1.25rem;
        margin: 0.75rem 0 1.1rem 0;
        box-shadow: 0 6px 20px rgba(16, 185, 129, 0.10);
    }

    .cis-welcome-pill {
        display: inline-block;
        background-color: #D1FAE5;
        color: #065F46 !important;
        border: 1px solid #6EE7B7;
        border-radius: 999px;
        padding: 0.2rem 0.75rem;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }

    .cis-welcome h2 {
        font-size: 1.85rem;
        font-weight: 700;
        color: #064E3B !important;
        margin: 0 0 0.5rem 0;
        line-height: 1.2;
    }

    .cis-welcome p {
        color: #334155 !important;
        font-size: 0.96rem;
        max-width: 560px;
        margin: 0 auto;
        line-height: 1.5;
    }

    /* Primary & Quick-Action Buttons */
    .stButton > button {
        border-radius: 999px !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        padding: 0.55rem 1rem !important;
        min-height: 2.65rem !important;
        transition: transform 0.12s ease, box-shadow 0.15s ease, background-color 0.15s ease !important;
    }

    .stButton > button[kind="primary"] {
        background-color: #10B981 !important;
        border: 1px solid #059669 !important;
        color: #FFFFFF !important;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #059669 !important;
        color: #FFFFFF !important;
    }

    .stButton > button[kind="primary"] p {
        color: #FFFFFF !important;
    }

    /* 3 Vibrant Quick-Action Prompt Chips */
    [data-testid="stElementContainer"]:has(.cis-chips-anchor), /* CHANGED */
    .element-container:has(.cis-chips-anchor), /* CHANGED */
    [data-testid="stMarkdown"]:has(.cis-chips-anchor) { /* CHANGED */
        display: none !important; /* CHANGED */
        height: 0 !important; /* CHANGED */
        min-height: 0 !important; /* CHANGED */
        margin: 0 !important; /* CHANGED */
        padding: 0 !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) {
        display: flex !important; /* CHANGED */
        align-items: stretch !important; /* CHANGED */
        gap: 0.65rem !important;
        margin: 0.35rem 0 1rem 0 !important; /* CHANGED */
    }

    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div { /* CHANGED */
        display: flex !important; /* CHANGED */
        flex-direction: column !important; /* CHANGED */
        justify-content: center !important; /* CHANGED */
        min-width: 0 !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) [data-testid="stVerticalBlock"], /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) [data-testid="stVerticalBlockBorderWrapper"], /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) [data-testid="stElementContainer"], /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) .element-container, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) .stButton { /* CHANGED */
        gap: 0 !important; /* CHANGED */
        margin: 0 !important; /* CHANGED */
        padding: 0 !important; /* CHANGED */
        width: 100% !important; /* CHANGED */
        height: 100% !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) .stButton > button { /* CHANGED */
        display: flex !important; /* CHANGED */
        align-items: center !important; /* CHANGED */
        justify-content: center !important; /* CHANGED */
        width: 100% !important; /* CHANGED */
        height: 100% !important; /* CHANGED */
        min-height: 2.9rem !important; /* CHANGED */
        margin: 0 !important; /* CHANGED */
        text-align: center !important; /* CHANGED */
        opacity: 1 !important; /* CHANGED */
    } /* CHANGED */

    /* Chip 1: Emerald */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(1) .stButton > button {
        background: linear-gradient(135deg, #ECFDF5, #D1FAE5) !important;
        border: 1.5px solid #059669 !important; /* CHANGED */
        color: #064E3B !important; /* CHANGED */
    }
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(1) .stButton > button p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(1) .stButton > button span { /* CHANGED */
        color: #064E3B !important; /* CHANGED */
    }
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(1) .stButton > button:hover {
        background: #059669 !important; /* CHANGED */
        color: #FFFFFF !important;
    }
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(1) .stButton > button:hover p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(1) .stButton > button:hover span { /* CHANGED */
        color: #FFFFFF !important;
    }

    /* Chip 2: Teal */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(2) .stButton > button {
        background: linear-gradient(135deg, #F0FDFA, #CCFBF1) !important;
        border: 1.5px solid #0F766E !important; /* CHANGED */
        color: #134E4A !important; /* CHANGED */
    }
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(2) .stButton > button p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(2) .stButton > button span { /* CHANGED */
        color: #134E4A !important; /* CHANGED */
    }
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(2) .stButton > button:hover {
        background: #0F766E !important; /* CHANGED */
        color: #FFFFFF !important;
    }
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(2) .stButton > button:hover p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(2) .stButton > button:hover span { /* CHANGED */
        color: #FFFFFF !important;
    }

    /* Chip 3: Amber (Light mode: #FEF3C7 bg / #78350F text -> 8.15:1 contrast) */ /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button {
        background: #FEF3C7 !important; /* CHANGED */
        background-color: #FEF3C7 !important; /* CHANGED */
        border: 1.5px solid #B45309 !important; /* CHANGED */
        color: #78350F !important; /* CHANGED */
    }
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button span { /* CHANGED */
        color: #78350F !important; /* CHANGED */
    }
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:hover {
        background: #B45309 !important;
        background-color: #B45309 !important; /* CHANGED */
        border-color: #78350F !important; /* CHANGED */
        color: #FFFFFF !important;
    }
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:hover p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:hover span { /* CHANGED */
        color: #FFFFFF !important;
    }
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:active { /* CHANGED */
        background: #78350F !important; /* CHANGED */
        background-color: #78350F !important; /* CHANGED */
        border-color: #451A03 !important; /* CHANGED */
        color: #FEF3C7 !important; /* CHANGED */
    } /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:active p, /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:active span { /* CHANGED */
        color: #FEF3C7 !important; /* CHANGED */
    } /* CHANGED */
    [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:focus-visible { /* CHANGED */
        outline: 3px solid #B45309 !important; /* CHANGED */
        outline-offset: 2px !important; /* CHANGED */
    } /* CHANGED */

    /* Dark mode support for NPK button, settings popover, and header monitoring button */ /* CHANGED */
    @media (prefers-color-scheme: dark) { /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button { /* CHANGED */
            background: #422006 !important; /* CHANGED */
            background-color: #422006 !important; /* CHANGED */
            border: 1.5px solid #F59E0B !important; /* CHANGED */
            color: #FDE68A !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button p, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button span { /* CHANGED */
            color: #FDE68A !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:hover { /* CHANGED */
            background: #FCD34D !important; /* CHANGED */
            background-color: #FCD34D !important; /* CHANGED */
            border-color: #FEF3C7 !important; /* CHANGED */
            color: #422006 !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:hover p, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:hover span { /* CHANGED */
            color: #422006 !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:active { /* CHANGED */
            background: #78350F !important; /* CHANGED */
            background-color: #78350F !important; /* CHANGED */
            border-color: #FDE68A !important; /* CHANGED */
            color: #FEF3C7 !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:active p, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:active span { /* CHANGED */
            color: #FEF3C7 !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-chips-anchor) > div:nth-child(3) .stButton > button:focus-visible { /* CHANGED */
            outline: 3px solid #FDE68A !important; /* CHANGED */
            outline-offset: 2px !important; /* CHANGED */
        } /* CHANGED */

        [data-testid="stPopoverBody"] { /* CHANGED */
            background-color: #0F172A !important; /* CHANGED */
            border: 1.5px solid #34D399 !important; /* CHANGED */
            color: #F8FAFC !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stPopoverBody"] label, /* CHANGED */
        [data-testid="stPopoverBody"] p, /* CHANGED */
        [data-testid="stPopoverBody"] h4, /* CHANGED */
        [data-testid="stPopoverBody"] span, /* CHANGED */
        [data-testid="stPopoverBody"] div, /* CHANGED */
        [data-testid="stPopoverBody"] [data-testid="stCaptionContainer"], /* CHANGED */
        [data-testid="stPopoverBody"] [data-testid="stCaptionContainer"] * { /* CHANGED */
            color: #F8FAFC !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stPopoverBody"] input { /* CHANGED */
            background-color: #1E293B !important; /* CHANGED */
            color: #F8FAFC !important; /* CHANGED */
            -webkit-text-fill-color: #F8FAFC !important; /* CHANGED */
            border-color: #64748B !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stPopoverBody"] [data-testid="stNumberInputContainer"] { /* CHANGED */
            background-color: #1E293B !important; /* CHANGED */
            border-color: #64748B !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stPopoverBody"] button:not([kind="primary"]) { /* CHANGED */
            background-color: #334155 !important; /* CHANGED */
            color: #F8FAFC !important; /* CHANGED */
            border-color: #64748B !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stPopoverBody"] button:not([kind="primary"]) svg { /* CHANGED */
            fill: #F8FAFC !important; /* CHANGED */
            color: #F8FAFC !important; /* CHANGED */
            stroke: #F8FAFC !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stPopoverBody"] .cis-amber-badge { /* CHANGED */
            background-color: #422006 !important; /* CHANGED */
            color: #FDE68A !important; /* CHANGED */
            border-color: #F59E0B !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"], /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[kind="secondary"] { /* CHANGED */
            background: #064E3B !important; /* CHANGED */
            background-color: #064E3B !important; /* CHANGED */
            border: 1.5px solid #34D399 !important; /* CHANGED */
            color: #ECFDF5 !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button p, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button span, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button div, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"] p, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"] span { /* CHANGED */
            color: #ECFDF5 !important; /* CHANGED */
            opacity: 1 !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button:hover, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"]:hover { /* CHANGED */
            background: #10B981 !important; /* CHANGED */
            background-color: #10B981 !important; /* CHANGED */
            color: #064E3B !important; /* CHANGED */
        } /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button:hover p, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button:hover span, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"]:hover p, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"]:hover span { /* CHANGED */
            color: #064E3B !important; /* CHANGED */
        } /* CHANGED */
        div[data-testid="stPopover"] > button, /* CHANGED */
        div[data-testid="stPopover"] button[data-testid="stBaseButton-secondary"], /* CHANGED */
        div[data-testid="stPopover"] button { /* CHANGED */
            background: #064E3B !important; /* CHANGED */
            background-color: #064E3B !important; /* CHANGED */
            border: 2px solid #34D399 !important; /* CHANGED */
            color: #ECFDF5 !important; /* CHANGED */
        } /* CHANGED */
        div[data-testid="stPopover"] > button *, /* CHANGED */
        div[data-testid="stPopover"] button * { /* CHANGED */
            color: #ECFDF5 !important; /* CHANGED */
            fill: #ECFDF5 !important; /* CHANGED */
            stroke: #ECFDF5 !important; /* CHANGED */
            opacity: 1 !important; /* CHANGED */
        } /* CHANGED */
        div[data-testid="stPopover"] > button:hover, /* CHANGED */
        div[data-testid="stPopover"] > button:focus-visible { /* CHANGED */
            background: #10B981 !important; /* CHANGED */
            background-color: #10B981 !important; /* CHANGED */
            border-color: #ECFDF5 !important; /* CHANGED */
            color: #064E3B !important; /* CHANGED */
        } /* CHANGED */
        div[data-testid="stPopover"] > button:hover p, /* CHANGED */
        div[data-testid="stPopover"] > button:hover span, /* CHANGED */
        div[data-testid="stPopover"] > button:hover svg { /* CHANGED */
            color: #064E3B !important; /* CHANGED */
            fill: #064E3B !important; /* CHANGED */
            stroke: #064E3B !important; /* CHANGED */
        } /* CHANGED */
    } /* CHANGED */

    .cis-samples-heading { /* CHANGED */
        font-size: 0.78rem; /* CHANGED */
        font-weight: 700; /* CHANGED */
        color: #064E3B !important; /* CHANGED */
        margin: 0.65rem 0 0.25rem 0; /* CHANGED */
        letter-spacing: 0.02em; /* CHANGED */
        text-transform: uppercase; /* CHANGED */
    } /* CHANGED */

    .cis-bottom-spacer { /* CHANGED */
        height: calc(5.5rem + env(safe-area-inset-bottom, 0px)); /* CHANGED */
        width: 100%; /* CHANGED */
        pointer-events: none; /* CHANGED */
    } /* CHANGED */

    /* Chat Message Containers — opaque, high-contrast cards over farm wallpaper */
    [data-testid="stChatMessage"] {
        background: #ffffff !important;
        background-color: #ffffff !important;
        padding: 0.95rem 1.2rem !important;
        border-radius: 16px !important;
        margin-bottom: 0.75rem !important;
        opacity: 1 !important;
        position: relative !important;
        z-index: 2 !important;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08) !important;
    }

    [data-testid="stChatMessage"] [data-testid="stChatMessageContent"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        background: transparent !important;
        background-color: transparent !important;
        opacity: 1 !important;
    }

    /* Assistant Response Card: Solid #ffffff with dark charcoal #111827 text & #10b981 border */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]),
    [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]),
    .cis-assistant-card {
        background: #ffffff !important;
        background-color: #ffffff !important;
        opacity: 1 !important;
        border: 1.5px solid #10b981 !important;
        border-radius: 16px !important;
        padding: 1rem 1.2rem !important;
        margin-bottom: 0.75rem !important;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08) !important;
        color: #111827 !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageAvatarAssistant"],
    [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) [data-testid="stChatMessageAvatarAssistant"] {
        background-color: #10b981 !important;
        color: #ffffff !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) :not(.cis-assistant-meta):not(a), /* CHANGED */
    [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) :not(.cis-assistant-meta):not(a), /* CHANGED */
    .cis-assistant-card :not(.cis-assistant-meta):not(a) { /* CHANGED */
        color: #111827 !important;
        opacity: 1 !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) .cis-assistant-meta, /* CHANGED */
    [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) .cis-assistant-meta { /* CHANGED */
        color: #065f46 !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) a, /* CHANGED */
    [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) a { /* CHANGED */
        color: #047857 !important; /* CHANGED */
    } /* CHANGED */

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) strong,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) b,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) h1,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) h2,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) h3,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) h4,
    [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) strong,
    [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) b,
    [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) h1,
    [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) h2,
    [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) h3,
    [data-testid="stChatMessage"]:has([aria-label="Chat message from assistant"]) h4 {
        color: #111827 !important;
        font-weight: 700 !important;
    }

    .cis-assistant-meta {
        margin-top: 0.65rem;
        padding-top: 0.5rem;
        border-top: 1px solid #d1fae5;
        font-size: 0.76rem;
        color: #065f46 !important;
        font-weight: 600;
        opacity: 1 !important;
    }

    /* User Message Bubble: Solid dark emerald #065f46 with crisp pure white #ffffff text */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]),
    .cis-user-bubble {
        background: #065f46 !important;
        background-color: #065f46 !important;
        opacity: 1 !important;
        border: 1px solid #047857 !important;
        border-radius: 16px !important;
        padding: 0.95rem 1.2rem !important;
        margin-bottom: 0.75rem !important;
        box-shadow: 0 4px 14px rgba(6, 95, 70, 0.28) !important;
        color: #ffffff !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageAvatarUser"],
    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stChatMessageAvatarUser"] {
        background-color: #047857 !important;
        color: #ffffff !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) *,
    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) *,
    .cis-user-bubble,
    .cis-user-bubble * {
        color: #ffffff !important;
        opacity: 1 !important;
    }

    /* Responsive Streamlit images (leaf uploads & banners) without overflow or boxing */
    .stImage,
    [data-testid="stImage"] {
        width: 100% !important;
        max-width: 100% !important;
        overflow: hidden !important;
        border-radius: 14px !important;
        box-sizing: border-box !important;
    }

    .stImage img,
    [data-testid="stImage"] img {
        width: 100% !important;
        max-width: 100% !important;
        height: auto !important;
        max-height: 320px !important;
        object-fit: cover !important;
        border-radius: 14px !important;
        border: 2px solid rgba(255, 255, 255, 0.55) !important;
        display: block !important;
        box-sizing: border-box !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) .stImage,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stImage"] {
        max-width: min(380px, 100%) !important;
        margin-bottom: 0.45rem !important;
    }

    /* Pinned bottom prompt bar aligned cleanly with header & banner containers */
    [data-testid="stBottom"] {
        position: fixed !important;
        bottom: 0 !important;
        left: 0 !important;
        right: 0 !important;
        z-index: 90 !important;
        padding-bottom: env(safe-area-inset-bottom, 0px) !important; /* CHANGED */
        background: rgba(248, 250, 252, 0.96) !important; /* CHANGED */
        backdrop-filter: blur(12px) !important;
        border-top: 1px solid #A7F3D0 !important; /* CHANGED */
        box-shadow: 0 -4px 20px rgba(6, 78, 59, 0.08) !important; /* CHANGED */
    }

    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {
        max-width: 100% !important;
        width: 100% !important;
        padding: 0.75rem clamp(0.75rem, 2.5vw, 2.25rem) 0.9rem clamp(0.75rem, 2.5vw, 2.25rem) !important;
        margin: 0 auto !important;
        box-sizing: border-box !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }

    [data-testid="stBottom"] [data-testid="stChatInput"] {
        width: 100% !important;
        max-width: 100% !important;
        margin: 0 auto !important;
        box-sizing: border-box !important;
        background: #ffffff !important;
        background-color: #ffffff !important;
        opacity: 1 !important;
        border: 1.5px solid #10b981 !important;
        border-radius: 24px !important;
        box-shadow: 0 4px 16px rgba(6, 78, 59, 0.10) !important;
        padding: 0.35rem 0.65rem !important;
        max-height: 35vh !important; /* CHANGED */
        overflow-y: auto !important; /* CHANGED */
        overflow-x: hidden !important; /* CHANGED */
        transition: border-color 0.18s ease, box-shadow 0.18s ease !important;
    }

    [data-testid="stBottom"] [data-testid="stChatInput"]:focus-within {
        border-color: #047857 !important;
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22), 0 6px 20px rgba(6, 78, 59, 0.14) !important;
    }

    /* Strip inner wrapper borders/backgrounds inside stChatInput to prevent clipped rectangles */
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] > div > div,
    [data-testid="stChatInput"] form,
    [data-testid="stChatInput"] [data-baseweb="textarea"],
    [data-testid="stChatInput"] [data-baseweb="base-input"] {
        background: transparent !important;
        border: none !important;
        outline: none !important;
        box-shadow: none !important;
        border-radius: 20px !important;
        width: 100% !important;
        box-sizing: border-box !important;
    }

    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInputTextArea"] {
        background: transparent !important;
        color: #111827 !important;
        caret-color: #065f46 !important;
        -webkit-text-fill-color: #111827 !important;
        opacity: 1 !important;
        padding: 0.45rem 0.5rem !important;
        line-height: 1.45 !important;
    }

    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stChatInputTextArea"]::placeholder {
        color: #6b7280 !important;
        -webkit-text-fill-color: #6b7280 !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInput"] button {
        background-color: #ECFDF5 !important;
        color: #059669 !important;
        border-radius: 999px !important;
        border: 1px solid #A7F3D0 !important;
    }

    [data-testid="stChatInput"] button:hover {
        background-color: #10B981 !important;
        color: #FFFFFF !important;
    }

    [data-testid="stChatInput"] button svg {
        fill: currentColor !important;
        color: inherit !important;
    }

    /* Tablet & Mobile responsiveness */
    @media (max-width: 1024px) {
        .block-container,
        [data-testid="stMainBlockContainer"] {
            padding: 4.35rem clamp(0.75rem, 2.5vw, 1.5rem) calc(10.5rem + env(safe-area-inset-bottom, 0px)) clamp(0.75rem, 2.5vw, 1.5rem) !important; /* CHANGED */
        }

        [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"] {
            padding: 0.7rem clamp(0.75rem, 2.5vw, 1.5rem) 0.85rem clamp(0.75rem, 2.5vw, 1.5rem) !important;
        }
    }

    @media (max-width: 768px) {
        .block-container,
        [data-testid="stMainBlockContainer"] {
            padding: 4.25rem 0.75rem calc(11rem + env(safe-area-inset-bottom, 0px)) 0.75rem !important; /* CHANGED */
        }

        [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"] {
            padding: 0.6rem 0.75rem 0.75rem 0.75rem !important;
        }

        [data-testid="stBottom"] [data-testid="stChatInput"] {
            border-radius: 22px !important;
            padding: 0.28rem 0.45rem !important;
        }

        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) {
            padding: 0.75rem 0.85rem !important; /* CHANGED */
            gap: 0.55rem 0.5rem !important; /* CHANGED */
            flex-wrap: wrap !important; /* CHANGED */
            align-items: center !important; /* CHANGED */
        }

        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) > div:first-child { /* CHANGED */
            flex: 1 1 100% !important; /* CHANGED */
            width: 100% !important; /* CHANGED */
            min-width: 100% !important; /* CHANGED */
            height: auto !important; /* CHANGED */
            min-height: auto !important; /* CHANGED */
            overflow: visible !important; /* CHANGED */
            margin-bottom: 0.65rem !important; /* CHANGED */
        } /* CHANGED */

        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) > div:first-child [data-testid="stElementContainer"], /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) > div:first-child [data-testid="stMarkdown"], /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) > div:first-child [data-testid="stMarkdownContainer"] { /* CHANGED */
            height: auto !important; /* CHANGED */
            min-height: auto !important; /* CHANGED */
            overflow: visible !important; /* CHANGED */
        } /* CHANGED */

        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) > div:nth-child(2), /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) > div:last-child { /* CHANGED */
            flex: 0 0 auto !important; /* CHANGED */
            width: auto !important; /* CHANGED */
            margin-top: 0.1rem !important; /* CHANGED */
            justify-content: flex-start !important; /* CHANGED */
        } /* CHANGED */

        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) .stButton > button, /* CHANGED */
        [data-testid="stHorizontalBlock"]:has(.cis-header-anchor) button[data-testid="stBaseButton-secondary"] { /* CHANGED */
            font-size: 0.78rem !important; /* CHANGED */
            min-height: 2.35rem !important; /* CHANGED */
            padding: 0.3rem 0.75rem !important; /* CHANGED */
        } /* CHANGED */

        [data-testid="stChatInput"] textarea, /* CHANGED */
        [data-testid="stChatInputTextArea"] { /* CHANGED */
            font-size: 0.86rem !important; /* CHANGED */
            line-height: 1.4 !important; /* CHANGED */
            min-height: 3.1rem !important; /* CHANGED */
            padding: 0.45rem 0.4rem 0.65rem 0.4rem !important; /* CHANGED */
        } /* CHANGED */

        div[data-testid="stPopover"] > button { /* CHANGED */
            min-height: 2.6rem !important; /* CHANGED */
            min-width: 2.6rem !important; /* CHANGED */
            font-size: 1.25rem !important; /* CHANGED */
            padding: 0 0.55rem !important; /* CHANGED */
        } /* CHANGED */

        .cis-title {
            font-size: 1.15rem !important;
        }

        .cis-subtitle {
            font-size: 0.72rem !important;
        }

        .cis-welcome {
            padding: 1.35rem 0.9rem !important;
        }

        .cis-welcome h2 {
            font-size: 1.45rem !important;
        }

        /* Stack non-header columns cleanly on mobile (chips, multi-column layouts) */
        [data-testid="stHorizontalBlock"]:not(:has(.cis-header-anchor)) {
            flex-direction: column !important;
            gap: 0.55rem !important;
        }

        [data-testid="stHorizontalBlock"]:not(:has(.cis-header-anchor)) > div {
            width: 100% !important;
            flex: 1 1 100% !important;
        }

        .stImage img,
        [data-testid="stImage"] img {
            max-height: 240px !important;
        }

        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) .stImage,
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stImage"] {
            max-width: 100% !important;
        }

        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]),
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            padding: 0.8rem 0.9rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_router() -> CropRouter:
    """Initialize and cache the AI Crop Intelligence router.""" # CHANGED
    return CropRouter()


SAMPLE_PROMPTS = ( # CHANGED
    { # CHANGED
        "key": "sample_btn_corn_gls", # CHANGED
        "label": "Corn Gray Leaf Spot", # CHANGED
        "prompt": "Diagnose rectangular gray lesions on corn leaves and advise treatment.", # CHANGED
    }, # CHANGED
    { # CHANGED
        "key": "sample_btn_apple_scab", # CHANGED
        "label": "Apple Scab Plan", # CHANGED
        "prompt": "Diagnose olive-green velvety scab spots on apple leaves.", # CHANGED
    }, # CHANGED
    { # CHANGED
        "key": "sample_btn_soil_npk", # CHANGED
        "label": "Evaluate Soil NPK & pH", # CHANGED
        "prompt": "Evaluate my current soil NPK and pH parameters and suggest improvements.", # CHANGED
    }, # CHANGED
) # CHANGED


def _init_session_state() -> None:
    """Initialize chat messages and soil NPK/pH defaults."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "soil_n" not in st.session_state:
        st.session_state.soil_n = 90.0
    if "soil_p" not in st.session_state:
        st.session_state.soil_p = 42.0
    if "soil_k" not in st.session_state:
        st.session_state.soil_k = 43.0
    if "soil_ph" not in st.session_state:
        st.session_state.soil_ph = 6.5
    if "crop_hint" not in st.session_state:
        st.session_state.crop_hint = ""
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "sample_click_count" not in st.session_state: # CHANGED
        st.session_state.sample_click_count = 0 # CHANGED


def _queue_sample_prompt(prompt_text: str) -> None: # CHANGED
    """Safely queue a built-in example prompt via button callback for repeated clicks.""" # CHANGED
    st.session_state.pending_prompt = str(prompt_text) # CHANGED
    st.session_state.sample_click_count = int(st.session_state.get("sample_click_count", 0)) + 1 # CHANGED


def _consume_pending_prompt() -> Optional[str]: # CHANGED
    """Atomically read and clear queued sample prompt before running inference.""" # CHANGED
    queued = st.session_state.get("pending_prompt") # CHANGED
    st.session_state.pending_prompt = None # CHANGED
    if isinstance(queued, str) and queued.strip(): # CHANGED
        return queued.strip() # CHANGED
    return None # CHANGED


def _reset_chat_state() -> None: # CHANGED
    """Reset conversation and queued sample state safely without mutating active widget keys.""" # CHANGED
    st.session_state.messages = [] # CHANGED
    st.session_state.pending_prompt = None # CHANGED
    st.session_state.sample_click_count = 0 # CHANGED


def _render_header() -> None:
    """Render the clean header, MLOps Monitoring button, and top-right 3-dot (⋮) NPK popover.""" # CHANGED
    col_title, col_monitor, col_menu = st.columns([0.66, 0.24, 0.10], vertical_alignment="center") # CHANGED
    with col_title:
        n_val = int(round(st.session_state.soil_n))
        p_val = int(round(st.session_state.soil_p))
        k_val = int(round(st.session_state.soil_k))
        ph_val = round(float(st.session_state.soil_ph), 1)
        st.markdown(
            f"""
            <div class="cis-header-anchor">
                <div class="cis-title">Crop Intelligence System</div>
                <div class="cis-subtitle">
                    AI Crop Intelligence · PlantVillage (Corn) · FGVC8 (Apple) · Cassava · ICAR · IIHR
                </div>
                <div class="cis-npk-strip">
                    <span class="cis-amber-badge">N: {n_val}</span>
                    <span class="cis-amber-badge">P: {p_val}</span>
                    <span class="cis-amber-badge">K: {k_val}</span>
                    <span class="cis-amber-badge">pH: {ph_val}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_monitor: # CHANGED
        if st.button("MLOps Monitoring", key="nav_mlops_monitoring", help="Open Admin MLOps Monitoring Dashboard"): # CHANGED
            st.switch_page("pages/1_MLOps_Monitoring.py") # CHANGED

    with col_menu:
        with st.popover("⋮", help="Soil & NPK Configuration"):
            st.markdown("#### Soil & NPK Parameters")
            st.caption("Used to ground diagnoses and agronomic advisories.")

            st.session_state.soil_n = st.number_input(
                "Nitrogen (N) kg/ha",
                min_value=0.0,
                max_value=400.0,
                value=float(st.session_state.soil_n),
                step=5.0,
            )
            st.session_state.soil_p = st.number_input(
                "Phosphorus (P) kg/ha",
                min_value=0.0,
                max_value=300.0,
                value=float(st.session_state.soil_p),
                step=5.0,
            )
            st.session_state.soil_k = st.number_input(
                "Potassium (K) kg/ha",
                min_value=0.0,
                max_value=400.0,
                value=float(st.session_state.soil_k),
                step=5.0,
            )
            st.session_state.soil_ph = st.slider(
                "Soil pH",
                min_value=3.5,
                max_value=9.5,
                value=float(st.session_state.soil_ph),
                step=0.1,
            )
            st.session_state.crop_hint = st.text_input(
                "Target Crop (optional)",
                value=st.session_state.crop_hint,
                placeholder="e.g., Corn, Apple, Cassava, Tomato",
            )

            advisory = KnowledgeBaseRetriever.get_soil_advisory(
                n=st.session_state.soil_n,
                p=st.session_state.soil_p,
                k=st.session_state.soil_k,
                ph=st.session_state.soil_ph,
            )
            st.markdown(
                (
                    f'<div class="cis-npk-strip">'
                    f'<span class="cis-amber-badge">N: {advisory["n_status"]}</span>'
                    f'<span class="cis-amber-badge">P: {advisory["p_status"]}</span>'
                    f'<span class="cis-amber-badge">K: {advisory["k_status"]}</span>'
                    f'<span class="cis-amber-badge">pH: {advisory["ph_status"]}</span>'
                    f"</div>"
                ),
                unsafe_allow_html=True,
            )

            if st.button("Clear Chat", type="primary", use_container_width=True):
                _reset_chat_state() # CHANGED
                st.rerun()

            try: # CHANGED
                from mlops.supabase_telemetry import is_live_monitoring_enabled # CHANGED

                if is_live_monitoring_enabled(): # CHANGED
                    st.divider() # CHANGED
                    st.page_link("pages/1_MLOps_Monitoring.py", label="Admin MLOps Monitoring") # CHANGED
            except Exception:  # noqa: BLE001 # CHANGED
                pass # CHANGED


def _render_sample_buttons(show_heading: bool = False) -> None: # CHANGED
    """Render aligned, repeatedly clickable built-in example buttons.""" # CHANGED
    if show_heading: # CHANGED
        st.markdown('<div class="cis-samples-heading">Quick Examples</div>', unsafe_allow_html=True) # CHANGED

    columns = st.columns(3, vertical_alignment="center") # CHANGED
    for idx, (col, sample) in enumerate(zip(columns, SAMPLE_PROMPTS)): # CHANGED
        with col: # CHANGED
            if idx == 0: # CHANGED
                st.markdown('<span class="cis-chips-anchor"></span>', unsafe_allow_html=True) # CHANGED
            st.button( # CHANGED
                sample["label"], # CHANGED
                key=sample["key"], # CHANGED
                on_click=_queue_sample_prompt, # CHANGED
                args=(sample["prompt"],), # CHANGED
                use_container_width=True, # CHANGED
            ) # CHANGED


def _render_welcome() -> None:
    """Render vibrant, responsive welcome card and 3 quick-action prompt chips."""
    st.markdown(
        """
        <div class="cis-welcome">
            <div class="cis-welcome-pill">5-Point Agronomic Vision &amp; Soil Advisory</div>
            <h2>How can I help your crop today?</h2>
            <p>
                Attach or drag-and-drop a crop photo below for an instant 5-point diagnosis,
                or tap a quick prompt to explore ICAR &amp; IIHR crop and soil guidance.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_sample_buttons(show_heading=False) # CHANGED


def _format_assistant_caption(result: Dict[str, Any]) -> str:
    """Build a clean, neutral metadata caption for the farmer-facing UI.""" # CHANGED
    if result.get("mode") == "greeting":
        return "AI Agricultural Assistant · Ready for leaf photos, symptoms & Soil NPK" # CHANGED

    datasets_used = ", ".join(
        dict.fromkeys(m["dataset"] for m in result.get("kb_matches", []) if "dataset" in m)
    )
    if result.get("used_live_api"):
        mode_label = "AI Crop Intelligence" # CHANGED
    else:
        mode_label = "Grounded KB Fallback"

    caption_parts = [f"Engine: {mode_label}"]
    if datasets_used:
        caption_parts.append(f"Sources: {datasets_used}")
    return " · ".join(caption_parts)


def _render_assistant_message(
    content: str,
    caption: Optional[str] = None,
    error_detail: Optional[str] = None,
) -> None:
    """Render assistant response inside a high-contrast mint/slate card."""
    with st.chat_message("assistant"):
        st.markdown(content)
        if caption:
            safe_caption = html.escape(caption)
            st.markdown(f'<div class="cis-assistant-meta">{safe_caption}</div>', unsafe_allow_html=True)
        if error_detail:
            with st.expander("API Fallback Details", expanded=False):
                st.code(error_detail, language="text")


def _render_user_message(content: str, image_bytes: Optional[bytes] = None) -> None:
    """Render user prompt and optional image preview inside an emerald bubble."""
    with st.chat_message("user"):
        if image_bytes:
            st.image(image_bytes)
        st.markdown(content)


def _process_turn(prompt_text: str, image_bytes: Optional[bytes]) -> None:
    """Execute multi-turn routing via the AI fallback chain + ICAR/IIHR KB and append messages.""" # CHANGED
    display_text = strip_emojis(prompt_text.strip()) or "Analyze the attached plant image."
    recent_history = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state.messages[-12:]
        if msg.get("role") in {"user", "assistant"} and msg.get("content")
    ]
    st.session_state.messages.append(
        {
            "role": "user",
            "content": display_text,
            "image_bytes": image_bytes,
        }
    )
    _render_user_message(display_text, image_bytes)

    router = get_router()
    soil_params: Dict[str, float] = {
        "n": float(st.session_state.soil_n),
        "p": float(st.session_state.soil_p),
        "k": float(st.session_state.soil_k),
        "ph": float(st.session_state.soil_ph),
    }

    with st.chat_message("assistant"):
        with st.spinner("Analyzing your crop..."): # CHANGED
            result: Dict[str, Any] = router.route(
                query=display_text,
                image=image_bytes,
                soil_params=soil_params,
                crop_hint=st.session_state.crop_hint.strip() or None,
                history=recent_history,
            )

        clean_response = strip_emojis(result["response"])
        caption_text = _format_assistant_caption(result)
        error_detail: Optional[str] = None
        if not result.get("used_live_api") and result.get("error"):
            error_detail = str(result["error"])
            logger.warning(
                "Serving fallback response (mode=%s, model=%s): %s",
                result.get("mode"),
                result.get("model"),
                error_detail,
            )

        st.markdown(clean_response)
        st.markdown(
            f'<div class="cis-assistant-meta">{html.escape(caption_text)}</div>',
            unsafe_allow_html=True,
        )
        if error_detail:
            with st.expander("API Fallback Details", expanded=False):
                st.code(error_detail, language="text")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": clean_response,
            "caption": caption_text,
            "error_detail": error_detail,
        }
    )


def main() -> None:
    """Render the Crop Intelligence System conversational UI."""
    _init_session_state()
    render_farm_backdrop()
    _render_header()
    render_farm_hero(compact=bool(st.session_state.messages or st.session_state.pending_prompt))

    if not st.session_state.messages and not st.session_state.pending_prompt:
        _render_welcome()

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            _render_user_message(msg["content"], msg.get("image_bytes"))
        else:
            _render_assistant_message(
                msg["content"],
                msg.get("caption"),
                msg.get("error_detail"),
            )

    queued_prompt = _consume_pending_prompt() # CHANGED
    if queued_prompt is not None: # CHANGED
        _process_turn(queued_prompt, None) # CHANGED
        st.rerun() # CHANGED

    if st.session_state.messages: # CHANGED
        _render_sample_buttons(show_heading=True) # CHANGED

    st.markdown('<div class="cis-bottom-spacer" aria-hidden="true"></div>', unsafe_allow_html=True) # CHANGED

    # Fixed bottom chat input with embedded + attachment button & drag-and-drop support
    submission = st.chat_input(
        "Ask about crop diseases, NPK fertility, or attach (+) / drop a plant photo...",
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "webp"],
    )

    if submission is not None:
        text_val = getattr(submission, "text", "") if not isinstance(submission, str) else submission
        files = getattr(submission, "files", []) if not isinstance(submission, str) else []
        image_bytes = files[0].getvalue() if files else None
        if (text_val and text_val.strip()) or image_bytes is not None:
            _process_turn(text_val or "", image_bytes)
            st.rerun() # CHANGED

    attach_parallax_controller()


if __name__ == "__main__":
    main()
