"""
Antigravity Motion Layer — Encapsulated Anime Farm Landscape & Parallax Module.

Provides a self-contained, responsive multi-layer visual stage using the
anime-style green farm illustration (`interface/assets/farm_landscape.jpg`) with:
- Slow horizontal cloud drift in the sky band
- Gentle breeze wave/sway across foreground green crop rows
- Subtle breathing & tool-swing micro-animation on the foreground farmer
- Multi-layer scroll-driven parallax depth (foreground moves faster than hills & sky)

All CSS selectors and keyframes are strictly scoped under `.cis-motion-*` so global
application styles, component IDs, and state management remain untouched.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import html
from pathlib import Path
from typing import Optional

import streamlit as st
import streamlit.components.v1 as components

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_FARM_ASSET = ASSETS_DIR / "farm_landscape.jpg"


@lru_cache(maxsize=2)
def load_farm_image_data_uri(asset_path: Optional[Path] = None) -> str:
    """Load the farm landscape illustration as a cached base64 data URI."""
    target = asset_path or DEFAULT_FARM_ASSET
    if not target.is_file():
        return ""
    raw = target.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    ext = target.suffix.lstrip(".").lower() or "jpeg"
    mime = "jpeg" if ext in {"jpg", "jpeg"} else ext
    return f"data:image/{mime};base64,{encoded}"


@lru_cache(maxsize=1)
def build_motion_styles() -> str:
    """Return strictly scoped CSS for the multi-layer anime farm motion system."""
    return """
    <style id="cis-motion-layer-styles">
    /* Ensure main Streamlit content elements sit cleanly above the fixed backdrop */
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:not(:has(.cis-motion-backdrop)) {
        position: relative;
        z-index: 1;
    }

    /* Collapse minimal-height parallax JS component container without leaving a gap */
    [data-testid="stElementContainer"]:has(iframe[height="0"]),
    [data-testid="stElementContainer"]:has(iframe[height="1"]) {
        height: 0 !important;
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
    }

    .cis-motion-root {
        --cis-px-sky: 0px;
        --cis-px-mid: 0px;
        --cis-px-fg: 0px;
    }

    /* Full-screen multi-layer parallax backdrop (subtle, keeps card contrast crisp) */
    .cis-motion-backdrop {
        position: fixed;
        inset: 0;
        z-index: 0;
        pointer-events: none;
        overflow: hidden;
    }

    .cis-motion-backdrop .cis-mb-sky,
    .cis-motion-backdrop .cis-mb-mid,
    .cis-motion-backdrop .cis-mb-fg {
        position: absolute;
        left: -3%;
        width: 106%;
        height: 118%;
        top: -4%;
        background-repeat: no-repeat;
        background-position: center 42%;
        background-size: cover;
        will-change: transform;
    }

    .cis-motion-backdrop .cis-mb-sky {
        opacity: 0.34;
        -webkit-mask-image: linear-gradient(180deg, #000 0%, #000 22%, transparent 36%);
        mask-image: linear-gradient(180deg, #000 0%, #000 22%, transparent 36%);
        transform: translate3d(0, calc(var(--cis-px-sky, 0px) * -0.35), 0) scale(1.03);
        animation: cis-motion-backdrop-clouds 44s ease-in-out infinite alternate;
    }

    .cis-motion-backdrop .cis-mb-mid {
        opacity: 0.24;
        -webkit-mask-image: linear-gradient(180deg, transparent 14%, #000 28%, #000 54%, transparent 72%);
        mask-image: linear-gradient(180deg, transparent 14%, #000 28%, #000 54%, transparent 72%);
        transform: translate3d(0, calc(var(--cis-px-mid, 0px) * -0.65), 0);
    }

    .cis-motion-backdrop .cis-mb-fg {
        opacity: 0.22;
        -webkit-mask-image: linear-gradient(180deg, transparent 44%, #000 62%, #000 100%);
        mask-image: linear-gradient(180deg, transparent 44%, #000 62%, #000 100%);
        transform: translate3d(0, calc(var(--cis-px-fg, 0px) * -1.05), 0);
    }

    .cis-motion-backdrop .cis-mb-veil {
        position: absolute;
        inset: 0;
        background: linear-gradient(
            180deg,
            rgba(236, 253, 245, 0.56) 0%,
            rgba(248, 250, 252, 0.78) 42%,
            rgba(248, 250, 252, 0.90) 100%
        );
        backdrop-filter: blur(2px);
    }

    /* Crisp Responsive Hero Stage — full-width edge-to-edge scaling */
    .cis-motion-hero {
        position: relative;
        width: 100%;
        max-width: 100%;
        height: clamp(280px, 36vw, 520px);
        border-radius: 18px;
        overflow: hidden;
        border: 1.5px solid #A7F3D0;
        box-shadow: 0 10px 28px rgba(6, 78, 59, 0.14);
        margin: 0.25rem 0 1rem 0;
        background: linear-gradient(180deg, #BAE6FD 0%, #DCFCE7 55%, #86EFAC 100%);
        box-sizing: border-box;
        isolation: isolate;
    }

    .cis-motion-hero.cis-motion-hero--compact {
        height: clamp(145px, 16vw, 210px);
        margin-bottom: 0.75rem;
    }

    /* Aspect-locked canvas so every percentage mask aligns seamlessly at all widths */
    .cis-motion-canvas {
        position: absolute;
        top: 50%;
        left: 50%;
        width: 100%;
        aspect-ratio: 1024 / 558;
        min-height: 100%;
        transform: translate(-50%, -50%);
        overflow: hidden;
        pointer-events: none;
    }

    .cis-motion-hero.cis-motion-hero--compact .cis-motion-canvas {
        top: 58%;
        transform: translate(-50%, -56%);
    }

    .cis-ml-layer {
        position: absolute;
        inset: 0;
        background-repeat: no-repeat;
        background-position: center center;
        background-size: 100% 100%;
        will-change: transform;
        pointer-events: none;
    }

    /* 1. Base Landscape & Midground Horizon */
    .cis-ml-base {
        transform: translate3d(0, calc(var(--cis-px-mid, 0px) * -0.18), 0) scale(1.015);
    }

    /* 2. Sky & Horizontal Cloud Drift */
    .cis-ml-sky {
        -webkit-mask-image: linear-gradient(180deg, #000 0%, #000 13%, rgba(0, 0, 0, 0.55) 18%, transparent 23%);
        mask-image: linear-gradient(180deg, #000 0%, #000 13%, rgba(0, 0, 0, 0.55) 18%, transparent 23%);
        animation: cis-motion-cloud-drift 36s ease-in-out infinite alternate;
    }

    .cis-ml-cloud-wisp {
        position: absolute;
        border-radius: 999px;
        background: radial-gradient(
            ellipse at center,
            rgba(255, 255, 255, 0.52) 0%,
            rgba(255, 255, 255, 0.22) 48%,
            transparent 74%
        );
        filter: blur(2px);
        pointer-events: none;
        will-change: transform, opacity;
    }

    .cis-ml-cloud-wisp--a {
        top: 4%;
        left: -12%;
        width: 24%;
        height: 8%;
        animation: cis-motion-wisp-glide 42s linear infinite;
    }

    .cis-ml-cloud-wisp--b {
        top: 8%;
        left: -18%;
        width: 18%;
        height: 6%;
        opacity: 0.72;
        animation: cis-motion-wisp-glide 56s linear infinite;
        animation-delay: -22s;
    }

    /* 3. Background Hills & Barn Depth Layer */
    .cis-ml-hills {
        -webkit-mask-image: linear-gradient(180deg, transparent 10%, #000 18%, #000 37%, transparent 45%);
        mask-image: linear-gradient(180deg, transparent 10%, #000 18%, #000 37%, transparent 45%);
        transform: translate3d(0, calc(var(--cis-px-mid, 0px) * -0.35), 0);
    }

    /* 4. Foreground Crops — Gentle Breeze Wave / Parallax Tilt */
    .cis-ml-crops-left {
        -webkit-mask-image: radial-gradient(ellipse 36% 34% at 17% 78%, #000 50%, transparent 100%);
        mask-image: radial-gradient(ellipse 36% 34% at 17% 78%, #000 50%, transparent 100%);
        transform-origin: 18% 92%;
        animation: cis-motion-crop-sway-a 6.8s ease-in-out infinite;
    }

    .cis-ml-crops-center {
        -webkit-mask-image: radial-gradient(ellipse 32% 24% at 46% 74%, #000 48%, transparent 100%);
        mask-image: radial-gradient(ellipse 32% 24% at 46% 74%, #000 48%, transparent 100%);
        transform-origin: 48% 85%;
        animation: cis-motion-crop-sway-b 7.6s ease-in-out infinite;
        animation-delay: -2.1s;
    }

    .cis-ml-crops-right {
        -webkit-mask-image: radial-gradient(ellipse 36% 34% at 80% 78%, #000 50%, transparent 100%);
        mask-image: radial-gradient(ellipse 36% 34% at 80% 78%, #000 50%, transparent 100%);
        transform-origin: 78% 92%;
        animation: cis-motion-crop-sway-a 7.2s ease-in-out infinite;
        animation-delay: -3.7s;
    }

    /* Soft sunlight breeze highlight gliding over fields */
    .cis-ml-breeze {
        position: absolute;
        inset: 46% -30% 0 -30%;
        background: linear-gradient(
            105deg,
            transparent 35%,
            rgba(236, 253, 245, 0.16) 49%,
            rgba(254, 249, 195, 0.14) 53%,
            transparent 66%
        );
        animation: cis-motion-breeze-sweep 11s ease-in-out infinite;
        pointer-events: none;
    }

    /* 5. Foreground Farmer & Hoe Micro-Animation */
    .cis-ml-farmer {
        -webkit-mask-image: radial-gradient(ellipse 3.8% 8.2% at 44.3% 70.3%, #000 52%, transparent 100%);
        mask-image: radial-gradient(ellipse 3.8% 8.2% at 44.3% 70.3%, #000 52%, transparent 100%);
        transform-origin: 43.8% 76.2%;
        animation: cis-motion-farmer-breathe 4.4s ease-in-out infinite;
    }

    .cis-ml-tool {
        -webkit-mask-image: radial-gradient(ellipse 3.4% 5.2% at 46.2% 74.2%, #000 44%, transparent 100%);
        mask-image: radial-gradient(ellipse 3.4% 5.2% at 46.2% 74.2%, #000 44%, transparent 100%);
        transform-origin: 44.0% 69.6%;
        animation: cis-motion-tool-swing 4.4s ease-in-out infinite;
    }

    /* Non-intrusive Sky Overlay Badge (leaves fields, barn & farmer clear) */
    .cis-motion-hero-overlay {
        position: relative;
        z-index: 4;
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 0.5rem;
        padding: 0.75rem 0.95rem;
        pointer-events: none;
    }

    .cis-motion-sky-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(255, 255, 255, 0.84);
        backdrop-filter: blur(8px);
        color: #064E3B !important;
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 999px;
        padding: 0.25rem 0.75rem;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        box-shadow: 0 2px 10px rgba(6, 78, 59, 0.10);
    }

    .cis-motion-sky-tag {
        display: inline-flex;
        align-items: center;
        background: rgba(6, 78, 59, 0.78);
        backdrop-filter: blur(8px);
        color: #ECFDF5 !important;
        border: 1px solid rgba(167, 243, 208, 0.35);
        border-radius: 999px;
        padding: 0.24rem 0.7rem;
        font-size: 0.71rem;
        font-weight: 600;
    }

    .cis-motion-hero-bottom-fade {
        position: absolute;
        left: 0;
        right: 0;
        bottom: 0;
        height: 22px;
        z-index: 3;
        background: linear-gradient(180deg, transparent 0%, rgba(240, 253, 244, 0.24) 100%);
        pointer-events: none;
    }

    /* Keyframes */
    @keyframes cis-motion-backdrop-clouds {
        0% {
            transform: translate3d(-1.2%, calc(var(--cis-px-sky, 0px) * -0.35), 0) scale(1.04);
        }
        100% {
            transform: translate3d(1.2%, calc(var(--cis-px-sky, 0px) * -0.35), 0) scale(1.04);
        }
    }

    @keyframes cis-motion-cloud-drift {
        0% {
            transform: translate3d(-1.5%, calc(var(--cis-px-sky, 0px) * -0.14), 0) scale(1.05);
        }
        100% {
            transform: translate3d(1.5%, calc(var(--cis-px-sky, 0px) * -0.14), 0) scale(1.05);
        }
    }

    @keyframes cis-motion-wisp-glide {
        0% {
            transform: translate3d(0%, 0, 0);
            opacity: 0;
        }
        12% {
            opacity: 0.7;
        }
        88% {
            opacity: 0.7;
        }
        100% {
            transform: translate3d(520%, 0, 0);
            opacity: 0;
        }
    }

    @keyframes cis-motion-crop-sway-a {
        0%,
        100% {
            transform: translate3d(0, calc(var(--cis-px-fg, 0px) * -0.58), 0) skewX(-0.75deg) scaleY(1.005);
        }
        50% {
            transform: translate3d(0, calc(var(--cis-px-fg, 0px) * -0.58), 0) skewX(0.85deg) scaleY(0.996);
        }
    }

    @keyframes cis-motion-crop-sway-b {
        0%,
        100% {
            transform: translate3d(0, calc(var(--cis-px-fg, 0px) * -0.62), 0) skewX(0.7deg) scaleY(0.997);
        }
        50% {
            transform: translate3d(0, calc(var(--cis-px-fg, 0px) * -0.62), 0) skewX(-0.7deg) scaleY(1.006);
        }
    }

    @keyframes cis-motion-breeze-sweep {
        0% {
            transform: translate3d(-45%, 0, 0);
            opacity: 0;
        }
        35% {
            opacity: 0.9;
        }
        75% {
            opacity: 0.75;
        }
        100% {
            transform: translate3d(55%, 0, 0);
            opacity: 0;
        }
    }

    @keyframes cis-motion-farmer-breathe {
        0%,
        100% {
            transform: translate3d(0, calc(var(--cis-px-fg, 0px) * -0.64), 0) scaleY(1) rotate(-0.45deg);
        }
        50% {
            transform: translate3d(0, calc((var(--cis-px-fg, 0px) * -0.64) - 1.4px), 0) scaleY(1.015) rotate(0.55deg);
        }
    }

    @keyframes cis-motion-tool-swing {
        0%,
        100% {
            transform: translate3d(0, calc(var(--cis-px-fg, 0px) * -0.64), 0) rotate(-2.1deg);
        }
        50% {
            transform: translate3d(0, calc(var(--cis-px-fg, 0px) * -0.64), 0) rotate(2.1deg);
        }
    }

    /* Tablet Breakpoint */
    @media (max-width: 1024px) {
        .cis-motion-hero {
            height: clamp(230px, 38vw, 360px);
        }

        .cis-motion-hero.cis-motion-hero--compact {
            height: clamp(135px, 20vw, 175px);
        }
    }

    /* Mobile Breakpoint — keep foreground farmer & central plot crisply framed */
    @media (max-width: 768px) {
        .cis-motion-hero {
            height: clamp(195px, 50vw, 250px);
            border-radius: 14px;
        }

        .cis-motion-hero.cis-motion-hero--compact {
            height: clamp(120px, 28vw, 150px);
        }

        .cis-motion-canvas {
            width: 138%;
            left: 50%;
            top: 56%;
            transform: translate(-47%, -56%);
        }

        .cis-motion-hero-overlay {
            padding: 0.55rem 0.65rem;
        }

        .cis-motion-sky-pill {
            font-size: 0.66rem;
            padding: 0.2rem 0.55rem;
        }

        .cis-motion-sky-tag {
            display: none;
        }
    }

    /* Accessibility: respect reduced motion preference */
    @media (prefers-reduced-motion: reduce) {
        .cis-motion-root * {
            animation: none !important;
            transition: none !important;
        }
    }
    </style>
    """


def render_farm_backdrop(asset_path: Optional[Path] = None) -> None:
    """Render the fixed full-screen multi-layer parallax farm backdrop."""
    data_uri = load_farm_image_data_uri(asset_path)
    st.markdown(build_motion_styles(), unsafe_allow_html=True)
    if not data_uri:
        return

    bg_style = f"background-image: url('{data_uri}');"
    st.markdown(
        f"""
        <div class="cis-motion-root cis-motion-backdrop" aria-hidden="true">
            <div class="cis-mb-sky" style="{bg_style}"></div>
            <div class="cis-mb-mid" style="{bg_style}"></div>
            <div class="cis-mb-fg" style="{bg_style}"></div>
            <div class="cis-mb-veil"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_farm_hero(
    compact: bool = False,
    badge_text: str = "🌾 Living Agronomic Landscape · AI Vision & Soil Telemetry",
    tag_text: str = "5-Dataset Grounding",
    asset_path: Optional[Path] = None,
) -> None:
    """Render the responsive anime-style green farm hero stage with layered motion."""
    data_uri = load_farm_image_data_uri(asset_path)
    if not data_uri:
        return

    bg_style = f"background-image: url('{data_uri}');"
    hero_cls = "cis-motion-root cis-motion-hero cis-motion-hero--compact" if compact else "cis-motion-root cis-motion-hero"
    safe_badge = html.escape(badge_text)
    safe_tag = html.escape(tag_text)

    st.markdown(
        f"""
        <section class="{hero_cls}" aria-label="Animated green farm landscape">
            <div class="cis-motion-canvas" aria-hidden="true">
                <div class="cis-ml-layer cis-ml-base" style="{bg_style}"></div>
                <div class="cis-ml-layer cis-ml-sky" style="{bg_style}"></div>
                <div class="cis-ml-cloud-wisp cis-ml-cloud-wisp--a"></div>
                <div class="cis-ml-cloud-wisp cis-ml-cloud-wisp--b"></div>
                <div class="cis-ml-layer cis-ml-hills" style="{bg_style}"></div>
                <div class="cis-ml-layer cis-ml-crops-left" style="{bg_style}"></div>
                <div class="cis-ml-layer cis-ml-crops-center" style="{bg_style}"></div>
                <div class="cis-ml-layer cis-ml-crops-right" style="{bg_style}"></div>
                <div class="cis-ml-breeze"></div>
                <div class="cis-ml-layer cis-ml-farmer" style="{bg_style}"></div>
                <div class="cis-ml-layer cis-ml-tool" style="{bg_style}"></div>
            </div>
            <div class="cis-motion-hero-overlay">
                <span class="cis-motion-sky-pill">{safe_badge}</span>
                <span class="cis-motion-sky-tag">{safe_tag}</span>
            </div>
            <div class="cis-motion-hero-bottom-fade" aria-hidden="true"></div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def attach_parallax_controller() -> None:
    """Attach a lightweight passive scroll listener to drive multi-layer depth parallax."""
    script_html = """
        <script>
        (function () {
            try {
                const parentWin = window.parent;
                const parentDoc = parentWin && parentWin.document;
                if (!parentDoc) return;

                if (parentWin.__cisParallaxCleanup) {
                    parentWin.__cisParallaxCleanup();
                }

                let ticking = false;
                const getScrollY = () => {
                    const appView = parentDoc.querySelector('[data-testid="stAppViewContainer"]');
                    const mainEl = parentDoc.querySelector('[data-testid="stMain"]');
                    return Math.max(
                        parentWin.scrollY || 0,
                        appView ? appView.scrollTop : 0,
                        mainEl ? mainEl.scrollTop : 0,
                        parentDoc.documentElement ? parentDoc.documentElement.scrollTop : 0
                    );
                };

                const applyDepth = () => {
                    ticking = false;
                    const y = Math.min(getScrollY(), 900);
                    const roots = parentDoc.querySelectorAll('.cis-motion-root');
                    const skyPx = (y * 0.08).toFixed(2) + 'px';
                    const midPx = (y * 0.18).toFixed(2) + 'px';
                    const fgPx = (y * 0.34).toFixed(2) + 'px';
                    for (let i = 0; i < roots.length; i++) {
                        const node = roots[i];
                        node.style.setProperty('--cis-px-sky', skyPx);
                        node.style.setProperty('--cis-px-mid', midPx);
                        node.style.setProperty('--cis-px-fg', fgPx);
                    }
                };

                const onScroll = () => {
                    if (!ticking) {
                        ticking = true;
                        parentWin.requestAnimationFrame(applyDepth);
                    }
                };

                const targets = [
                    parentWin,
                    parentDoc,
                    parentDoc.querySelector('[data-testid="stAppViewContainer"]'),
                    parentDoc.querySelector('[data-testid="stMain"]'),
                ].filter(Boolean);

                targets.forEach((t) => t.addEventListener('scroll', onScroll, { passive: true }));
                parentWin.addEventListener('resize', onScroll, { passive: true });

                parentWin.__cisParallaxCleanup = () => {
                    targets.forEach((t) => t.removeEventListener('scroll', onScroll));
                    parentWin.removeEventListener('resize', onScroll);
                };

                applyDepth();
            } catch (err) {
                // Safe no-op under strict cross-origin sandboxes
            }
        })();
        </script>
        """
    if hasattr(st, "iframe"):
        st.iframe(script_html, height=1)
    else:
        components.html(script_html, height=0, width=0)


def render_antigravity_motion_layer(compact_hero: bool = False) -> None:
    """Render the complete encapsulated Antigravity Motion Layer (backdrop + hero + parallax)."""
    render_farm_backdrop()
    render_farm_hero(compact=compact_hero)
    attach_parallax_controller()
