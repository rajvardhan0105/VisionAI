"""
Dark-first Gradio Theme, Modern Studio CSS,
System Architecture SVG Diagram, and Client-Side JS Voice Engine for VisionAI.
"""

from __future__ import annotations

import gradio as gr


def build_visionai_theme() -> gr.themes.Base:
    """Build a unified dark-first Gradio Base theme using system fonts (zero external font calls)."""
    return gr.themes.Base(
        primary_hue="cyan",
        secondary_hue="indigo",
        neutral_hue="slate",
        spacing_size="sm",
        radius_size="md",
        font=("Segoe UI", "system-ui", "sans-serif"),
        font_mono=("Consolas", "monospace"),
    ).set(
        body_background_fill="#060b16",
        body_background_fill_dark="#060b16",
        body_text_color="#f1f5f9",
        body_text_color_dark="#f1f5f9",
        body_text_color_subdued="#94a3b8",
        body_text_color_subdued_dark="#94a3b8",
        background_fill_primary="#0b1222",
        background_fill_primary_dark="#0b1222",
        background_fill_secondary="#0f172a",
        background_fill_secondary_dark="#0f172a",
        border_color_primary="#1e293b",
        border_color_primary_dark="#1e293b",
        border_color_accent="#22d3ee",
        border_color_accent_dark="#22d3ee",
        color_accent="#22d3ee",
        color_accent_soft="rgba(34, 211, 238, 0.14)",
        color_accent_soft_dark="rgba(34, 211, 238, 0.14)",
        block_background_fill="#0d1526",
        block_background_fill_dark="#0d1526",
        block_border_color="#1e293b",
        block_border_color_dark="#1e293b",
        block_border_width="1px",
        block_border_width_dark="1px",
        block_label_background_fill="#131f38",
        block_label_background_fill_dark="#131f38",
        block_label_text_color="#38bdf8",
        block_label_text_color_dark="#38bdf8",
        block_title_text_color="#f8fafc",
        block_title_text_color_dark="#f8fafc",
        block_info_text_color="#94a3b8",
        block_info_text_color_dark="#94a3b8",
        input_background_fill="#080e1c",
        input_background_fill_dark="#080e1c",
        input_border_color="#24324a",
        input_border_color_dark="#24324a",
        input_border_color_focus="#22d3ee",
        input_border_color_focus_dark="#22d3ee",
        input_placeholder_color="#64748b",
        input_placeholder_color_dark="#64748b",
        button_primary_background_fill="linear-gradient(135deg, #0ea5e9, #4f46e5)",
        button_primary_background_fill_dark="linear-gradient(135deg, #0ea5e9, #4f46e5)",
        button_primary_background_fill_hover="linear-gradient(135deg, #22d3ee, #6366f1)",
        button_primary_background_fill_hover_dark="linear-gradient(135deg, #22d3ee, #6366f1)",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_primary_border_color="#0284c7",
        button_primary_border_color_dark="#0284c7",
        button_secondary_background_fill="#131f38",
        button_secondary_background_fill_dark="#131f38",
        button_secondary_background_fill_hover="#1e293b",
        button_secondary_background_fill_hover_dark="#1e293b",
        button_secondary_text_color="#e2e8f0",
        button_secondary_text_color_dark="#e2e8f0",
        button_secondary_border_color="#293a56",
        button_secondary_border_color_dark="#293a56",
        checkbox_background_color="#0b1222",
        checkbox_background_color_dark="#0b1222",
        checkbox_background_color_selected="#0ea5e9",
        checkbox_background_color_selected_dark="#0ea5e9",
        checkbox_border_color="#334155",
        checkbox_border_color_dark="#334155",
        checkbox_label_background_fill="#111a2e",
        checkbox_label_background_fill_dark="#111a2e",
        checkbox_label_background_fill_selected="rgba(34, 211, 238, 0.16)",
        checkbox_label_background_fill_selected_dark="rgba(34, 211, 238, 0.16)",
        checkbox_label_text_color="#e2e8f0",
        checkbox_label_text_color_dark="#e2e8f0",
        checkbox_label_text_color_selected="#67e8f9",
        checkbox_label_text_color_selected_dark="#67e8f9",
        table_even_background_fill="#0b1222",
        table_even_background_fill_dark="#0b1222",
        table_odd_background_fill="#0f172a",
        table_odd_background_fill_dark="#0f172a",
        table_border_color="#1e293b",
        table_border_color_dark="#1e293b",
        code_background_fill="#080e1c",
        code_background_fill_dark="#080e1c",
    )


CSS = """
/* -- VisionAI Obsidian Studio Design System -------------------------------- */
:root {
    --vai-bg: #050a14;
    --vai-surface: #0b1220;
    --vai-card: #0e172a;
    --vai-card-2: #121e36;
    --vai-cyan: #22d3ee;
    --vai-cyan-soft: rgba(34, 211, 238, 0.12);
    --vai-indigo: #6366f1;
    --vai-emerald: #10b981;
    --vai-text: #f1f5f9;
    --vai-muted: #94a3b8;
    --vai-subtle: #64748b;
    --vai-border: rgba(148, 163, 184, 0.14);
    --vai-border-accent: rgba(34, 211, 238, 0.28);
    --vai-glow: 0 0 28px rgba(34, 211, 238, 0.08);
    --vai-shadow: 0 10px 30px rgba(0, 0, 0, 0.32);
}

body,
.gradio-container {
    background: radial-gradient(ellipse 80% 50% at 10% -5%, rgba(14, 165, 233, 0.10), transparent 55%),
                radial-gradient(ellipse 65% 45% at 92% 0%, rgba(99, 102, 241, 0.10), transparent 50%),
                var(--vai-bg) !important;
    color: var(--vai-text) !important;
    max-width: 1480px !important;
    margin: 0 auto !important;
    padding: 12px 18px 20px 18px !important;
    font-size: var(--base-size, 15px) !important;
    -webkit-font-smoothing: antialiased;
}

/* -- Font size scaling (Accessibility) --------------------------------------- */
body.fs-normal { --base-size: 15px; }
body.fs-large { --base-size: 19px; }
body.fs-xlarge { --base-size: 23px; }

.gradio-container p,
.gradio-container label,
.gradio-container button,
.gradio-container input,
.gradio-container textarea,
#vai-task-radio label span {
    font-size: var(--base-size, 15px) !important;
}

/* -- High Contrast Mode (WCAG AAA Override) ---------------------------------- */
body.hc,
body.hc .gradio-container {
    background: #000000 !important;
    color: #ffffff !important;
    --vai-bg: #000000;
    --vai-card: #000000;
    --vai-card-2: #000000;
    --vai-text: #ffffff;
    --vai-muted: #fde047;
    --vai-border: #ffffff;
}
body.hc .vai-studio-header,
body.hc .vai-quick-bar,
body.hc .vai-diag-pill,
body.hc .vai-metric-card,
body.hc .block,
body.hc button,
body.hc input,
body.hc textarea,
body.hc #vai-status,
body.hc #vai-voice-indicator,
body.hc #vai-hardware-info {
    background: #000000 !important;
    color: #ffffff !important;
    border: 2px solid #ffffff !important;
    box-shadow: none !important;
}
body.hc button {
    color: #ffff00 !important;
}
body.hc .vai-hero-title {
    -webkit-text-fill-color: #ffff00 !important;
}

/* -- Unified Studio Top Deck (Header + Controls) ----------------------------- */
.vai-studio-header {
    background: linear-gradient(135deg, rgba(14, 23, 42, 0.94), rgba(11, 18, 32, 0.92));
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--vai-border-accent);
    border-radius: 14px;
    padding: 13px 18px;
    margin-bottom: 8px;
    box-shadow: var(--vai-glow), var(--vai-shadow);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
}
.vai-brand-row {
    display: flex;
    align-items: center;
    gap: 13px;
}
.vai-logo-mark {
    width: 44px;
    height: 44px;
    flex-shrink: 0;
    border-radius: 12px;
    background: linear-gradient(135deg, #0f1b33, #060b16);
    border: 1px solid rgba(34, 211, 238, 0.45);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 0 18px rgba(34, 211, 238, 0.18);
}
.vai-brand-block {
    display: flex;
    flex-direction: column;
    gap: 3px;
}
.vai-title-line {
    display: flex;
    align-items: center;
    gap: 9px;
    flex-wrap: wrap;
}
.vai-hero-title {
    font-size: calc(var(--base-size, 15px) * 1.42);
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(95deg, #ffffff 0%, #bae6fd 50%, #a5b4fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.vai-version-pill {
    font-family: Consolas, ui-monospace, monospace;
    font-size: 0.72em;
    font-weight: 700;
    color: #67e8f9;
    background: rgba(34, 211, 238, 0.10);
    border: 1px solid rgba(34, 211, 238, 0.32);
    padding: 2px 8px;
    border-radius: 999px;
    letter-spacing: 0.03em;
}
.vai-hero-sub {
    color: var(--vai-muted);
    font-size: calc(var(--base-size, 15px) * 0.82);
    letter-spacing: 0.005em;
}
.vai-badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 3px;
}
.vai-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: rgba(8, 14, 28, 0.78);
    border: 1px solid var(--vai-border);
    color: #cbd5e1;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.72em;
    font-weight: 600;
    letter-spacing: 0.015em;
}
.vai-dot {
    width: 6px;
    height: 6px;
    border-radius: 999px;
    display: inline-block;
    flex-shrink: 0;
}
.vai-dot-cyan { background: #22d3ee; box-shadow: 0 0 6px rgba(34, 211, 238, 0.7); }
.vai-dot-emerald { background: #10b981; box-shadow: 0 0 6px rgba(16, 185, 129, 0.7); }
.vai-dot-indigo { background: #818cf8; box-shadow: 0 0 6px rgba(129, 140, 248, 0.7); }
.vai-dot-amber { background: #f59e0b; box-shadow: 0 0 6px rgba(245, 158, 11, 0.7); }
.vai-dot-rose { background: #f43f5e; box-shadow: 0 0 6px rgba(244, 63, 94, 0.7); }
.vai-dot-violet { background: #c084fc; box-shadow: 0 0 6px rgba(192, 132, 252, 0.7); }

.vai-legend-bar {
    font-size: 0.77em;
    color: var(--vai-muted);
    margin: 2px 0 4px 0;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
}
.vai-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 5px;
}

.vai-footer {
    margin-top: 16px;
    padding: 12px 16px;
    border-top: 1px solid var(--vai-border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    color: var(--vai-subtle);
    font-size: 0.78em;
}
.vai-footer strong {
    color: #94a3b8;
}
.vai-toolbar-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}
.vai-toolbar-controls button {
    min-height: 36px !important;
    padding: 6px 12px;
    border-radius: 8px;
    border: 1px solid rgba(148, 163, 184, 0.25);
    background: #131f38;
    color: #e2e8f0;
    font-weight: 600;
    cursor: pointer;
    font-size: calc(var(--base-size, 15px) * 0.82) !important;
    transition: all 0.15s ease;
}
.vai-toolbar-controls button:hover {
    border-color: var(--vai-cyan);
    transform: translateY(-1px);
}
.vai-toolbar-controls button.vai-fs-active {
    background: #0ea5e9 !important;
    color: #ffffff !important;
    border-color: #22d3ee !important;
}
.vai-toolbar-controls .vai-btn-hc[aria-pressed="true"] {
    background: #facc15 !important;
    color: #000000 !important;
}
.vai-toolbar-controls .vai-btn-voice {
    background: linear-gradient(135deg, #0ea5e9, #4f46e5) !important;
    color: #ffffff !important;
    border: none !important;
    padding: 6px 16px;
    font-weight: 700;
}
.vai-toolbar-controls .vai-btn-voice.active {
    background: #ef4444 !important;
    animation: vai-pulse 1.8s infinite;
}
@keyframes vai-pulse {
    0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.65); }
    70% { box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }
    100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
}

/* -- Status & Voice Bars ----------------------------------------------------- */
#vai-status {
    background: linear-gradient(90deg, rgba(13, 21, 38, 0.98), rgba(15, 23, 42, 0.94));
    color: #e2e8f0 !important;
    padding: 10px 16px;
    border-radius: 10px;
    border: 1px solid rgba(34, 211, 238, 0.22);
    border-left: 4px solid var(--vai-cyan);
    font-size: calc(var(--base-size, 15px) * 0.88);
    font-weight: 600;
    margin-bottom: 10px;
}
#vai-voice-indicator {
    display: none;
    background: linear-gradient(90deg, #1e1b4b, #312e81);
    color: #e0e7ff !important;
    padding: 10px 16px;
    border-radius: 10px;
    border-left: 4px solid #818cf8;
    font-weight: 600;
    margin-bottom: 10px;
    align-items: center;
    gap: 10px;
}

/* -- Quick Command Chips Strip ----------------------------------------------- */
.vai-quick-bar {
    display: flex;
    gap: 7px;
    flex-wrap: wrap;
    padding: 8px 12px;
    margin-bottom: 10px;
    background: rgba(13, 21, 38, 0.85);
    border: 1px solid var(--vai-border);
    border-radius: 12px;
    align-items: center;
}
.vai-quick-label {
    font-size: 0.78em;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--vai-cyan);
    margin-right: 4px;
}
.vai-quick-btn {
    min-height: 32px !important;
    padding: 5px 11px;
    border-radius: 8px;
    border: 1px solid rgba(148, 163, 184, 0.20);
    background: #131f38;
    color: #e2e8f0 !important;
    cursor: pointer;
    font-weight: 600;
    font-size: calc(var(--base-size, 15px) * 0.78) !important;
    transition: all 0.15s ease;
}
.vai-quick-btn:hover {
    background: rgba(34, 211, 238, 0.14);
    border-color: var(--vai-cyan);
    color: #67e8f9 !important;
}

/* -- 2x4 Compact Interactive Mode Grid --------------------------------------- */
#vai-task-radio .wrap {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    gap: 7px !important;
}
#vai-task-radio label {
    margin: 0 !important;
    padding: 8px 10px !important;
    border-radius: 9px !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    background: #0a1120 !important;
    color: #cbd5e1 !important;
    cursor: pointer;
    transition: all 0.15s ease;
}
#vai-task-radio label:hover {
    border-color: rgba(34, 211, 238, 0.6) !important;
    background: #111c33 !important;
}
#vai-task-radio label.selected,
#vai-task-radio label:has(input:checked) {
    background: linear-gradient(135deg, rgba(14, 165, 233, 0.22), rgba(99, 102, 241, 0.22)) !important;
    border-color: #22d3ee !important;
    color: #67e8f9 !important;
    font-weight: 700 !important;
    box-shadow: 0 0 14px rgba(34, 211, 238, 0.16);
}

/* -- HUD & Diagnostic Pills -------------------------------------------------- */
#vai-hud-image {
    border: 1px solid rgba(34, 211, 238, 0.28) !important;
    border-radius: 14px !important;
    box-shadow: var(--vai-glow);
}
.vai-diag-pill-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
    gap: 8px;
    margin: 6px 0 8px 0;
}
.vai-diag-pill {
    background: #0d1526;
    border: 1px solid var(--vai-border);
    border-radius: 10px;
    padding: 8px 11px;
}
.vai-diag-pill-label {
    font-size: 0.70em;
    font-weight: 700;
    color: var(--vai-muted);
    text-transform: uppercase;
    letter-spacing: 0.4px;
}
.vai-diag-pill-val {
    font-size: 0.98em;
    font-weight: 800;
    color: var(--vai-text);
    margin-top: 2px;
}

#vai-caption textarea {
    font-size: calc(var(--base-size, 15px) * 1.06) !important;
    line-height: 1.55 !important;
    background: #080e1c !important;
    color: #f8fafc !important;
    border: 1px solid rgba(34, 211, 238, 0.24) !important;
}

#vai-task-info,
#vai-task-info textarea {
    background: #09101f !important;
    color: #94a3b8 !important;
    border: 1px solid var(--vai-border) !important;
    font-family: Consolas, monospace !important;
    font-size: calc(var(--base-size, 15px) * 0.80) !important;
}

/* -- Dashboard Metric Cards & Hardware Info ---------------------------------- */
.vai-metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
.vai-metric-card {
    background: linear-gradient(160deg, #0d1526, #0a1020);
    border: 1px solid var(--vai-border);
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
}
.vai-metric-label {
    font-size: 0.72em;
    font-weight: 700;
    color: var(--vai-muted);
    letter-spacing: 0.5px;
    margin-bottom: 4px;
}
.vai-metric-val {
    font-size: 1.48em;
    font-weight: 800;
    line-height: 1.2;
    margin-bottom: 3px;
}
.vai-metric-sub {
    font-size: 0.76em;
    color: var(--vai-muted);
}

#vai-hardware-info {
    background: #0d1526;
    border: 1px solid var(--vai-border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    color: var(--vai-muted) !important;
    font-size: 0.85em;
}
#vai-hardware-info strong {
    color: var(--vai-cyan) !important;
}

/* -- Architecture Panel ------------------------------------------------------ */
.vai-arch-card {
    background: #0b1222;
    border: 1px solid rgba(34, 211, 238, 0.25);
    border-radius: 14px;
    padding: 14px;
    margin-bottom: 14px;
}

/* -- Buttons & Tabs Polish --------------------------------------------------- */
.gradio-container button {
    border-radius: 9px !important;
    font-weight: 600 !important;
}
.tab-nav button.selected {
    color: var(--vai-cyan) !important;
    border-bottom: 2px solid var(--vai-cyan) !important;
}

.vai-kbd {
    display: inline-flex;
    align-items: center;
    padding: 2px 6px;
    background: #131f38;
    border: 1px solid rgba(148, 163, 184, 0.28);
    color: #67e8f9;
    border-radius: 4px;
    font-family: Consolas, monospace;
    font-size: 0.78em;
    font-weight: 700;
}

.sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border-width: 0;
}

.vai-hidden-bridge,
#vai-voice-cmd-val,
#vai-voice-cmd-btn {
    position: fixed !important;
    left: -9999px !important;
    top: -9999px !important;
    width: 1px !important;
    height: 1px !important;
    opacity: 0 !important;
    pointer-events: none !important;
    overflow: hidden !important;
    z-index: -100 !important;
}
"""

ARCHITECTURE_SVG_HTML = """
<div class="vai-arch-card">
  <div style="font-weight:700;color:#e2e8f0;margin-bottom:10px;font-size:0.93em;letter-spacing:0.01em;display:flex;align-items:center;gap:8px;">
    <span class="vai-dot vai-dot-cyan"></span>
    VisionAI Multimodal Architecture — End-to-End Inference &amp; Accessibility Pipeline
  </div>
  <svg viewBox="0 0 1120 210" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="VisionAI Pipeline Architecture">
    <defs>
      <linearGradient id="gBlue" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#0ea5e9" stop-opacity="0.22"/>
        <stop offset="100%" stop-color="#4f46e5" stop-opacity="0.18"/>
      </linearGradient>
      <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
        <path d="M0,0 L8,4 L0,8 Z" fill="#22d3ee"/>
      </marker>
    </defs>
    <rect x="0" y="0" width="1120" height="210" rx="12" fill="#070d1a" stroke="#1e293b" stroke-width="1"/>

    <!-- Stage 1 -->
    <rect x="18" y="34" width="155" height="140" rx="10" fill="#0d1526" stroke="#38bdf8" stroke-width="1.4"/>
    <text x="95" y="60" text-anchor="middle" fill="#67e8f9" font-size="13" font-weight="700" font-family="Segoe UI, system-ui, sans-serif">01  Input Capture</text>
    <text x="95" y="88" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">Live Webcam Stream</text>
    <text x="95" y="108" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">Image Upload / Demo</text>
    <text x="95" y="132" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="Segoe UI, system-ui, sans-serif">Web Speech Commands</text>
    <text x="95" y="150" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="Segoe UI, system-ui, sans-serif">Global Hotkeys</text>
    <line x1="173" y1="104" x2="202" y2="104" stroke="#22d3ee" stroke-width="1.8" marker-end="url(#arrow)"/>

    <!-- Stage 2 -->
    <rect x="204" y="34" width="170" height="140" rx="10" fill="#0d1526" stroke="#818cf8" stroke-width="1.4"/>
    <text x="289" y="60" text-anchor="middle" fill="#a5b4fc" font-size="13" font-weight="700" font-family="Segoe UI, system-ui, sans-serif">02  CV Preprocessing</text>
    <text x="289" y="88" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">IQA (Blur / Luma / RMS)</text>
    <text x="289" y="108" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">Gamma + LAB-CLAHE</text>
    <text x="289" y="128" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">Auto Skew Deskew</text>
    <text x="289" y="148" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="Segoe UI, system-ui, sans-serif">Dominant HSV Colors</text>
    <line x1="374" y1="104" x2="403" y2="104" stroke="#22d3ee" stroke-width="1.8" marker-end="url(#arrow)"/>

    <!-- Stage 3 -->
    <rect x="405" y="34" width="155" height="140" rx="10" fill="#0d1526" stroke="#fbbf24" stroke-width="1.4"/>
    <text x="482" y="60" text-anchor="middle" fill="#fde047" font-size="13" font-weight="700" font-family="Segoe UI, system-ui, sans-serif">03  Drift Gate</text>
    <text x="482" y="88" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">16x16 dHash (55%)</text>
    <text x="482" y="108" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">Structural MAD (25%)</text>
    <text x="482" y="128" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">HSV Bhattacharyya (20%)</text>
    <text x="482" y="150" text-anchor="middle" fill="#34d399" font-size="10" font-family="Segoe UI, system-ui, sans-serif">Skips &lt; 0.10 Drift</text>
    <line x1="560" y1="104" x2="589" y2="104" stroke="#22d3ee" stroke-width="1.8" marker-end="url(#arrow)"/>

    <!-- Stage 4 -->
    <rect x="591" y="24" width="190" height="160" rx="10" fill="url(#gBlue)" stroke="#22d3ee" stroke-width="1.8"/>
    <text x="686" y="50" text-anchor="middle" fill="#67e8f9" font-size="13" font-weight="700" font-family="Segoe UI, system-ui, sans-serif">04  Multimodal AI</text>
    <text x="686" y="76" text-anchor="middle" fill="#f8fafc" font-size="11" font-family="Segoe UI, system-ui, sans-serif">Florence-2-base (Beam-3)</text>
    <text x="686" y="96" text-anchor="middle" fill="#cbd5e1" font-size="10" font-family="Segoe UI, system-ui, sans-serif">Caption + Phrase Grounding</text>
    <text x="686" y="114" text-anchor="middle" fill="#cbd5e1" font-size="10" font-family="Segoe UI, system-ui, sans-serif">Open-Vocab + Segmentation</text>
    <text x="686" y="136" text-anchor="middle" fill="#f8fafc" font-size="11" font-family="Segoe UI, system-ui, sans-serif">RapidOCR PP-OCRv4 ONNX</text>
    <text x="686" y="156" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="Segoe UI, system-ui, sans-serif">Confidence-Gated IoS Fusion</text>
    <line x1="781" y1="104" x2="810" y2="104" stroke="#22d3ee" stroke-width="1.8" marker-end="url(#arrow)"/>

    <!-- Stage 5 -->
    <rect x="812" y="34" width="145" height="140" rx="10" fill="#0d1526" stroke="#34d399" stroke-width="1.4"/>
    <text x="884" y="60" text-anchor="middle" fill="#6ee7b7" font-size="13" font-weight="700" font-family="Segoe UI, system-ui, sans-serif">05  Spatial HUD</text>
    <text x="884" y="88" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">Clock Bearing &amp; Range</text>
    <text x="884" y="108" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">Corridor Safety Meters</text>
    <text x="884" y="128" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">Polar Ego Radar</text>
    <text x="884" y="148" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="Segoe UI, system-ui, sans-serif">2x2 CV Depth-Cue Board</text>
    <line x1="957" y1="104" x2="984" y2="104" stroke="#22d3ee" stroke-width="1.8" marker-end="url(#arrow)"/>

    <!-- Stage 6 -->
    <rect x="986" y="34" width="118" height="140" rx="10" fill="#0d1526" stroke="#f472b6" stroke-width="1.4"/>
    <text x="1045" y="60" text-anchor="middle" fill="#f9a8d4" font-size="13" font-weight="700" font-family="Segoe UI, system-ui, sans-serif">06  Audio UI</text>
    <text x="1045" y="88" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">Edge-TTS (31)</text>
    <text x="1045" y="108" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">SAPI5 Offline</text>
    <text x="1045" y="128" text-anchor="middle" fill="#cbd5e1" font-size="11" font-family="Segoe UI, system-ui, sans-serif">Web Speech</text>
    <text x="1045" y="148" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="Segoe UI, system-ui, sans-serif">ARIA + Export</text>
  </svg>
</div>
"""

HEAD_SCRIPTS = r"""
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 160 160'%3E%3Cdefs%3E%3ClinearGradient id='t' x1='14' y1='36' x2='106' y2='56' gradientUnits='userSpaceOnUse'%3E%3Cstop offset='0%25' stop-color='%230284c7'/%3E%3Cstop offset='48%25' stop-color='%2322d3ee'/%3E%3Cstop offset='100%25' stop-color='%23818cf8'/%3E%3C/linearGradient%3E%3ClinearGradient id='b' x1='14' y1='64' x2='106' y2='84' gradientUnits='userSpaceOnUse'%3E%3Cstop offset='0%25' stop-color='%23818cf8'/%3E%3Cstop offset='52%25' stop-color='%2322d3ee'/%3E%3Cstop offset='100%25' stop-color='%230284c7'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect x='2' y='2' width='156' height='156' rx='34' fill='%23091224' stroke='%2322d3ee' stroke-width='4'/%3E%3Cg transform='translate(20 20)'%3E%3Cpath d='M12 46 L60 15 L108 46 L108 55 L96 63 L85 55 L95 48 L60 26 L26 48 Z' fill='url(%23t)'/%3E%3Cpath d='M108 74 L60 105 L12 74 L12 65 L24 57 L35 65 L25 72 L60 94 L94 72 Z' fill='url(%23b)'/%3E%3Cpath d='M27 60 L60 39 L93 60 L60 81 Z' fill='none' stroke='%23091224' stroke-width='7' stroke-linejoin='round'/%3E%3Cpath d='M27 60 L60 39 L93 60 L60 81 Z' fill='url(%23t)'/%3E%3Cpath d='M42 60 L60 48.5 L78 60 L60 71.5 Z' fill='%23091224'/%3E%3Ccircle cx='60' cy='60' r='6.2' fill='%2322d3ee'/%3E%3Ccircle cx='60' cy='60' r='2.6' fill='%23091224'/%3E%3C/g%3E%3C/svg%3E" />
<script>
(function() {
    // Enforce VisionAI blue hexagon-eye favicon over Gradio's default orange favicon
    var vaiFavicon = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 160 160'%3E%3Cdefs%3E%3ClinearGradient id='t' x1='14' y1='36' x2='106' y2='56' gradientUnits='userSpaceOnUse'%3E%3Cstop offset='0%25' stop-color='%230284c7'/%3E%3Cstop offset='48%25' stop-color='%2322d3ee'/%3E%3Cstop offset='100%25' stop-color='%23818cf8'/%3E%3C/linearGradient%3E%3ClinearGradient id='b' x1='14' y1='64' x2='106' y2='84' gradientUnits='userSpaceOnUse'%3E%3Cstop offset='0%25' stop-color='%23818cf8'/%3E%3Cstop offset='52%25' stop-color='%2322d3ee'/%3E%3Cstop offset='100%25' stop-color='%230284c7'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect x='2' y='2' width='156' height='156' rx='34' fill='%23091224' stroke='%2322d3ee' stroke-width='4'/%3E%3Cg transform='translate(20 20)'%3E%3Cpath d='M12 46 L60 15 L108 46 L108 55 L96 63 L85 55 L95 48 L60 26 L26 48 Z' fill='url(%23t)'/%3E%3Cpath d='M108 74 L60 105 L12 74 L12 65 L24 57 L35 65 L25 72 L60 94 L94 72 Z' fill='url(%23b)'/%3E%3Cpath d='M27 60 L60 39 L93 60 L60 81 Z' fill='none' stroke='%23091224' stroke-width='7' stroke-linejoin='round'/%3E%3Cpath d='M27 60 L60 39 L93 60 L60 81 Z' fill='url(%23t)'/%3E%3Cpath d='M42 60 L60 48.5 L78 60 L60 71.5 Z' fill='%23091224'/%3E%3Ccircle cx='60' cy='60' r='6.2' fill='%2322d3ee'/%3E%3Ccircle cx='60' cy='60' r='2.6' fill='%23091224'/%3E%3C/g%3E%3C/svg%3E";
    function applyVaiFavicon() {
        try {
            var existing = document.querySelectorAll("link[rel*='icon']");
            existing.forEach(function(el) { if (el.href !== vaiFavicon) el.parentNode.removeChild(el); });
            if (!document.querySelector("link[rel='icon'][href^='data:image/svg+xml']")) {
                var link = document.createElement('link');
                link.rel = 'icon';
                link.type = 'image/svg+xml';
                link.href = vaiFavicon;
                document.head.appendChild(link);
            }
        } catch(e) {}
    }
    applyVaiFavicon();
    setTimeout(applyVaiFavicon, 250);
    setTimeout(applyVaiFavicon, 1200);
    console.log("[VisionAI] Initializing Voice Assistant & Accessibility Engine...");

    window.voiceAssistantActive = false;
    window.recognition = null;
    window.isAssistantSpeaking = false;
    var restartTimer = null;
    var netErrorCount = 0;
    var audioCtx = null;
    var lastAudioHref = "";
    var lastAudioElemSrc = "";
    var lastStatusSignature = "";
    var fallbackTimer = null;
    var wavePollTimer = null;
    var speakSafetyTimer = null;

    function unlockAudioContext() {
        try {
            if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            if (audioCtx.state === 'suspended') audioCtx.resume();
        } catch(e) {}
    }
    document.addEventListener('click', unlockAudioContext, { once: false });
    document.addEventListener('keydown', unlockAudioContext, { once: false });

    function setNativeInputValue(wrapperId, val) {
        var wrapper = document.getElementById(wrapperId);
        if (!wrapper) return false;
        var input = wrapper.querySelector('textarea, input');
        if (!input) return false;
        var proto = input.tagName === 'TEXTAREA'
            ? window.HTMLTextAreaElement.prototype
            : window.HTMLInputElement.prototype;
        var setter = Object.getOwnPropertyDescriptor(proto, 'value');
        if (setter && setter.set) {
            setter.set.call(input, val);
        } else {
            input.value = val;
        }
        input.dispatchEvent(new Event('input', { bubbles: true }));
        input.dispatchEvent(new Event('change', { bubbles: true }));
        return true;
    }

    window.setFontSize = function(cls) {
        document.body.classList.remove('fs-normal', 'fs-large', 'fs-xlarge');
        document.body.classList.add(cls);
        ['fs-normal', 'fs-large', 'fs-xlarge'].forEach(function(id) {
            var btn = document.getElementById('vai-' + id);
            if (btn) btn.classList.toggle('vai-fs-active', id === cls);
        });
        var label = cls === 'fs-xlarge' ? 'Extra large text' : (cls === 'fs-large' ? 'Large text' : 'Normal text');
        window.announce(label + ' enabled');
    };

    window.toggleHighContrast = function() {
        var enabled = document.body.classList.toggle('hc');
        var btn = document.getElementById('vai-hc-btn');
        if (btn) btn.setAttribute('aria-pressed', enabled ? 'true' : 'false');
        window.announce(enabled ? 'High contrast mode enabled' : 'High contrast mode disabled');
    };

    window.gradioBtn = function(id) {
        var el = document.getElementById(id);
        if (!el) return null;
        return el.tagName === 'BUTTON' ? el : el.querySelector('button');
    };

    window.clickGradioBtn = function(id) {
        unlockAudioContext();
        var btn = window.gradioBtn(id);
        if (btn) {
            btn.click();
            return true;
        }
        return false;
    };

    window.announce = function(msg) {
        var live = document.getElementById('aria-live-region');
        if (live) {
            live.textContent = msg;
            setTimeout(function() { live.textContent = ''; }, 1200);
        }
    };

    window.playChime = function(type) {
        try {
            unlockAudioContext();
            if (!audioCtx) return;
            var osc = audioCtx.createOscillator();
            var gain = audioCtx.createGain();
            osc.connect(gain);
            gain.connect(audioCtx.destination);
            var now = audioCtx.currentTime;
            if (type === 'start') {
                osc.frequency.setValueAtTime(440, now);
                osc.frequency.exponentialRampToValueAtTime(880, now + 0.15);
                gain.gain.setValueAtTime(0.12, now);
                gain.gain.exponentialRampToValueAtTime(0.01, now + 0.25);
                osc.start(now); osc.stop(now + 0.25);
            } else if (type === 'stop') {
                osc.frequency.setValueAtTime(660, now);
                osc.frequency.exponentialRampToValueAtTime(330, now + 0.15);
                gain.gain.setValueAtTime(0.12, now);
                gain.gain.exponentialRampToValueAtTime(0.01, now + 0.25);
                osc.start(now); osc.stop(now + 0.25);
            } else if (type === 'cmd') {
                osc.frequency.setValueAtTime(587, now);
                osc.frequency.setValueAtTime(880, now + 0.08);
                gain.gain.setValueAtTime(0.10, now);
                gain.gain.exponentialRampToValueAtTime(0.01, now + 0.2);
                osc.start(now); osc.stop(now + 0.2);
            }
        } catch(e) {}
    };

    window.speakAssistant = function(text, onComplete) {
        if (!('speechSynthesis' in window) || !text) {
            if (onComplete) onComplete();
            return;
        }
        try {
            window.speechSynthesis.cancel();
            window.isAssistantSpeaking = true;
            var utter = new SpeechSynthesisUtterance(text);
            utter.rate = 1.05;
            var finishFired = false;
            function finish() {
                if (finishFired) return;
                finishFired = true;
                setTimeout(function() {
                    window.isAssistantSpeaking = false;
                    if (onComplete) onComplete();
                }, 280);
            }
            utter.onend = finish;
            utter.onerror = finish;
            setTimeout(function() {
                if (window.speechSynthesis.speaking) window.speechSynthesis.resume();
            }, 5000);
            setTimeout(function() {
                window.speechSynthesis.speak(utter);
            }, 50);
        } catch(e) {
            window.isAssistantSpeaking = false;
            if (onComplete) onComplete();
        }
    };

    window.stopAllPageAudio = function() {
        clearTimeout(fallbackTimer);
        clearInterval(wavePollTimer);
        clearTimeout(speakSafetyTimer);
        var pauseBtn = document.querySelector('#vai-audio button[aria-label*="Pause" i]');
        if (pauseBtn) { try { pauseBtn.click(); } catch(e) {} }
        document.querySelectorAll('audio').forEach(function(a) {
            try { a.pause(); a.currentTime = 0; } catch(e) {}
        });
        if ('speechSynthesis' in window) window.speechSynthesis.cancel();
        window.isAssistantSpeaking = false;
    };

    window.sendBackendCommand = function(cmd) {
        if (!setNativeInputValue('vai-voice-cmd-val', cmd + '|' + Date.now())) {
            return;
        }
        setTimeout(function() { window.clickGradioBtn('vai-voice-cmd-btn'); }, 80);
    };

    window.selectRadioTask = function(taskName) {
        var container = document.getElementById('vai-task-radio');
        if (!container) return false;
        var labels = container.querySelectorAll('label');
        for (var i = 0; i < labels.length; i++) {
            var text = labels[i].textContent || labels[i].innerText || '';
            if (text.toLowerCase().includes(taskName.toLowerCase())) {
                var input = labels[i].querySelector('input[type="radio"]');
                if (input) {
                    if (!input.checked) input.click();
                } else {
                    labels[i].click();
                }
                return true;
            }
        }
        return false;
    };

    window.runQuickTask = function(taskName) {
        window.selectRadioTask(taskName);
        setTimeout(function() { window.clickGradioBtn('vai-describe-btn'); }, 160);
    };

    window.updateVoiceIndicator = function(msg) {
        var banner = document.getElementById('vai-voice-indicator');
        var text = document.getElementById('vai-voice-text');
        if (banner && text) {
            text.textContent = msg;
            banner.style.display = window.voiceAssistantActive ? 'flex' : 'none';
        }
    };

    window.updateVoiceBtnState = function() {
        var btn = document.getElementById('vai-voice-btn');
        var banner = document.getElementById('vai-voice-indicator');
        if (btn) {
            if (window.voiceAssistantActive) {
                btn.classList.add('active');
                btn.setAttribute('aria-pressed', 'true');
                btn.innerHTML = 'Voice: ON (V)';
                if (banner) banner.style.display = 'flex';
            } else {
                btn.classList.remove('active');
                btn.setAttribute('aria-pressed', 'false');
                btn.innerHTML = 'Voice Assistant (V)';
                if (banner) banner.style.display = 'none';
            }
        }
    };

    window.initRecognition = function() {
        var SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRecognition) return null;

        var rec = new SpeechRecognition();
        rec.continuous = true;
        rec.interimResults = false;
        rec.lang = 'en-US';

        rec.onstart = function() {
            if (!window.voiceAssistantActive) {
                try { rec.abort(); } catch(e) {}
                return;
            }
            window.updateVoiceIndicator('Listening... Say "Describe", "Read Text", "Navigation", "Find keys", or "Help"');
        };

        rec.onresult = function(event) {
            netErrorCount = 0;
            if (window.isAssistantSpeaking) return;
            var lastResult = event.results[event.results.length - 1];
            if (lastResult.isFinal) {
                window.handleVoiceCommand(lastResult[0].transcript.trim());
            }
        };

        rec.onerror = function(event) {
            if (event.error === 'no-speech') return;
            if (event.error === 'network' || event.error === 'aborted') {
                netErrorCount += 1;
                if (netErrorCount >= 3 && window.voiceAssistantActive) {
                    window.voiceAssistantActive = false;
                    clearTimeout(restartTimer);
                    window.updateVoiceBtnState();
                    var b = document.getElementById('vai-voice-indicator');
                    var t = document.getElementById('vai-voice-text');
                    if (b && t) {
                        t.textContent = '⚠️ Speech recognition unavailable (offline/blocked). Use Quick Actions.';
                        b.style.display = 'flex';
                    }
                }
                return;
            }
            if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
                window.voiceAssistantActive = false;
                clearTimeout(restartTimer);
                window.updateVoiceBtnState();
                window.speakAssistant("Microphone permission was blocked.");
            }
        };

        rec.onend = function() {
            if (window.voiceAssistantActive) {
                clearTimeout(restartTimer);
                restartTimer = setTimeout(function() {
                    if (window.voiceAssistantActive && window.recognition) {
                        try { window.recognition.start(); } catch(e) {}
                    }
                }, 300);
            }
        };
        return rec;
    };

    window.toggleVoiceAssistant = function() {
        var SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRecognition) {
            alert("Speech recognition requires Microsoft Edge or Google Chrome on http://127.0.0.1:7860. You can also use the Quick Actions bar.");
            return;
        }
        window.voiceAssistantActive = !window.voiceAssistantActive;
        clearTimeout(restartTimer);
        window.updateVoiceBtnState();

        if (window.voiceAssistantActive) {
            netErrorCount = 0;
            window.playChime('start');
            window.updateVoiceIndicator('Voice Assistant Starting...');
            window.speakAssistant("Voice assistant active. Say Describe, Read Text, Navigation, Find an object, or Help.");
            var startRec = function() {
                if (!window.voiceAssistantActive) return;
                if (!window.recognition) window.recognition = window.initRecognition();
                if (window.recognition) { try { window.recognition.start(); } catch(e) {} }
            };
            if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
                navigator.mediaDevices.getUserMedia({ audio: true }).then(function(stream) {
                    stream.getTracks().forEach(function(t) { t.stop(); });
                    startRec();
                }).catch(function() { startRec(); });
            } else {
                startRec();
            }
        } else {
            window.playChime('stop');
            window.speakAssistant("Voice assistant stopped.");
            if (window.recognition) {
                try { window.recognition.abort(); } catch(e) {
                    try { window.recognition.stop(); } catch(e2) {}
                }
            }
        }
    };

    window.handleVoiceCommand = function(rawTranscript) {
        var text = rawTranscript.toLowerCase().trim();
        if (!text) return;
        text = text.replace(/^(hey|hi|hello|ok|okay)?\s*(vision|visionai|assistant|computer|robot|gemini)\s*/i, '').trim();

        window.playChime('cmd');
        window.updateVoiceIndicator('Heard: "' + rawTranscript + '"');

        var searchMatch = text.match(/^(?:find|locate|where is|where are|search for|search|spot)\s+(.+)$/);
        if (searchMatch && searchMatch[1]) {
            var target = searchMatch[1].trim();
            setNativeInputValue('vai-search-query', target);
            window.selectRadioTask("Visual Search");
            window.speakAssistant("Searching for " + target, function() {
                setTimeout(function() { window.clickGradioBtn('vai-describe-btn'); }, 180);
            });
            return;
        }

        if (text.match(/^(navigation|hazard scan|hazard|obstacle|path clear|is path clear|walk)/)) {
            window.selectRadioTask("Navigation");
            window.speakAssistant("Scanning path for obstacles", function() {
                setTimeout(function() { window.clickGradioBtn('vai-describe-btn'); }, 180);
            });
            return;
        }

        if (text.match(/^(dense breakdown|dense scene|scan everything|full breakdown|all regions)/)) {
            window.selectRadioTask("Dense Scene");
            window.speakAssistant("Running dense scene breakdown", function() {
                setTimeout(function() { window.clickGradioBtn('vai-describe-btn'); }, 180);
            });
            return;
        }

        if (text.match(/^(describe scene|standard description|scene)\b/)) {
            window.selectRadioTask("Describe Scene");
            window.speakAssistant("Describing scene", function() {
                setTimeout(function() { window.clickGradioBtn('vai-describe-btn'); }, 180);
            });
            return;
        }

        if (text.match(/^(detailed description|detailed caption|detailed|more detail|tell me more|describe in detail)/)) {
            window.selectRadioTask("Detailed Description");
            window.speakAssistant("Generating detailed description", function() {
                setTimeout(function() { window.clickGradioBtn('vai-describe-btn'); }, 180);
            });
            return;
        }

        if (text.match(/^(quick caption|quick description|quick summary|brief description|summary|brief)/)) {
            window.selectRadioTask("Quick Caption");
            window.speakAssistant("Generating quick caption", function() {
                setTimeout(function() { window.clickGradioBtn('vai-describe-btn'); }, 180);
            });
            return;
        }

        if (text.match(/^(read text|read signs|read ocr|ocr|read words|what does it say|read this|read)\b/)) {
            window.selectRadioTask("Read Text");
            window.speakAssistant("Reading text with hybrid OCR", function() {
                setTimeout(function() { window.clickGradioBtn('vai-describe-btn'); }, 180);
            });
            return;
        }

        if (text.match(/^(detect objects|detect object|find objects|objects|what objects|what's around me|detect)\b/)) {
            window.selectRadioTask("Detect Objects");
            window.speakAssistant("Detecting objects", function() {
                setTimeout(function() { window.clickGradioBtn('vai-describe-btn'); }, 180);
            });
            return;
        }

        if (text.match(/^(describe|describe now|what do you see|what is this|look|capture|analyze)/)) {
            window.speakAssistant("Analyzing scene", function() {
                window.clickGradioBtn('vai-describe-btn');
            });
            return;
        }

        if (text.match(/^(what color|colors|lighting|lights on|is it dark)/)) {
            var pills = document.querySelectorAll('#vai-diag-strip .vai-diag-pill-val');
            var info = pills.length >= 4 ? pills[3].textContent : 'Run a capture first to inspect colors and lighting';
            window.speakAssistant("Scene lighting and colors: " + info);
            return;
        }

        if (text.match(/^(start realtime|realtime on|start real time|enable realtime|auto describe|start auto)/)) {
            var rtBtnStart = window.gradioBtn('vai-rt-btn');
            if (rtBtnStart && !rtBtnStart.innerText.toLowerCase().includes('stop')) {
                window.speakAssistant("Starting realtime mode", function() { rtBtnStart.click(); });
            } else {
                window.speakAssistant("Realtime mode is already active");
            }
            return;
        }

        if (text.match(/^(stop realtime|realtime off|stop real time|disable realtime|pause realtime|pause auto)/)) {
            var rtBtnStop = window.gradioBtn('vai-rt-btn');
            if (rtBtnStop && rtBtnStop.innerText.toLowerCase().includes('stop')) {
                window.speakAssistant("Stopping realtime mode", function() { rtBtnStop.click(); });
            } else {
                window.speakAssistant("Realtime mode is not currently running");
            }
            return;
        }

        if (text.match(/^(repeat|repeat last|say again|repeat that|once more)/)) {
            window.speakAssistant("Repeating", function() { window.clickGradioBtn('vai-repeat-btn'); });
            return;
        }

        if (text.match(/^(stop|stop audio|silence|quiet|cancel|mute|pause)/)) {
            window.stopAllPageAudio();
            window.clickGradioBtn('vai-stop-btn');
            window.speakAssistant("All audio stopped");
            return;
        }

        if (text.match(/^(next voice|change voice|switch voice|different voice)/)) {
            window.sendBackendCommand("CYCLE_VOICE");
            window.speakAssistant("Switching to next reader voice");
            return;
        }

        if (text.match(/^(bigger text|larger text|increase text|increase font|bigger font)/)) {
            window.setFontSize('fs-large');
            window.speakAssistant("Text size increased");
            return;
        }
        if (text.match(/^(extra large text|maximum text|huge text)/)) {
            window.setFontSize('fs-xlarge');
            window.speakAssistant("Text size set to extra large");
            return;
        }
        if (text.match(/^(normal text|reset text|default text|normal font)/)) {
            window.setFontSize('fs-normal');
            window.speakAssistant("Text size reset to normal");
            return;
        }
        if (text.match(/^(high contrast|toggle contrast|contrast)/)) {
            window.toggleHighContrast();
            var isHC = document.body.classList.contains('hc');
            window.speakAssistant(isHC ? "High contrast enabled" : "High contrast disabled");
            return;
        }
        if (text.match(/^(what time is it|what's the time|current time|time)/)) {
            var now = new Date();
            var timeStr = now.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
            window.speakAssistant("The current time is " + timeStr);
            return;
        }
        if (text.match(/^(stats|status|session stats|statistics)/)) {
            window.clickGradioBtn('vai-stats-refresh-btn');
            window.speakAssistant("Session statistics updated");
            return;
        }
        if (text.match(/^(help|commands|what can i say|voice commands)/)) {
            window.speakAssistant("VisionAI commands: Describe, Read Text, Detect Objects, Navigation, Dense Breakdown, Find keys, What Color, Start Realtime, Stop, Repeat, Next Voice, High Contrast, or Bigger Text.");
            return;
        }

        window.speakAssistant("I heard: " + rawTranscript + ". Say Help for available voice commands.");
    };

    document.addEventListener('keydown', function(e) {
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.isContentEditable) {
            return;
        }
        var key = e.key.toLowerCase();
        if (key === 'd') { e.preventDefault(); window.clickGradioBtn('vai-describe-btn'); }
        else if (key === 'r') { e.preventDefault(); window.clickGradioBtn('vai-rt-btn'); }
        else if (key === 'p') { e.preventDefault(); window.clickGradioBtn('vai-repeat-btn'); }
        else if (key === 'n') { e.preventDefault(); window.runQuickTask('Navigation & Hazard Scan'); }
        else if (key === 'o') { e.preventDefault(); window.runQuickTask('Read Text (Hybrid OCR)'); }
        else if (key === 'escape') {
            e.preventDefault();
            window.stopAllPageAudio();
            window.clickGradioBtn('vai-stop-btn');
        }
        else if (key === 'v') { e.preventDefault(); window.toggleVoiceAssistant(); }
    });

    document.addEventListener('click', function(e) {
        var btn = e.target.closest('button');
        if (!btn) return;
        if (btn.id === 'vai-voice-btn' || btn.classList.contains('vai-btn-voice')) {
            window.toggleVoiceAssistant();
            return;
        }
        var wrapper = btn.closest('[id]');
        if (!wrapper) return;
        if (wrapper.id === 'vai-describe-btn') window.announce('Analyzing scene');
        if (wrapper.id === 'vai-rt-btn') window.announce('Toggling realtime mode');
        if (wrapper.id === 'vai-repeat-btn') window.announce('Repeating last description');
        if (wrapper.id === 'vai-stop-btn') window.announce('Stopping all audio');
    });

    function trackWaveSurferPlayback() {
        clearInterval(wavePollTimer);
        clearTimeout(speakSafetyTimer);
        window.isAssistantSpeaking = true;
        var seenPlaying = false;
        var checks = 0;
        wavePollTimer = setInterval(function() {
            checks += 1;
            var pauseBtn = document.querySelector('#vai-audio button[aria-label*="Pause" i]');
            if (pauseBtn) {
                seenPlaying = true;
            } else if (seenPlaying || checks > 40) {
                clearInterval(wavePollTimer);
                setTimeout(function() { window.isAssistantSpeaking = false; }, 300);
            }
        }, 250);
        speakSafetyTimer = setTimeout(function() {
            clearInterval(wavePollTimer);
            window.isAssistantSpeaking = false;
        }, 18000);
    }

    function setupAudioMonitoring() {
        var observer = new MutationObserver(function() {
            var dlLink = document.querySelector('#vai-audio a[download][href]');
            if (dlLink && dlLink.href && dlLink.href !== lastAudioHref) {
                lastAudioHref = dlLink.href;
                clearTimeout(fallbackTimer);
                trackWaveSurferPlayback();
                return;
            }
            var audioElem = document.querySelector('#vai-audio audio');
            if (audioElem && audioElem.src && audioElem.src !== lastAudioElemSrc) {
                lastAudioElemSrc = audioElem.src;
                clearTimeout(fallbackTimer);
                window.isAssistantSpeaking = true;
                audioElem.onended = function() {
                    setTimeout(function() { window.isAssistantSpeaking = false; }, 300);
                };
                var p = audioElem.play();
                if (p !== undefined) {
                    p.catch(function() {
                        var box = document.querySelector('#vai-caption textarea');
                        if (box && box.value) window.speakAssistant(box.value);
                    });
                }
                return;
            }
            var statusEl = document.getElementById('vai-status');
            if (statusEl) {
                var ttsMode = statusEl.getAttribute('data-tts') || 'idle';
                var sig = ttsMode + '|' + (statusEl.textContent || '');
                if (sig !== lastStatusSignature) {
                    lastStatusSignature = sig;
                    if (ttsMode === 'pending' || ttsMode === 'idle') {
                        clearTimeout(fallbackTimer);
                    } else if (ttsMode === 'fallback') {
                        clearTimeout(fallbackTimer);
                        fallbackTimer = setTimeout(function() {
                            var captionBox = document.querySelector('#vai-caption textarea');
                            var textToSpeak = captionBox ? captionBox.value.trim() : '';
                            if (textToSpeak && !textToSpeak.startsWith("⏳")) {
                                window.speakAssistant(textToSpeak);
                            }
                        }, 150);
                    }
                }
            }
        });
        observer.observe(document.documentElement, {
            childList: true,
            subtree: true,
            attributes: true,
            attributeFilter: ['href', 'src', 'data-tts']
        });
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', setupAudioMonitoring);
    } else {
        setupAudioMonitoring();
    }
})();
</script>
"""
