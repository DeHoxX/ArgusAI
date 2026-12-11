"""WCAG AA contrast tests for dark and light theme CSS tokens and graph palettes."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STYLES_CSS = ROOT / "platform" / "ui" / "src" / "styles.css"
GRAPH_TSX = ROOT / "platform" / "ui" / "src" / "components" / "NetworkGraphClone.tsx"
CM_LAYOUT_TS = ROOT / "platform" / "ui" / "src" / "components" / "contextMapLayout.ts"


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rel_luminance(hex_color: str) -> float:
    def _chan(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = _hex_to_rgb(hex_color)
    return 0.2126 * _chan(r) + 0.7152 * _chan(g) + 0.0722 * _chan(b)


def _contrast(fg: str, bg: str) -> float:
    l1 = _rel_luminance(fg)
    l2 = _rel_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _parse_css_block(css_text: str, selector: str) -> dict[str, str]:
    pattern = re.escape(selector) + r"\s*\{(.*?)\}"
    m = re.search(pattern, css_text, flags=re.DOTALL)
    assert m, f"Missing CSS block for {selector}"
    vars_found: dict[str, str] = {}
    for line in m.group(1).splitlines():
        vm = re.match(r"\s*(--[a-zA-Z0-9-]+)\s*:\s*([^;]+);", line)
        if vm:
            vars_found[vm.group(1)] = vm.group(2).strip()
    return vars_found


def test_styles_css_tokens_meet_wcag_aa():
    css = STYLES_CSS.read_text(encoding="utf-8")
    dark = _parse_css_block(css, ":root")
    light = _parse_css_block(css, '[data-theme="light"]')

    for theme_name, tokens in [("dark", dark), ("light", light)]:
        bg = tokens["--bg"]
        panel = tokens["--panel"]
        panel_elev = tokens["--panel-elev"]

        # Text contrast >= 4.5:1 across all surface backgrounds
        text_checks = [
            ("--text", bg),
            ("--text", panel),
            ("--text", panel_elev),
            ("--muted", bg),
            ("--muted", panel),
            ("--muted", panel_elev),
            ("--gold", bg),
            ("--gold", panel),
            ("--gold", panel_elev),
            ("--primary-fg", tokens["--gold"]),
            ("--step-done", bg),
            ("--step-done", panel),
            ("--sev-critical-fg", panel_elev),
            ("--sev-high-fg", panel_elev),
            ("--sev-medium-fg", panel_elev),
            ("--unverified-fg", panel_elev),
            ("--vlm-fg", bg),
            ("--vlm-fg", panel),
            ("--vlm-fg", panel_elev),
            ("--graph-label", bg),
        ]
        for fg_key, surf in text_checks:
            fg = fg_key if fg_key.startswith("#") else tokens[fg_key]
            # Handle literal bg token from primary-fg test
            bg_hex = surf if surf.startswith("#") else tokens[surf]
            ratio = _contrast(fg, bg_hex)
            assert ratio >= 4.5, (
                f"{theme_name} theme {fg_key}={fg} on {bg_hex} failed WCAG AA text 4.5:1 (got {ratio:.2f})"
            )

        # Non-text UI and SVG graphic contrast >= 3.0:1
        graphic_checks = [
            ("--edge-strong", bg),
            ("--edge-moderate", bg),
            ("--edge-weak", bg),
            ("--warn", bg),
            ("--border-strong", panel),
        ]
        for fg_key, surf in graphic_checks:
            fg = tokens[fg_key]
            ratio = _contrast(fg, surf)
            assert ratio >= 3.0, (
                f"{theme_name} theme {fg_key}={fg} on {surf} failed WCAG AA UI 3.0:1 (got {ratio:.2f})"
            )


def test_graph_light_and_dark_palettes_meet_wcag_ui_contrast():
    css = STYLES_CSS.read_text(encoding="utf-8")
    dark_bg = _parse_css_block(css, ":root")["--bg"]
    light_bg = _parse_css_block(css, '[data-theme="light"]')["--bg"]

    src = GRAPH_TSX.read_text(encoding="utf-8")

    # Verify all light-mode colors in CATEGORY_META_LIGHT, CLUSTER_COLORS_LIGHT, REL_COLORS_LIGHT,
    # FALLBACK_REL_PALETTE_LIGHT, and getThemeGraphColors(true) meet >= 3.0:1 on light canvas bg
    for block_name in [
        "CATEGORY_META_LIGHT",
        "CLUSTER_COLORS_LIGHT",
        "REL_COLORS_LIGHT",
        "FALLBACK_REL_PALETTE_LIGHT",
    ]:
        m = re.search(rf"{block_name}.*?=[\s\S]*?(?=\nconst |\nfunction )", src)
        assert m, f"Missing {block_name} in NetworkGraphClone.tsx"
        hexes = re.findall(r"#[0-9a-fA-F]{6}", m.group(0))
        assert hexes, f"No hex colors found in {block_name}"
        for hx in hexes:
            ratio = _contrast(hx, light_bg)
            assert ratio >= 3.0, f"{block_name} color {hx} vs light bg {light_bg} contrast {ratio:.2f} < 3.0"

    for block_name in [
        "CATEGORY_META_DARK",
        "CLUSTER_COLORS_DARK",
        "REL_COLORS_DARK",
        "FALLBACK_REL_PALETTE_DARK",
    ]:
        m = re.search(rf"{block_name}.*?=[\s\S]*?(?=\nconst |\nfunction )", src)
        assert m, f"Missing {block_name} in NetworkGraphClone.tsx"
        hexes = re.findall(r"#[0-9a-fA-F]{6}", m.group(0))
        assert hexes, f"No hex colors found in {block_name}"
        for hx in hexes:
            ratio = _contrast(hx, dark_bg)
            assert ratio >= 3.0, f"{block_name} color {hx} vs dark bg {dark_bg} contrast {ratio:.2f} < 3.0"


def test_context_map_run_and_concept_palettes_meet_wcag_aa():
    css = STYLES_CSS.read_text(encoding="utf-8")
    dark_bg = _parse_css_block(css, ":root")["--bg"]
    light_bg = _parse_css_block(css, '[data-theme="light"]')["--bg"]
    cm_src = CM_LAYOUT_TS.read_text(encoding="utf-8")

    # Light run palette against light canvas bg (>= 3.0:1) AND white inner glyph text (>= 4.5:1)
    m_light = re.search(r"RUN_PALETTE_LIGHT\s*=\s*\[(.*?)\];", cm_src, flags=re.DOTALL)
    assert m_light, "Missing RUN_PALETTE_LIGHT in contextMapLayout.ts"
    light_hexes = re.findall(r"#[0-9a-fA-F]{6}", m_light.group(1))
    assert len(light_hexes) >= 6
    for hx in light_hexes:
        assert _contrast(hx, light_bg) >= 3.0, f"Light run {hx} on {light_bg} failed 3.0:1"
        assert _contrast("#ffffff", hx) >= 4.5, f"White glyph #ffffff on light run {hx} failed 4.5:1"

    # Dark run palette against dark canvas bg (>= 3.0:1) AND dark inner glyph text (>= 4.5:1)
    m_dark = re.search(r"RUN_PALETTE_DARK\s*=\s*\[(.*?)\];", cm_src, flags=re.DOTALL)
    assert m_dark, "Missing RUN_PALETTE_DARK in contextMapLayout.ts"
    dark_hexes = re.findall(r"#[0-9a-fA-F]{6}", m_dark.group(1))
    assert len(dark_hexes) >= 6
    for hx in dark_hexes:
        assert _contrast(hx, dark_bg) >= 3.0, f"Dark run {hx} on {dark_bg} failed 3.0:1"
        assert _contrast("#0a0908", hx) >= 4.5, f"Dark glyph #0a0908 on dark run {hx} failed 4.5:1"

    # Concept neutral accents in both themes
    m_cd = re.search(r'CONCEPT_ACCENT_DARK\s*=\s*"(#[0-9a-fA-F]{6})"', cm_src)
    m_cl = re.search(r'CONCEPT_ACCENT_LIGHT\s*=\s*"(#[0-9a-fA-F]{6})"', cm_src)
    assert m_cd and m_cl
    assert _contrast(m_cd.group(1), dark_bg) >= 4.5
    assert _contrast(m_cl.group(1), light_bg) >= 4.5


def test_context_map_summary_card_tokens_meet_wcag_aa():
    """Verify Summary Card text/heading/chip foreground tokens on --panel & --panel-elev in both themes."""
    css = STYLES_CSS.read_text(encoding="utf-8")
    assert ".cm-summary-card" in css
    assert ".cm-summary-chip" in css
    for theme_name, block in [("dark", _parse_css_block(css, ":root")), ("light", _parse_css_block(css, '[data-theme="light"]'))]:
        panel = block["--panel"]
        panel_elev = block["--panel-elev"]
        assert _contrast(block["--text"], panel) >= 4.5, f"{theme_name} --text on --panel"
        assert _contrast(block["--text"], panel_elev) >= 4.5, f"{theme_name} --text on --panel-elev"
        assert _contrast(block["--muted"], panel_elev) >= 4.5, f"{theme_name} --muted on --panel-elev"
        assert _contrast(block["--gold"], panel_elev) >= 4.5, f"{theme_name} --gold on --panel-elev"
        assert _contrast(block["--danger"], panel) >= 4.5, f"{theme_name} --danger on --panel"
