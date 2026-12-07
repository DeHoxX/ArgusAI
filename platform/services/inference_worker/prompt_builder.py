"""Sanitized dynamic prompt & context builder for Tier 2 VLM and Site Profiler."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
INJECTION_PHRASES_RE = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions|system\s*prompt\s*override)", re.IGNORECASE
)


def sanitize_context_value(value: Any, max_len: int = 240) -> str:
    """Strip control chars, neutralize injection phrases, and cap length."""
    text = CONTROL_CHARS_RE.sub(" ", str(value))
    text = INJECTION_PHRASES_RE.sub("[redacted_untrusted_text]", text)
    text = " ".join(text.split())
    return text[:max_len]


def render_prompt_template(template_path: Path, context: dict[str, Any]) -> str:
    """Load prompt template and safely substitute {{ key }} placeholders without eval."""
    template = template_path.read_text(encoding="utf-8")
    rendered = template
    for key, val in context.items():
        clean_val = sanitize_context_value(val, max_len=500)
        rendered = rendered.replace(f"{{{{ {key} }}}}", clean_val)
        rendered = rendered.replace(f"{{{{{key}}}}}", clean_val)
    return rendered
