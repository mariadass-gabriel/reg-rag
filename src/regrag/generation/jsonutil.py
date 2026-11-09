"""Tolerant JSON extraction from LLM outputs."""
import json
import re


def extract_json(text: str) -> object | None:
    """Return the first parsable JSON object or array in `text`, else None."""
    for pattern in (r"\{.*\}", r"\[.*\]"):
        match = re.search(pattern, text, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
    return None
