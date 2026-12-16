import re


def first_sentences(text: str, n: int = 4, limit: int = 600) -> str:
    """Trim a long answer to something pleasant to listen to."""
    flat = re.sub(r"[`*#>_]+", "", " ".join(text.split()))
    parts = re.split(r"(?<=[.!?])\s+", flat)
    return " ".join(parts[:n])[:limit]
