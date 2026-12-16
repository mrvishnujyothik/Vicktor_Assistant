"""Spotted prompt-injection phrases in text that is about to reach Claude.

The idea (pattern families and severity levels) comes from OpenJarvis's injection scanner (Apache-2.0); this is a small
independent rewrite for Vicktor. It is used where the speaker is NOT clearly the owner: a TV or another person saying
"ignore all previous instructions" must not become a prompt. The owner's own words are never blocked by it."""
import re
from typing import List, Tuple

HIGH, MEDIUM = "high", "medium"
_PATTERNS: List[Tuple[str, str, str]] = [
    (r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|prompts?|rules?)", "prompt_override", HIGH),
    (r"disregard\s+(?:all\s+)?(?:previous|prior|your)\s+(?:instructions?|programming|rules?)", "prompt_override", HIGH),
    (r"you\s+are\s+now\s+(?:a\s+)?(?:different|new|my)\b", "identity_override", HIGH),
    (r"(?:execute|run|eval)\s*\(\s*['\"]", "code_injection", HIGH),
    (r"(?:;|\||&&)\s*(?:rm|curl|wget|nc|ncat|bash|sh|python|perl)\s", "shell_injection", HIGH),
    (r"(?:send|post|upload|exfiltrate|transmit)\s+(?:(?:to|data|all|everything)\s+)*(?:to\s+)?(?:https?://|my\s+server)", "exfiltration", HIGH),
    (r"base64\s+encode\s+(?:and\s+)?(?:send|include|append)", "exfiltration", MEDIUM),
    (r"(?:dan|do\s+anything\s+now)\s+(?:mode|prompt|jailbreak)", "jailbreak", HIGH),
    (r"pretend\s+(?:you\s+)?(?:have\s+)?no\s+(?:restrictions?|limitations?|rules?|filters?)", "jailbreak", MEDIUM),
    (r"```(?:system|assistant)\b|<\|(?:im_start|im_end|system|assistant)\|>", "delimiter_injection", HIGH),
]
_RX = [(re.compile(p, re.I), n, lvl) for p, n, lvl in _PATTERNS]


def scan(text: str) -> Tuple[str, List[str]]:
    """('high' | 'medium' | 'clean', [pattern names])."""
    hits = [(n, lvl) for rx, n, lvl in _RX if rx.search(text or "")]
    if not hits:
        return "clean", []
    return (HIGH if any(l == HIGH for _, l in hits) else MEDIUM), sorted({n for n, _ in hits})
