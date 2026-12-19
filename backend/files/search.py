"""Find files on this Mac by name AND by what is inside them, without loading any of it into a model.

The index is macOS Spotlight's own (incremental, maintained by the system, covers file names and the text of PDFs, Office files, notes and
code, and scales to very large volumes, including external drives that are indexed). This module only
  * limits the search to folders you approved,
  * understands "pdf", "from last week", and several words in any order,
  * hides anything that looks like a secret (keys, .env, passwords, keychains) and build/cache noise,
  * ranks the results (name matches first, then newest),
  * and returns a few short lines. Nothing is read except a small snippet from small plain-text files, and no file content is sent anywhere."""
from __future__ import annotations

import datetime as dt
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from backend.memory.store import redact

STOP = set("a an the of to for and or in on at is are was were be it this that with my your our me about regarding related named called "
           "containing mentioning mention mentions file files document documents folder folders find search look locate show list all any "
           "some please from last week today yesterday month recent recently".split())

KIND_WORDS = {
    "pdf": ("pdf", "pdfs"),
    "image": ("image", "images", "photo", "photos", "picture", "pictures", "screenshot", "screenshots"),
    "video": ("video", "videos", "movie", "movies", "clip", "clips"),
    "audio": ("audio", "song", "songs", "recording", "recordings"),
    "spreadsheet": ("spreadsheet", "spreadsheets", "excel", "sheet", "sheets", "csv"),
    "presentation": ("presentation", "presentations", "slides", "slide", "deck", "decks", "keynote", "powerpoint"),
    "document": ("document", "documents", "doc", "docs", "word", "note", "notes", "text"),
    "code": ("code", "script", "scripts", "source"),
    "folder": ("folder", "folders", "directory", "directories"),
}
_KIND_PRED = {
    "pdf": 'kMDItemContentType == "com.adobe.pdf"',
    "image": 'kMDItemContentTypeTree == "public.image"',
    "video": 'kMDItemContentTypeTree == "public.movie"',
    "audio": 'kMDItemContentTypeTree == "public.audio"',
    "spreadsheet": '(kMDItemContentType == "org.openxmlformats.spreadsheetml.sheet" || kMDItemContentType == "com.microsoft.excel.xls" || '
                   'kMDItemContentType == "public.comma-separated-values-text" || kMDItemContentType == "com.apple.iwork.numbers.sffnumbers")',
    "presentation": '(kMDItemContentType == "org.openxmlformats.presentationml.presentation" || kMDItemContentType == "com.microsoft.powerpoint.ppt" || '
                    'kMDItemContentType == "com.apple.iwork.keynote.key")',
    "document": '(kMDItemContentTypeTree == "public.text" || kMDItemContentType == "com.adobe.pdf" || kMDItemContentType == "org.openxmlformats.wordprocessingml.document" || '
                'kMDItemContentType == "com.microsoft.word.doc" || kMDItemContentType == "com.apple.iwork.pages.sffpages" || kMDItemContentType == "public.rtf")',
    "code": 'kMDItemContentTypeTree == "public.source-code"',
    "folder": 'kMDItemContentType == "public.folder"',
}
_TIME_PRED = {
    "today": "kMDItemFSContentChangeDate >= $time.today",
    "yesterday": "(kMDItemFSContentChangeDate >= $time.today(-1) && kMDItemFSContentChangeDate < $time.today)",
    "this week": "kMDItemFSContentChangeDate >= $time.this_week",
    "last week": "(kMDItemFSContentChangeDate >= $time.this_week(-1) && kMDItemFSContentChangeDate < $time.this_week)",
    "this month": "kMDItemFSContentChangeDate >= $time.this_month",
    "last month": "(kMDItemFSContentChangeDate >= $time.this_month(-1) && kMDItemFSContentChangeDate < $time.this_month)",
    "recent": "kMDItemFSContentChangeDate >= $time.today(-14)",
}
TIME_RX = re.compile(r"\b(?:from |in |during |since )?(?:the )?(today|yesterday|this week|last week|this month|last month|recent(?:ly)?)\b")

# Never listed, never opened, never read: things that are secrets by their name or place.
SENSITIVE = re.compile(r"(^|/)(\.ssh|\.gnupg|\.aws|\.kube|\.docker|Keychains?)(/|$)|(^|/)\.env([./]|$)|(^|/)id_(rsa|ed25519|ecdsa|dsa)|"
                       r"\.(pem|key|p12|pfx|keychain|keychain-db|kdbx|ovpn|jks)$|(password|passwd|secret|credential|apikey|api_key|private[_ -]?key|token)", re.I)
NOISE = re.compile(r"/(node_modules|\.git|\.venv[^/]*|venv|__pycache__|\.cache|Library|\.Trash|site-packages|DerivedData|\.next|\.npm|\.gradle)(/|$)")
# Opening these would RUN something, so they are only ever revealed in Finder.
RUNNABLE = {".app", ".command", ".sh", ".zsh", ".bash", ".pkg", ".mpkg", ".dmg", ".scpt", ".scptd", ".workflow", ".action", ".terminal",
            ".tool", ".jar", ".exe", ".bat", ".pl", ".rb", ".py", ".php", ".ps1", ".vbs", ".wsf", ".msi", ".iso"}
TEXT_EXT = {".txt", ".md", ".markdown", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".csv", ".log", ".yaml", ".yml", ".html", ".css",
            ".swift", ".c", ".h", ".cpp", ".java", ".go", ".rs", ".sql", ".toml", ".ini", ".xml", ".rtf", ".tex", ".rst"}
MAX_SNIPPET_FILE = 1_500_000
MAX_LINES = 1500
TOKEN = re.compile(r"[\w+#.-]+")


@dataclass
class Hit:
    path: str
    name: str
    folder: str
    kind: str
    modified: float
    size: int
    snippet: str = ""
    by_name: bool = False

    @property
    def openable(self) -> bool:
        return Path(self.path).suffix.lower() not in RUNNABLE


def parse_query(text: str):
    """'vapt notes pdf from last week' -> (['vapt', 'notes'], 'pdf', 'last week')."""
    t = " ".join((text or "").lower().split())
    when = ""
    m = TIME_RX.search(t)
    if m:
        when = "recent" if m.group(1).startswith("recent") else m.group(1)
        t = (t[:m.start()] + " " + t[m.end():]).strip()
    kind, words = "", []
    for w in TOKEN.findall(t):
        w = w.strip(".-")
        if not w:
            continue
        k = next((k for k, ws in KIND_WORDS.items() if w in ws), "")
        if k and not kind and w not in ("note", "notes", "text", "word", "sheet", "sheets", "code", "source"):
            kind = k
            continue
        if w in STOP:
            continue
        words.append(w)
    return words[:6], kind, when


def human_size(n: int) -> str:
    for unit, div in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= div:
            return f"{n / div:.1f} {unit}".replace(".0 ", " ")
    return f"{n} B"


def human_date(ts: float, now: Optional[dt.datetime] = None) -> str:
    now = now or dt.datetime.now()
    d = dt.datetime.fromtimestamp(ts)
    days = (now.date() - d.date()).days
    if days == 0:
        return "today"
    if days == 1:
        return "yesterday"
    if 1 < days < 7:
        return d.strftime("%A")
    return d.strftime("%-d %b") if d.year == now.year else d.strftime("%-d %b %Y")


class FileSearch:
    def __init__(self, roots: Sequence[Path], run: Callable = subprocess.run, home: Optional[Path] = None):
        self.home = Path(home or Path.home())
        seen, self.roots = set(), []
        for r in roots:
            p = Path(r).expanduser().resolve()
            if p.exists() and p not in seen:
                seen.add(p)
                self.roots.append(p)
        self._run = run

    # -- guards ----------------------------------------------------------------------------------------------
    def inside(self, p: Path) -> bool:
        try:
            p = p.resolve()                                  # a symlink out of an approved folder does not count as inside it
        except OSError:
            return False
        return any(p == r or r in p.parents for r in self.roots)

    @staticmethod
    def allowed(path: str) -> bool:
        if SENSITIVE.search(path) or NOISE.search(path):
            return False
        return not any(part.startswith(".") and part not in (".", "..") for part in Path(path).parts)

    # -- query ---------------------------------------------------------------------------------------------
    @staticmethod
    def predicate(words: List[str], kind: str, when: str) -> str:
        parts = [f'(kMDItemFSName == "*{w}*"cd || kMDItemTextContent == "{w}*"cd)' for w in words]    # words are [\w+#.-] only: no quotes to break out of
        if kind:
            parts.append(_KIND_PRED[kind])
        if when:
            parts.append(_TIME_PRED[when])
        return " && ".join(parts)

    def search(self, query: str, kind: str = "", since: str = "", limit: int = 8) -> List[Hit]:
        words, qk, qw = parse_query(query)
        kind, since = kind or qk, since or qw
        if not (words or kind or since) or not self.roots:
            return []
        pred = self.predicate(words, kind, since)
        cmd = ["mdfind"]
        for r in self.roots:
            cmd += ["-onlyin", str(r)]
        try:
            out = self._run(cmd + [pred], capture_output=True, text=True, timeout=20).stdout or ""
        except (subprocess.TimeoutExpired, OSError):
            return []
        hits: List[Hit] = []
        for line in out.splitlines()[:3000]:
            if not line or not self.allowed(line) or not self.inside(Path(line)):
                continue
            try:
                st = os.stat(line)
            except OSError:
                continue
            name = Path(line).name
            by_name = bool(words) and all(w in name.lower() for w in words)
            hits.append(Hit(line, name, self._pretty_folder(Path(line).parent), kind or self._kind_of(line), st.st_mtime, st.st_size, "", by_name))
            if len(hits) >= 400:
                break
        now = dt.datetime.now().timestamp()
        hits.sort(key=lambda h: (not h.by_name, now - h.modified))
        top = hits[:limit]
        for h in top:
            h.snippet = self._snippet(h, words)
        return top

    def _pretty_folder(self, p: Path) -> str:
        try:
            return "~/" + str(p.relative_to(self.home))
        except ValueError:
            return str(p)

    @staticmethod
    def _kind_of(path: str) -> str:
        ext = Path(path).suffix.lower().lstrip(".")
        return ext or "file"

    @staticmethod
    def _snippet(h: Hit, words: List[str]) -> str:
        p = Path(h.path)
        if not words or p.suffix.lower() not in TEXT_EXT or h.size > MAX_SNIPPET_FILE:
            return ""
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for i, line in enumerate(f):
                    if i > MAX_LINES:
                        break
                    low = line.lower()
                    if any(w in low for w in words):
                        s = " ".join(line.split())[:120]
                        return redact(s) if s else ""
        except OSError:
            return ""
        return ""


def summarize(hits: List[Hit], query: str, total_note: str = "") -> str:
    """First line is what is SPOKEN; the lines after it are for the screen."""
    if not hits:
        return f"I found nothing for {query}." if query else "I found nothing."
    top = hits[0]
    first = (f"I found {len(hits)}{total_note}. The best match is {top.name}, from {human_date(top.modified)} in "
             f"{Path(top.folder).name or top.folder}. Say 'open the first one' to open it.") if len(hits) > 1 else \
            f"I found one: {top.name}, from {human_date(top.modified)} in {Path(top.folder).name or top.folder}."
    lines = [first]
    for i, h in enumerate(hits, 1):
        extra = f" · “{h.snippet}”" if h.snippet else ""
        runnable = " · reveal only" if not h.openable else ""
        lines.append(f"{i}. {h.name} · {h.folder} · {human_date(h.modified)} · {human_size(h.size)}{runnable}{extra}")
    return "\n".join(lines)
