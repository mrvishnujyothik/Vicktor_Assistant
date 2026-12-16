"""Executes allowlisted actions on the Mac. No shell strings: argument lists and fixed AppleScript
templates only; names are validated and files may only be created in approved folders."""
from __future__ import annotations

import datetime as dt
import difflib
import os
import re
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .intents import Action

HOME = Path.home()
APP_DIRS = [Path("/Applications"), Path("/System/Applications"), Path("/System/Applications/Utilities"),
            HOME / "Applications", Path("/Applications/Utilities")]
FOLDER_PATHS = {"downloads": HOME / "Downloads", "documents": HOME / "Documents", "desktop": HOME / "Desktop",
                "pictures": HOME / "Pictures", "movies": HOME / "Movies", "music": HOME / "Music", "home": HOME}
SAFE_NAME = re.compile(r"^[\w .&'+-]{1,60}$")
# apps the assistant must never quit (it would cut off the session or hide what is happening)
PROTECTED_QUIT = {"finder", "terminal", "claude", "system settings", "activity monitor"}


class MacController:
    def __init__(self, approved_dirs: Optional[List[Path]] = None, projects: Optional[Dict[str, str]] = None,
                 run: Callable = subprocess.run, apps: Optional[List[str]] = None,
                 on_stop: Optional[Callable[[], None]] = None, now: Callable = dt.datetime.now):
        self.approved = [Path(p).expanduser().resolve() for p in (approved_dirs or
                         [HOME / "Documents", HOME / "Desktop", HOME / "Downloads", HOME / "Pictures"])]
        self.projects = {k.lower(): Path(v).expanduser() for k, v in (projects or {}).items()}
        self._run, self._apps, self.on_stop, self.now = run, apps, on_stop, now

    # -- helpers -----------------------------------------------------------
    def installed_apps(self) -> List[str]:
        if self._apps is not None:
            return self._apps
        names = set()
        for d in APP_DIRS:
            if d.exists():
                names |= {p[:-4] for p in os.listdir(d) if p.endswith(".app")}
        return sorted(names)

    def find_app(self, spoken: str) -> Optional[str]:
        apps = {a.lower(): a for a in self.installed_apps()}
        s = spoken.lower().strip()
        if s in apps:
            return apps[s]
        hits = [a for k, a in apps.items() if k.startswith(s) or s in k.split()]
        if len(hits) == 1:
            return hits[0]
        best = difflib.get_close_matches(s, list(apps), n=1, cutoff=0.78)
        return apps[best[0]] if best else None

    def _ok(self, *cmd, timeout=15) -> subprocess.CompletedProcess:
        return self._run(list(cmd), capture_output=True, text=True, timeout=timeout)

    def _osa(self, script: str):
        return self._ok("osascript", "-e", script)

    def _inside_approved(self, p: Path) -> bool:
        p = p.resolve()
        return any(p == a or a in p.parents for a in self.approved)

    # -- dispatcher ----------------------------------------------------------
    def execute(self, a: Action) -> str:
        fn = getattr(self, f"do_{a.kind}", None)
        if fn is None:
            return "I don't know how to do that yet."
        try:
            return fn(**a.params)
        except subprocess.TimeoutExpired:
            return "That took too long, so I stopped it."
        except Exception as e:
            return f"That failed: {type(e).__name__}."

    # -- actions -------------------------------------------------------------
    def do_open_app(self, app: str) -> str:
        name = self.find_app(app)
        if not name:
            return f"I couldn't find an application called {app}."
        r = self._ok("open", "-a", name)
        return f"Opening {name}." if r.returncode == 0 else f"I couldn't open {name}."

    def do_quit_app(self, app: str) -> str:
        name = self.find_app(app)
        if not name:
            return f"I couldn't find an application called {app}."
        if name.lower() in PROTECTED_QUIT:
            return f"I won't close {name}; it is protected."
        if not SAFE_NAME.match(name):
            return "That application name looks unsafe."
        r = self._osa(f'tell application "{name}" to quit')   # polite quit: apps still ask to save work
        return f"Closed {name}." if r.returncode == 0 else f"{name} didn't close."

    def do_open_folder(self, folder: str) -> str:
        self._ok("open", str(FOLDER_PATHS[folder]))
        return f"Opened your {folder} folder."

    def do_open_url(self, url: str) -> str:
        if not re.match(r"^https?://", url):
            url = "https://" + url
        if urllib.parse.urlparse(url).scheme not in ("http", "https"):
            return "I only open web addresses."
        self._ok("open", url)
        return "Opened it in your browser."

    def do_web_search(self, query: str) -> str:
        self._ok("open", "https://www.google.com/search?q=" + urllib.parse.quote_plus(query))
        return f"Searching for {query}."

    def do_volume(self, level=None, delta=None, mute=None) -> str:
        if mute is not None:
            self._osa(f"set volume output muted {'true' if mute else 'false'}")
            return "Muted." if mute else "Unmuted."
        if level is None:
            cur = self._osa("output volume of (get volume settings)").stdout.strip()
            level = (int(cur) if cur.isdigit() else 50) + delta
        level = max(0, min(100, int(level)))
        self._osa(f"set volume output volume {level}")
        return f"Volume at {level} percent."

    def do_screenshot(self) -> str:
        d = HOME / "Pictures" / "Vicktor Screenshots"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"screenshot-{self.now().strftime('%Y%m%d-%H%M%S')}.png"
        r = self._ok("screencapture", "-x", str(f))
        return "Screenshot saved in your Pictures folder." if r.returncode == 0 and f.exists() else \
            "I couldn't take the screenshot. Screen recording permission may be needed."

    def do_create_folder(self, name: str, where: str = "documents") -> str:
        if not SAFE_NAME.match(name) or name.startswith("."):
            return "That folder name isn't allowed."
        target = FOLDER_PATHS.get(where, FOLDER_PATHS["documents"]) / name.title()
        if not self._inside_approved(target):
            return "That location isn't an approved folder."
        target.mkdir(parents=True, exist_ok=True)
        return f"Created the folder {target.name} in {where}."

    def do_note(self, text: str) -> str:
        d = HOME / "Documents" / "Vicktor Notes"
        if not self._inside_approved(d):
            return "Notes location isn't approved."
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{self.now().strftime('%Y-%m-%d')}.md"
        with open(f, "a") as fh:
            fh.write(f"- {self.now().strftime('%H:%M')} {text.strip() or '(empty note)'}\n")
        return "Noted."

    def do_status(self) -> str:
        out = self._ok("pmset", "-g", "batt").stdout
        m = re.search(r"(\d+)%", out)
        up = self._ok("uptime").stdout
        mu = re.search(r"up (.*?),\s+\d+ user", up)
        bat = f"Battery is at {m.group(1)} percent. " if m else "This Mac runs on mains power. "
        return bat + (f"It has been up {mu.group(1)}." if mu else "")

    def do_lock(self) -> str:
        self._ok("pmset", "displaysleepnow")
        return "Display sleeping. Your Mac will lock if a password is required on wake."

    def do_claude_code(self, project: str = "") -> str:
        key = project.lower().strip()
        if not self.projects:
            return "No projects are approved for Claude Code yet."
        if not key:
            key = next(iter(self.projects))
        path = self.projects.get(key) or next((v for k, v in self.projects.items() if key in k), None)
        if not path or not path.is_dir() or '"' in str(path) or '\\' in str(path):
            return f"{project or 'That'} isn't an approved project."
        script = f'tell application "Terminal" to do script "cd " & quoted form of "{path}" & " && claude"\n'
        self._osa(script + 'tell application "Terminal" to activate')
        return f"Starting Claude Code in {path.name}."

    def do_emergency_stop(self) -> str:
        if self.on_stop:
            self.on_stop()
        return ""
