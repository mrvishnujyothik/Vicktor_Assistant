"""Executes allowlisted actions on the Mac. No shell strings: argument lists and fixed AppleScript
templates only; names are validated and files may only be created in approved folders."""
from __future__ import annotations

import datetime as dt
import difflib
import os
import re
import subprocess
import urllib.parse

from backend.policy import gateway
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
TERMINALS = {"terminal", "iterm2", "iterm", "warp", "ghostty", "kitty", "alacritty", "wezterm", "hyper", "tabby"}
PROTECTED_QUIT = {"finder", "terminal", "claude", "system settings", "activity monitor"}


class MacController:
    def __init__(self, approved_dirs: Optional[List[Path]] = None, projects: Optional[Dict[str, str]] = None,
                 run: Callable = subprocess.run, apps: Optional[List[str]] = None,
                 on_stop: Optional[Callable[[], None]] = None, now: Callable = dt.datetime.now,
                 agent=None, notify: Optional[Callable[[str], None]] = None, improver=None, developer=None, deployer=None, adapter=None, scheduler=None, kill=None, daie_settings=None, training=None, reminders=None, capabilities=None, insights=None, profile=None, researcher=None, evolution=None,
                 exchange: Optional[Callable[[], list]] = None, memory=None, search_dirs: Optional[List[Path]] = None):
        self.approved = [Path(p).expanduser().resolve() for p in (approved_dirs or
                         [HOME / "Documents", HOME / "Desktop", HOME / "Downloads", HOME / "Pictures"])]
        self.projects = {k.lower(): Path(v).expanduser() for k, v in (projects or {}).items()}
        self._run, self._apps, self.on_stop, self.now = run, apps, on_stop, now
        self.memory = memory
        from backend.files.search import FileSearch           # Spotlight, limited to the folders you approved (+ any you add for search)
        self.files = FileSearch(list(self.approved) + [Path(d) for d in (search_dirs or [])], run=run)
        self.last_hits: list = []                               # what "open the first one" refers to
        self.reminders = reminders
        self.agent, self.notify = agent, notify
        self.improver, self.training, self.exchange = improver, training, exchange or (lambda: [])
        self.capabilities = capabilities
        self.insights = insights
        self.profile = profile
        self.researcher, self.evolution = researcher, evolution
        self.developer = developer
        self.deployer = deployer
        self.adapter = adapter
        self.scheduler, self.kill, self.daie_settings = scheduler, kill, daie_settings

    # -- helpers -----------------------------------------------------------
    def installed_apps(self) -> List[str]:
        if self._apps is not None:
            return self._apps
        names = set()
        for d in APP_DIRS:
            if d.exists():
                names |= {p[:-4] for p in os.listdir(d) if p.endswith(".app")}
        return sorted(names)

    def protected_reason(self, act) -> Optional[str]:
        """If `act` would quit a protected app, say so now (before any yes/no question is asked)."""
        if getattr(act, "kind", "") in ("self_improve", "approve_improvement", "daie_develop", "daie_deploy") and self.improver is not None:
            ok, why = self.improver.enabled()                    # do not ask "shall I improve myself?" when the answer would be "I can't"
            return None if ok else "Self-improvement is switched off. " + why
        if getattr(act, "kind", "") not in ("quit_app", "open_app"):
            return None
        spoken = act.params.get("app", "")
        name = self.find_app(spoken)
        if name is None:                                   # a misheard word ("nail") must not become a yes/no question
            return f"I couldn't find an app called {spoken.strip(' .,!?')}."
        if act.kind == "quit_app" and name.lower() in PROTECTED_QUIT:
            return f"{name} is protected, so I can't close it."
        return None

    def find_app(self, spoken: str) -> Optional[str]:
        apps = {a.lower(): a for a in self.installed_apps()}
        s = spoken.lower().strip(" .,!?;:'\"")
        if s in apps:
            return apps[s]
        if len(s) < 3:
            return None                       # "do", "vi": a cut-off word is not an app name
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
        try:
            gateway.check_browse(url)
        except gateway.Blocked as e:
            return f"I won't open that: {e.reason}."
        self._ok("open", url)
        return "Opened it in your browser."

    def do_web_search(self, query: str) -> str:
        url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(query)
        try:
            gateway.check_browse(url)
        except gateway.Blocked as e:
            return f"I won't open that: {e.reason}."
        self._ok("open", url)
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

    # -- project work ----------------------------------------------------------
    def _project(self, name: str):
        if not self.projects:
            return None
        key = (name or "").lower().strip()
        if not key:
            return next(iter(self.projects.values()))
        return self.projects.get(key) or next((v for k, v in self.projects.items() if key in k), None)

    def do_agent_task(self, task: str, project: str = "") -> str:
        path = self._project(project)
        if path is None and project:                          # "in python" etc. was part of the task, not a project
            task, path = f"{task}", self._project("")
        if path is None or not path.is_dir():
            return "No approved project is set up for that."
        if self.agent is None:
            return "The coding agent isn't available."
        done = self.notify or (lambda msg: None)
        if not self.agent.start(task, path, done):
            return "I'm still working on the previous task."
        return f"On it. I'll report when it's done. Working in {path.name}."

    def do_run_tests(self, project: str = "") -> str:
        path = self._project(project)
        if path is None or not path.is_dir():
            return "No approved project is set up for that."
        py = path / ".venv" / "bin" / "python"
        r = self._run([str(py if py.exists() else "python3"), "-m", "pytest", "-q", "-x", "--no-header"],
                      capture_output=True, text=True, timeout=300, cwd=str(path))
        tail = [ln for ln in r.stdout.strip().splitlines() if ln.strip()][-1:] or ["no output"]
        return ("All tests passed. " if r.returncode == 0 else "Some tests failed. ") + tail[0][:120]

    def do_git_status(self, project: str = "") -> str:
        path = self._project(project)
        if path is None:
            return "No approved project is set up for that."
        out = self._run(["git", "-C", str(path), "status", "--short"], capture_output=True, text=True, timeout=15).stdout
        n = len([ln for ln in out.splitlines() if ln.strip()])
        return "There are no uncommitted changes." if n == 0 else f"{n} files have changed since the last commit."

    def _spotlight(self, name: str) -> List[str]:
        if not SAFE_NAME.match(name):
            return []
        hits: List[str] = []
        for d in self.approved:
            out = self._run(["mdfind", "-onlyin", str(d), "-name", name], capture_output=True, text=True, timeout=15).stdout
            hits += [h for h in out.splitlines() if h and self._inside_approved(Path(h))]
        return hits[:10]

    def do_find_file(self, name: str = "", kind: str = "", since: str = "") -> str:
        from backend.files.search import summarize
        if not (name.strip() or kind or since):
            return "What should I look for?"
        hits = self.files.search(name, kind=kind, since=since)
        self.last_hits = hits
        return summarize(hits, name.strip() or kind or since)

    def _open_hit(self, h) -> str:
        if not h.openable:                                      # an app, script or installer: showing it never runs it
            self._ok("open", "-R", h.path)
            return f"{h.name} could run code, so I showed it in Finder instead of opening it."
        self._ok("open", h.path)
        return f"Opening {h.name}."

    def do_open_file(self, name: str) -> str:
        hits = self.files.search(name, limit=1)
        if not hits:
            return f"I found no file called {name}."
        self.last_hits = hits
        return self._open_hit(hits[0])

    def _nth(self, n: int):
        if not self.last_hits:
            return None, "Search for something first, then I can open a result."
        if not 1 <= n <= len(self.last_hits):
            return None, f"There are only {len(self.last_hits)} results."
        return self.last_hits[n - 1], ""

    def do_open_result(self, n: int = 1) -> str:
        h, why = self._nth(int(n))
        return why if h is None else self._open_hit(h)

    def do_reveal_result(self, n: int = 1) -> str:
        h, why = self._nth(int(n))
        if h is None:
            return why
        self._ok("open", "-R", h.path)
        return f"Showing {h.name} in Finder."

    # -- media, windows, typing -----------------------------------------------
    def _front_app(self) -> str:
        return self._osa('tell application "System Events" to get name of first application process whose frontmost is true').stdout.strip()

    def do_media(self, cmd: str) -> str:
        for app in ("Spotify", "Music"):
            if self._ok("pgrep", "-x", app).returncode == 0:
                verb = {"play": "play", "pause": "pause", "next": "next track", "previous": "previous track"}[cmd]
                self._osa(f'tell application "{app}" to {verb}')
                return f"{cmd.capitalize()} on {app}."
        return "No music app is running."

    def do_window(self, cmd: str) -> str:
        keys = {"minimize": 'keystroke "m" using command down', "fullscreen": 'keystroke "f" using {command down, control down}',
                "next_tab": "key code 48 using control down", "previous_tab": "key code 48 using {control down, shift down}"}
        self._osa(f'tell application "System Events" to {keys[cmd]}')
        return "Done."

    def do_type_text(self, text: str) -> str:
        front = self._front_app()
        if front.lower() in TERMINALS:
            return f"I won't type into {front}; it could run commands."
        if len(text) > 300 or not all(c.isprintable() for c in text):
            return "That text is too long or has unusual characters."
        esc = text.replace("\\", "\\\\").replace('"', '\\"')
        self._osa(f'tell application "System Events" to keystroke "{esc}"')
        return f"Typed into {front or 'the front app'}."

    # -- instant keyboard shortcuts --------------------------------------------------------------------
    SHORTCUTS = {   # name -> (AppleScript key press, what to say)
        "scroll_down": ("key code 121", "Scrolling down."), "scroll_up": ("key code 116", "Scrolling up."),
        "zoom_in": ('keystroke "=" using command down', "Zooming in."), "zoom_out": ('keystroke "-" using command down', "Zooming out."),
        "new_tab": ('keystroke "t" using command down', "New tab."), "go_back": ('keystroke "[" using command down', "Going back."),
        "go_forward": ('keystroke "]" using command down', "Going forward."), "reload": ('keystroke "r" using command down', "Reloading."),
        "find_on_page": ('keystroke "f" using command down', "Find is open."), "undo": ('keystroke "z" using command down', "Undone."),
    }

    def do_shortcut(self, name: str) -> str:
        press, said = self.SHORTCUTS[name]
        front = self._front_app()
        if front.lower() in TERMINALS:
            return f"I won't press keys in {front}."
        self._osa(f'tell application "System Events" to {press}')
        return said

    # -- shared memory ---------------------------------------------------------------------------------
    def do_reminder_help(self) -> str:
        return "When should I remind you? Say, for example, remind me in twenty minutes to stretch."

    def do_add_reminder(self, phrase: str) -> str:
        if self.reminders is None:
            return "Reminders aren't set up."
        from .reminders import describe_when, parse_reminder
        got = parse_reminder(phrase, self.now())
        if got is None:
            return self.do_reminder_help()
        when, text = got
        self.reminders.add(when, text)
        return f"Okay, I'll remind you {describe_when(when, self.now())} to {text}."

    def do_list_reminders(self) -> str:
        rows = self.reminders.open() if self.reminders else []
        if not rows:
            return "You have no reminders."
        from .reminders import describe_when
        now = self.now()
        parts = [f"{t}, {describe_when(dt.datetime.fromtimestamp(d), now)}" for _, d, t in rows[:5]]
        return f"You have {len(rows)} reminder{'s' if len(rows) != 1 else ''}: " + "; ".join(parts) + "."

    def do_clear_reminders(self) -> str:
        n = self.reminders.clear() if self.reminders else 0
        return f"Cleared {n} reminder{'s' if n != 1 else ''}."

    def do_remember(self, text: str, kind: str = "note", project: Optional[str] = None) -> str:
        if self.memory is None:
            return "Memory isn't set up."
        r = self.memory.add(text, kind, project, source="voice")
        if not r["ok"]:
            return r["reason"]
        return "I already had that noted." if r.get("duplicate") else f"Saved as memory {r['id']}."

    def do_recall(self, query: str) -> str:
        if self.memory is None:
            return "Memory isn't set up."
        rows = self.memory.all(3) if query == "recent" else self.memory.search(query, 3)
        facts = []
        if query != "recent" and hasattr(self.memory, "recall_facts"):      # things you said in conversation live in long-term memory
            try:
                facts = [f.split(" | ")[0].strip() for f in self.memory.recall_facts(query)[:3]]      # drop Hindsight's "| When: | Involving:" tags
            except Exception:                                              # noqa: BLE001
                facts = []
        if not rows and facts:
            return "From our conversations: " + " ".join(f.rstrip(".") + "." for f in facts)
        if not rows:
            return "I don't have anything saved about that."
        if facts:
            return "Here's what I have. " + " ".join(f"Memory {r['id']}, {r['kind']}: {r['text']}." for r in rows) + " Also, from our conversations: " + " ".join(f.rstrip(".") + "." for f in facts)
        return "Here's what I have. " + " ".join(f"Memory {r['id']}, {r['kind']}: {r['text']}." for r in rows)

    def do_forget_memory(self, mem_id: int) -> str:
        if self.memory is None:
            return "Memory isn't set up."
        return f"Deleted memory {mem_id}." if self.memory.delete(mem_id) else "There's no memory with that number."

    def do_forget_all_memories(self) -> str:
        if self.memory is None:
            return "Memory isn't set up."
        n = self.memory.delete(None)
        facts = self.profile.clear() if self.profile is not None else 0
        return f"Deleted all {n} memories" + (f" and the {facts} thing{'s' if facts != 1 else ''} I had learned about you." if facts else ".")

    def do_profile(self, which: str = "all", slot: str = "") -> str:
        if self.profile is None:
            return "I'm not learning your preferences yet."
        return self.profile.history_text(slot) if which == "history" else self.profile.summary_text()

    def do_forget_last(self) -> str:
        gone = self.profile.forget_last() if self.profile is not None else None
        if gone is None:
            return "There's nothing recent to forget."
        back = " Your earlier answer is current again." if gone.get("supersedes") else ""
        return f"Forgotten: your {gone['slot']} was {gone['value']}.{back}"

    def do_forget_about(self, topic: str) -> str:
        """Deletes, and says exactly what it deleted. Notes and learned facts are matched by every word of the topic, never fuzzily."""
        if self.memory is None and self.profile is None:
            return "Memory isn't set up."
        words = re.findall(r"[a-z0-9]+", topic.lower())
        notes = [r for r in (self.memory.all(500) if self.memory is not None else []) if all(w in r["text"].lower() for w in words)]
        for r in notes:
            self.memory.delete(r["id"])
        facts = self.profile.forget_about(topic) if self.profile is not None else []
        n = len(notes) + len(facts)
        if not n:
            return f"I had nothing saved about {topic}."
        shown = [r["text"] for r in notes[:2]] + [f"your {f['slot']}: {f['value']}" for f in facts[:2]]
        out = f"Forgotten {n} thing{'s' if n != 1 else ''} about {topic}: " + "; ".join(shown) + ("; and more." if n > len(shown) else ".")
        if hasattr(self.memory, "recall_facts"):
            out += " Facts the long-term memory picked up from conversation can't be removed by topic; say 'forget everything' to clear it."
        return out

    def do_correct_memory(self, mem_id: int, text: str) -> str:
        if self.memory is None:
            return "Memory isn't set up."
        r = self.memory.update(mem_id, text)
        return f"Corrected memory {mem_id}." if r["ok"] else r["reason"]

    # -- teaching and self-improvement --------------------------------------------------------------
    def do_learn(self, text: str) -> str:
        if self.training is None:
            return "Learning isn't set up."
        why = self.training.add_lesson(text)
        return why or "Learned. I'll follow that from now on."

    def do_lessons(self) -> str:
        rows = self.training.lessons() if self.training else []
        if not rows:
            return "You haven't taught me anything yet. Say 'learn that' followed by what you want."
        last = "; ".join(r["text"] for r in rows[-3:])
        return f"I've learned {len(rows)} thing{'s' if len(rows) != 1 else ''}. The latest: {last}."

    def do_forget(self, which=None) -> str:
        n = self.training.forget(which) if self.training else 0
        return f"Forgotten: {n} lesson{'s' if n != 1 else ''}." if n else "There was nothing to forget."

    def do_feedback(self, note: str) -> str:
        if self.training is None:
            return ""
        self.training.add_feedback(note, self.exchange())
        n = len(self.training.pending_feedback())
        return f"Noted. That's {n} thing{'s' if n != 1 else ''} I'll work on when I improve myself."

    def do_performance(self, which: str = "report") -> str:
        """Real numbers from the recorded telemetry; first line spoken, the rest shown."""
        if self.insights is None:
            return "I'm not recording my performance yet, so I can't judge it."
        return {"backlog": self.insights.backlog_text, "blind": self.insights.blind_spots_text}.get(which, self.insights.report)()

    def do_daie_research(self, ref: str = "") -> str:
        """Phase 5: write a plan for one issue or topic. Reads code only; nothing is changed. The first line is spoken, the rest is shown."""
        if self.researcher is None:
            return "Improvement research isn't set up."
        ref = ref.strip()
        try:
            plan = self.researcher.plan(ref) if (not ref or self.researcher.find_issue(ref)) else self.researcher.plan(topic=ref)
        except LookupError as e:
            return str(e)
        return plan.text()

    def do_daie_develop(self, ref: str = "") -> str:
        """Phase 6: build a candidate for a plan in a separate copy and measure it. It is staged, never applied."""
        if self.developer is None:
            return "Staged development isn't set up."
        done = self.notify or (lambda msg: None)
        if not self.developer.start(ref.strip(), done):
            return "I'm still working on the previous development run."
        return "On it. I'll build it in a separate copy, run every test, measure it against today's version, and stop. Nothing will be applied."

    def _deploy_step(self, fn, working: str) -> str:
        if self.deployer is None:
            return "Deployment isn't set up."
        done = self.notify or (lambda msg: None)
        if not self.deployer.start(fn, done):
            return "I'm still working on the previous upgrade step."
        return "On it. " + working

    def do_daie_control(self, which: str = "status", n: int = 0) -> str:
        """Controls here can only make me MORE restricted. Resuming or raising a limit is for a person at the keyboard (scripts/daie.py)."""
        if self.scheduler is None or self.kill is None or self.daie_settings is None:
            return "Idle self-improvement isn't set up."
        if which == "digest":
            return self.scheduler.digest()
        if which == "away":
            return self.scheduler.away_summary()
        if which == "stop":
            self.kill.engage("stopped by voice")
            if self.improver is not None:
                self.improver.cancel()
            if self.developer is not None:
                self.developer.cancel()
            return "Stopped. All self-improvement is off until you run scripts/daie.py release at the keyboard."
        if which == "resume":
            return ("I can't resume it myself, and you can't relax a limit through me. At the keyboard run scripts/daie.py release"
                    if self.kill.is_on() else "Nothing is stopped. " + self.scheduler.status_text())
        if which == "level":
            cur = int(self.daie_settings.get("level"))
            target = cur - 1 if n < 0 else n
            if target < cur and target >= 1:
                return self.daie_settings.tighten("level", target) or f"Autonomy level is now {target}."
            if target == cur:
                return f"Autonomy level is already {cur}."
            return f"I can lower my autonomy level but never raise it. To raise it, run scripts/daie.py set level {target} at the keyboard."
        return self.scheduler.status_text()

    def do_daie_adapt(self, which: str = "show") -> str:
        if self.adapter is None:
            return "Self-adjustment isn't set up."
        if which == "apply":
            return self.adapter.apply(user_initiated=True)
        if which == "undo":
            return self.adapter.undo()
        return self.adapter.explain()

    def do_daie_summary(self) -> str:
        return self.deployer.summary() if self.deployer else "Deployment isn't set up."

    def do_daie_test(self) -> str:
        return self._deploy_step(self.deployer.test_candidate if self.deployer else None,
                                 "I'm running every test and measurement on the staged upgrade. It takes a couple of minutes.")

    def do_daie_deploy(self) -> str:
        return self._deploy_step(self.deployer.deploy if self.deployer else None,
                                 "I'll check the summary and measurements, leave a known-good tag, apply it, measure the live code, and roll back if it is unsafe.")

    def do_daie_discard(self) -> str:
        return self.deployer.discard() if self.deployer else "Deployment isn't set up."

    def do_daie_plans(self) -> str:
        if self.researcher is None:
            return "Improvement research isn't set up."
        rows = self.researcher.all()
        if not rows:
            return "I haven't written any improvement plans yet. Say 'investigate' followed by what to look into."
        return f"I have {len(rows)} plan(s), all proposals only:\n" + "\n".join(f"- {p.id} for {p.issue_id or p.topic[:40]} ({p.source}): {p.chosen.title}" for p in rows[-8:])

    def do_daie_history(self) -> str:
        return self.evolution.text() if self.evolution else "I'm not keeping an evolution history yet."

    def do_capabilities(self, which: str = "all") -> str:
        """Answers from the checked registry, never from memory: first line is spoken, the rest is shown on screen."""
        reg = self.capabilities
        if reg is None:
            return "I can't check my own abilities right now."
        if which == "limits":
            return reg.limitations()
        if which != "all":
            key = {"kannada": "stt_kn", "gmail": "email", "email": "email", "github": "github_ops", "social media": "social"}.get(which, which)
            s = reg.detail(key)
            if s is None:
                return "I'm not sure about that, so I won't claim it."
            what = {"available": "Yes.", "experimental": "Partly, and it is experimental.", "unavailable": "Not right now.", "planned": "No, that isn't built yet."}[s.status]
            return f"{what} {s.cap.limitations or s.reason or s.cap.description}".strip()
        st = reg.evaluate()
        rows = "\n".join(f"- {s.cap.name}: {s.status}" + (f", last tested {s.last_ok}" if s.last_ok else "") for s in st)
        return reg.summary() + "\n" + rows

    def do_self_improve(self, request: str = "") -> str:
        if self.improver is None:
            return "Self-improvement isn't set up."
        brief = request.strip()
        from_feedback = not brief
        if from_feedback:
            brief = (self.training.improvement_request() if self.training else None) or ""
            if not brief:
                return "You haven't told me anything to improve yet. Say what's wrong, or say 'improve yourself' followed by what you want."
        done = self.notify or (lambda msg: None)

        def finished(msg: str) -> None:
            if from_feedback and self.training and ("committed" in msg or "nothing that needed" in msg):
                self.training.mark_handled()
            done(msg)
        if not self.improver.start(brief, finished):
            return "I'm still working on the previous improvement."
        return "On it. I'll work in a separate copy, run every test, and only apply it if they all pass."

    def do_approve_improvement(self) -> str:
        return self.improver.approve().message if self.improver else "Self-improvement isn't set up."

    def do_undo_improvement(self) -> str:
        if self.deployer is not None:
            return self.deployer.rollback()
        return self.improver.undo_last().message if self.improver else "Self-improvement isn't set up."

    def do_emergency_stop(self) -> str:
        if self.agent is not None:
            self.agent.cancel()
        if self.improver is not None:
            self.improver.cancel()
        if self.developer is not None:
            self.developer.cancel()
        if self.on_stop:
            self.on_stop()
        return ""

