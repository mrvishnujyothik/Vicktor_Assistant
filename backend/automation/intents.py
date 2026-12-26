"""Turn a spoken command into one *allowlisted* action. There is no path from speech to an
arbitrary shell command: every action is a fixed template with sanitised parameters."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

SAFE, CONFIRM = "safe", "confirm"          # CONFIRM = spoken yes/no before doing it
_PUNCT = re.compile(r"[^\w\s.:/'&@+-]")
FOLDERS = ("downloads", "documents", "desktop", "pictures", "movies", "music", "home")


@dataclass
class Action:
    kind: str
    risk: str = SAFE
    params: dict = field(default_factory=dict)
    describe: str = ""


# One key press each, matched by exact phrasing only (anything longer goes on to the model). Nothing here types text,
# presses Return, or closes, sends or deletes anything. Idea from the "instant commands" of walidboulanouar/freefall (MIT).
_SHORTCUTS = {
    "scroll_down": r"(?:scroll|page) down(?: a page)?", "scroll_up": r"(?:scroll|page) up(?: a page)?",
    "zoom_in": r"zoom in", "zoom_out": r"zoom out",
    "new_tab": r"(?:open (?:a )?)?new tab", "go_back": r"go back(?: a page)?", "go_forward": r"go forward",
    "reload": r"(?:reload|refresh)(?: (?:the|this) page)?", "find_on_page": r"find on (?:this |the )?page", "undo": r"undo(?: that)?",
}


def _shortcut(t: str):
    t = re.sub(r"^(?:please |can you |could you )+|(?: please)$", "", t)
    return next((name for name, pattern in _SHORTCUTS.items() if re.fullmatch(pattern, t)), None)


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", text.lower())).strip()


NUM = {"zero": 0, "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
       "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "full": 100, "half": 50}


def _number(s: str) -> Optional[int]:
    m = re.search(r"\b(\d{1,3})\b", s)
    if m:
        return max(0, min(100, int(m.group(1))))
    for w, v in NUM.items():
        if re.search(rf"\b{w}\b", s):
            return v
    return None


def _with_case(original: str, cleaned_tail: str) -> str:
    """The cleaned text is lower-cased and unpunctuated for matching; notes should keep what you actually said ('QA', 'Vicktor')."""
    words = cleaned_tail.split()
    if not words:
        return cleaned_tail
    rx = re.compile(r"[\W_]*".join(re.escape(w) for w in words), re.I)
    m = None
    for m in rx.finditer(original):
        pass                                                  # the last match: the tail of the sentence
    return m.group(0).strip(" .,!?;:") if m else cleaned_tail


_FILE_NOUNS = {"file", "files", "document", "documents", "doc", "docs", "pdf", "pdfs", "spreadsheet", "spreadsheets", "presentation", "presentations",
               "slides", "image", "images", "photo", "photos", "picture", "pictures", "screenshot", "screenshots", "video", "videos", "folder", "folders",
               "note", "notes", "recording", "recordings", "everything", "anything"}
_FILE_FILL = {"for", "up", "through", "in", "me", "all", "any", "every", "of", "the", "my", "your", "some", "a", "an"}


def _file_query(t: str) -> Optional[str]:
    """'find me all pdfs about nmap from last week' -> 'pdfs about nmap from last week' (the file search sorts out kind, words and time).
    None when this is not a request to look through files (so 'search for the best roadmap' stays a web search)."""
    w = t.split()
    if not w or w[0] not in ("find", "locate", "search", "look", "show", "list"):
        return None
    i = 1
    if w[0] == "show":
        if len(w) < 2 or w[1] != "me":
            return None
        i = 2
    start = i
    while i < len(w) and w[i] in _FILE_FILL:
        i += 1
    if i >= len(w):
        return None
    if w[i] not in _FILE_NOUNS:
        # "find MY vapt notes pdf from last week": the noun comes after the topic. Only when it is clearly the user's own ("my"), and only
        # for an unambiguous file word ("notes" is also an app, "best pdf converter" is a web question without "my").
        if "my" not in w[start:i] or not any(x in _FILE_NOUNS - {"note", "notes", "everything", "anything"} for x in w[i:i + 5]):
            return None
    rest = w[i:]
    if rest[0] in ("everything", "anything"):
        rest = rest[1:]
    return " ".join(rest)


def parse(text: str) -> Optional[Action]:
    original = text
    t = clean(text)
    if not t:
        return None
    if re.match(r"^(emergency stop|stop everything|abort)\b", t):
        return Action("emergency_stop", SAFE, describe="stopping everything")
    if NEGATED.match(t):
        return None
    if re.match(r"^(?:please |can you |could you )?remind me\b", t):
        import datetime as _dt
        from .reminders import parse_reminder
        got = parse_reminder(t, _dt.datetime.now())
        if got:
            return Action("add_reminder", SAFE, {"phrase": t}, "setting a reminder")      # the controller re-reads the time with its own clock
        return Action("reminder_help", SAFE, {}, "asking when")
    if re.match(r"^(?:what(?:'s| are| is)|list|show|read|any|do i have any) (?:me )?(?:my |the )?(?:upcoming )?reminders?\b", t):
        return Action("list_reminders", SAFE, {}, "reading your reminders")
    if re.match(r"^(?:clear|cancel|delete|remove) (?:all )?(?:of )?(?:my |the )?reminders?\b", t):
        return Action("clear_reminders", CONFIRM, {}, "clear all your reminders")                                      # "don't open it", "not taking any action", "no, close it": never turned into an action
    if re.match(r"^(?:analy[sz]e (?:your|the) (?:own )?performance|how (?:are|is|did) (?:you|it) (?:perform(?:ing)?|do(?:ing)?) (?:today|lately|this week)|how (?:are|is) your performance|"
                r"what (?:went wrong|mistakes did you make|did you get wrong)(?: today| lately| this week)?|find out why your (?:responses|answers) are (?:inaccurate|wrong|slow)|"
                r"(?:review|check) your (?:own )?performance)\b", t):
        return Action("performance", SAFE, {"which": "report"}, "reviewing my own performance")
    m = re.match(r"^(?:investigate|research|look into|find out why|find (?:me )?a better|work out why|plan (?:an? )?(?:improvement|fix) (?:for|to))\s*(.*)$", t)
    if m and re.search(r"\b(?:your|you|yourself|iss[- ]?\d+|engine|model|recogni[sz]\w*|response|responses|memory|voice|speech|latency|accura\w+|backlog|issue|problem|weakness)\b", t):
        return Action("daie_research", SAFE, {"ref": m.group(1).strip()[:160]}, "researching an improvement (reading my code, changing nothing)")
    m = re.match(r"^(?:develop|build|implement|prepare|stage)\s+(?:an?\s+|the\s+|that\s+|your\s+)?(?:improvements?|upgrades?|fix(?:es)?|candidates?|plans?)\b(?:\s+(?:for|of|to))?\s*(.*)$", t)
    if m and not re.search(r"\b(?:your|you|yourself|iss[- ]?\d+|plan[- ]?\d+|engine|model|recogni[sz]\w*|response|responses|memory|voice|speech|latency|accura\w+|backlog|issue|problem|weakness)\b", t):
        m = None                                       # "build a plan for my movie" is not about me
    m = m or re.match(r"^(?:develop|build|implement)\s+(iss[- ]?\d+)$", t)
    if m:
        return Action("daie_develop", CONFIRM, {"ref": m.group(1).strip()[:160]},
                      "build a candidate improvement in a separate copy, measure it, and stop without applying it")
    if re.match(r"^(?:show|list|what are) (?:me )?(?:your |the )?(?:improvement )?(?:plans|proposals)\b|^what (?:do|did) you (?:propose|plan)\b", t):
        return Action("daie_plans", SAFE, describe="listing my improvement plans")
    if re.match(r"^(?:show|tell|give) (?:me )?(?:your |the )?(?:complete |full |whole )?(?:evolution )?(?:history|evolution)\b|^show me what you(?:'ve| have)? improved\b|^what have you improved\b", t):
        return Action("daie_history", SAFE, describe="reading my evolution history")
    if re.match(r"^(?:what (?:can(?:'| )?t|cannot|can not) you (?:measure|detect|see|tell|judge) about yourself|what are your blind spots|what (?:do|did) you not know about your own performance)\b", t):
        return Action("performance", SAFE, {"which": "blind"}, "listing what I cannot measure about myself")
    if re.match(r"^(?:show|read|list|what(?:'s| is| are)) (?:me )?(?:your |my |the )?(?:improvement )?(?:backlog|open issues|weaknesses|known problems|known issues)\b", t):
        return Action("performance", SAFE, {"which": "backlog"}, "reading my improvement backlog")
    if re.match(r"^(?:what (?:can|all can) you do|what are your (?:capabilities|abilities|features|skills)|what (?:do you|can you) (?:really )?(?:know how to )?do|"
                r"list (?:your )?(?:capabilities|abilities|features)|show (?:me )?(?:your )?(?:capabilities|abilities))\b", t):
        return Action("capabilities", SAFE, {"which": "all"}, "checking what I can do")
    if re.match(r"^(?:what (?:can(?:'| )?t|cannot|can not) you do|what are your (?:limits|limitations|weaknesses)|what (?:don(?:'| )?t|do not) you (?:know|do)|"
                r"what (?:is|isn'?t) (?:not )?working|what is broken|show (?:me )?(?:your )?(?:limits|limitations))\b", t):
        return Action("capabilities", SAFE, {"which": "limits"}, "checking my limits")
    m = re.match(r"^(?:can|could|do) you (?:really )?(?:understand |speak |recogni[sz]e |read |use |access |send |post )?(kannada|gmail|email|github|social media)\b", t)
    if m:
        return Action("capabilities", SAFE, {"which": m.group(1)}, f"checking whether I can do {m.group(1)}")
    if re.search(r"\b(take|capture|grab) (a |the )?screenshot\b|\bscreenshot\b", t):
        return Action("screenshot", SAFE, describe="taking a screenshot")
    # -- what I have learned about you: read it, see its history, correct it, forget it --------------
    if re.match(r"^(?:what (?:do you|have you|did you) (?:know|learn(?:ed|t)?|remember) about me|what are my (?:preferences|favou?rites)|show (?:me )?my profile)$", t):
        return Action("profile", SAFE, {"which": "all"}, "reading what I know about you")
    m = re.match(r"^(?:what (?:was|were) my ([a-z' ]{2,40}?) (?:before|previously|earlier|last time)|what did i (?:say|tell you) my ([a-z' ]{2,40}?) (?:was|were))$", t)
    if m:
        return Action("profile", SAFE, {"which": "history", "slot": (m.group(1) or m.group(2)).strip()}, "looking at what I had before")
    if re.match(r"^(?:forget|delete|remove|erase) (?:that|what i (?:just )?(?:said|told you)|the last (?:thing|fact|preference))$", t):
        return Action("forget_last", SAFE, describe="forgetting what I just learned")
    m = re.match(r"^(?:forget|delete|erase|remove) (?:everything|all|anything) (?:you (?:know|have|remember|learned) )?(?:about|on|regarding) (?!me$)([a-z0-9' _-]{2,40})$", t)
    if m:
        return Action("forget_about", CONFIRM, {"topic": m.group(1).strip()}, f"forget everything about {m.group(1).strip()}")
    # -- shared memory (both assistants read and write the same notes) -------------------------------
    m = re.match(r"^(?:please )?(?:remember|save|store|note(?: down)?|make a note of|keep in mind)(?: this| the| my| that)?(?: (idea|decision|fact|note|task|problem|project))?"
                 r"(?: that|:|,)? ?(?:for (?:the )?([a-z0-9 _-]{2,30}?) project[:,]? )?(.{4,})$", t)
    if m and not re.match(r"^(?:i prefer|i like|always|never|you should|answer|speak|talk|be |call me|use )", m.group(3)):
        return Action("remember", SAFE, {"text": _with_case(original, m.group(3)), "kind": m.group(1) or "note", "project": (m.group(2) or "").strip() or None},
                      "saving that to memory")
    m = re.match(r"^(?:what (?:do you|did you|have you) (?:remember|save[d]?|store[d]?|note[d]?)(?: about| on)?|recall|search (?:your )?memory for|what did we (?:decide|say|discuss)(?: about| on)?|"
                 r"(?:do you )?remember(?: anything)? about|look up in (?:your )?memory)\s*(.*)$", t)
    if m and not re.search(r"how i like", t):
        return Action("recall", SAFE, {"query": m.group(1).strip() or "recent"}, "searching memory")
    m = re.match(r"^(?:forget|delete|remove) (?:memory|note) (?:number )?(\d{1,5})$", t)
    if m:
        return Action("forget_memory", SAFE, {"mem_id": int(m.group(1))}, f"deleting memory {m.group(1)}")
    if re.match(r"^(?:forget|delete|erase|clear) (?:everything|all)(?: of)?(?: your| my| the)? (?:memory|memories|notes)$|^(?:wipe|clear) (?:your |my )?memory$", t):
        return Action("forget_all_memories", CONFIRM, describe="delete every saved memory")
    m = re.match(r"^(?:correct|change|update|fix) (?:memory|note) (?:number )?(\d{1,5}) (?:to|so it says|saying) (.{4,})$", t)
    if m:
        return Action("correct_memory", SAFE, {"mem_id": int(m.group(1)), "text": _with_case(original, m.group(2))}, f"correcting memory {m.group(1)}")
    # -- teaching and self-improvement ------------------------------------------------------------
    m = re.match(r"^(?:please )?(?:learn|remember) that (.+)$|^(?:from now on|next time|going forward)[, ]+(.+)$", t)
    if m:
        what = m.group(1) or m.group(2)
        return Action("learn", SAFE, {"text": what}, "learning that")
    if re.match(r"^(?:what (?:have you|did you) learn(?:ed|t)?|what do you remember about how i like|show (?:me )?(?:your |the )?lessons|list (?:your |the )?lessons)\b", t):
        return Action("lessons", SAFE, describe="reading back what I've learned")
    m = re.match(r"^forget (?:lesson )?(?:number )?(\d{1,2})$", t)
    if m:
        return Action("forget", CONFIRM, {"which": int(m.group(1))}, f"forget lesson {m.group(1)}")
    if re.match(r"^forget (?:everything|all|what) (?:you(?:'ve| have)? )?(?:learn(?:ed|t)|taught|been taught)", t) or t in ("forget all lessons", "forget your lessons"):
        return Action("forget", CONFIRM, {"which": None}, "forget everything you've been taught")
    if re.match(r"^(?:that (?:was|is|wasn'?t|isn'?t)|you (?:got|were|misunderstood|are)|(?:wrong|incorrect|bad answer|not what i asked)|"
                r"too (?:slow|long|short|fast)|you (?:keep|always)|that'?s not (?:right|what))\b", t):
        return Action("feedback", SAFE, {"note": t}, "noting that for later")
    if re.match(r"^(?:(?:show|tell|give) (?:me )?(?:your |the )?(?:self.?improvement|autonomy|improvement) status|what are you working on|are you improving yourself|show (?:me )?(?:the )?daily digest|daily digest)\b", t):
        return Action("daie_control", SAFE, {"which": "digest" if "digest" in t else "status"}, "reading my self-improvement status")
    if re.match(r"^what (?:did|have) you (?:do|done) (?:on your own|while i (?:was|am) (?:away|gone|out))|^what did you do while i was (?:away|gone|out)\b", t):
        return Action("daie_control", SAFE, {"which": "away"}, "reading what I did while you were away")
    if re.match(r"^(?:stop|pause|halt) (?:the |your )?(?:self.?improvement|improving yourself|autonomy|idle work)$", t):
        return Action("daie_control", SAFE, {"which": "stop"}, "stopping all self-improvement")
    if re.match(r"^(?:resume|restart|continue|turn on|enable) (?:the |your )?(?:self.?improvement|improving yourself|autonomy|idle work)$", t):
        return Action("daie_control", SAFE, {"which": "resume"}, "explaining how to resume self-improvement")
    m = re.match(r"^(?:set|change|put|lower|raise) (?:your )?(?:autonomy|improvement) level(?: to)? ?(\d)?$", t)
    if m:
        return Action("daie_control", SAFE, {"which": "level", "n": int(m.group(1)) if m.group(1) else (-1 if t.startswith("lower") else 0)},
                      "checking whether that autonomy level is allowed")
    if re.match(r"^(?:what would you adjust|(?:show|propose|suggest) (?:me )?(?:an |the |your )?(?:adjustments?|tuning)|how long do you wait for me)\b", t):
        return Action("daie_adapt", SAFE, {"which": "show"}, "checking whether my waiting time needs adjusting")
    if re.match(r"^(?:apply|make|do) (?:the |that )?(?:adjustment|tuning)$", t):
        return Action("daie_adapt", CONFIRM, {"which": "apply"}, "adjust how long I wait for you to finish a thought (reversible)")
    if re.match(r"^(?:undo|revert|roll ?back) (?:the |your )?(?:last |latest )?(?:adjustment|tuning)$", t):
        return Action("daie_adapt", CONFIRM, {"which": "undo"}, "undo my last adjustment")
    if re.match(r"^(?:show|read|give|tell) (?:me )?(?:the |your )?(?:upgrade|candidate|improvement|deployment) (?:summary|proposal)$|^what (?:are you|do you want) (?:about )?to deploy\b", t):
        return Action("daie_summary", SAFE, describe="reading the summary of the staged upgrade")
    if re.match(r"^(?:test|evaluate|measure|check) (?:the |your )?(?:new |staged )?(?:upgrade|candidate|improvement|implementation)$", t):
        return Action("daie_test", SAFE, describe="measuring the staged upgrade against today's version")
    if re.match(r"^(?:(?:deploy|install|ship|roll out) (?:the |that |your )?(?:staged |new )?(?:upgrade|candidate|improvement|implementation)|apply (?:the |that )?(?:staged |new )?(?:upgrade|candidate))s?$", t):
        return Action("daie_deploy", CONFIRM, describe="deploy the staged upgrade (it was measured and shown to you)")
    if re.match(r"^(?:discard|drop|scrap|reject|throw away) (?:the |that |your )?(?:staged |new )?(?:upgrade|candidate|improvement|implementation)$", t):
        return Action("daie_discard", CONFIRM, describe="discard the staged upgrade")
    if re.match(r"^(?:approve|apply|accept|merge) (?:the |that |your )?(?:improvement|change|update)s?$", t):
        return Action("approve_improvement", CONFIRM, describe="apply the improvement that was waiting for your approval")
    if re.match(r"^(?:undo|roll ?back|revert) (?:the |your )?(?:last |latest )?(?:improvement|self.?improvement|change|upgrade)$", t):
        return Action("undo_improvement", CONFIRM, describe="undo the last improvement")
    m = re.match(r"^(?:improve|upgrade|fix|enhance|optimi[sz]e|self.?improve)(?: (?:yourself|your ?self|vicktor|doom|the assistant|the voice assistant))?(?: (?:so that|so|by|on|about|in|to|with|:|-))? ?(.*)$", t)
    if m and (re.match(r"^(?:improve|upgrade|fix|enhance|optimi[sz]e|self.?improve) (?:yourself|your ?self|vicktor|doom|the assistant|the voice assistant)\b", t)
              or t in ("improve", "self improve", "self improvement")):
        return Action("self_improve", CONFIRM, {"request": m.group(1).strip()},
                      "improve myself" + (f": {m.group(1)[:80]}" if m.group(1).strip() else " using what you've told me"))
    m = re.match(r"^(?:ask|tell|get|have|let) claude(?: code)? to (.+)$", t)
    if m:
        return _agent(m.group(1))
    if re.match(r"^(?:run|start|execute) (?:the |all |my )?(?:unit )?tests?\b", t):
        m = re.search(r"(?:in|for|on) (?:the )?([\w .-]+?)(?: project)?$", t)
        return Action("run_tests", CONFIRM, {"project": m.group(1) if m else ""}, "run the tests")
    if re.match(r"^(?:git status|what (?:has )?changed|show (?:me )?(?:the )?(?:git )?(?:status|changes|diff))\b", t):
        return Action("git_status", SAFE, describe="checking what changed")
    m = re.match(r"^(?:open|show) (?:me )?(?:the )?(first|second|third|fourth|fifth|top|1st|2nd|3rd|4th|5th|(?:number|result|file) (\d))(?: (?:one|file|result|document))?(?: in finder)?$", t)
    if m or re.match(r"^open (?:that|it|that one|that file)$", t):
        word = (m.group(1) if m else "first").split()[0]
        n = {"first": 1, "top": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}.get(word)
        n = n or int((m.group(2) if m and m.group(2) else 1))
        if t.endswith("in finder"):
            return Action("reveal_result", SAFE, {"n": n}, f"showing result {n} in Finder")
        return Action("open_result", SAFE, {"n": n}, f"opening result {n}")
    m = re.match(r"^(?:show|reveal) (?:it|that|that file|the file) in finder$", t)
    if m:
        return Action("reveal_result", SAFE, {"n": 1}, "showing it in Finder")
    q = _file_query(t)
    if q is not None:
        return Action("find_file", SAFE, {"name": q}, f"searching your files for {q or 'that'}")
    m = re.match(r"^(?:search|look)(?: through| in)? (?:all )?(?:my |the )?(?:files|documents|computer|mac|folders|drive)(?: for| about)? (.+)$", t)
    if m:
        return Action("find_file", SAFE, {"name": m.group(1)}, f"searching your files for {m.group(1)}")
    m = re.match(r"^(?:find|locate|search for) (?:the |my )?files? (?:named |called |with )?(.+)$", t)
    if m:
        return Action("find_file", SAFE, {"name": m.group(1)}, f"finding {m.group(1)}")
    m = re.match(r"^open (?:the |my )?file (?:named |called )?(.+)$", t)
    if m:
        return Action("open_file", SAFE, {"name": m.group(1)}, f"opening {m.group(1)}")
    if re.match(r"^(?:play|resume|pause|stop the music|next|skip|previous|go back)(?: (?:the |a )?(?:music|song|track|media|playback))?$", t) \
            and not re.match(r"^go back$", t):
        w = t.split()[0]
        return Action("media", SAFE, {"cmd": {"play": "play", "resume": "play", "pause": "pause", "stop": "pause",
                                              "next": "next", "skip": "next", "previous": "previous"}[w]},
                      "controlling playback")
    if re.match(r"^(?:minimi[sz]e|hide)(?: (?:this|the|current))?(?: window| app)?$", t):
        return Action("window", SAFE, {"cmd": "minimize"}, "minimising the window")
    if re.match(r"^(?:full ?screen|enter full ?screen|exit full ?screen|make it full ?screen)$", t):
        return Action("window", SAFE, {"cmd": "fullscreen"}, "toggling full screen")
    shortcut = _shortcut(t)
    if shortcut:
        return Action("shortcut", SAFE, {"name": shortcut}, shortcut.replace("_", " "))
    m = re.match(r"^(next|previous) tab$", t)
    if m:
        return Action("window", SAFE, {"cmd": m.group(1) + "_tab"}, f"going to the {m.group(1)} tab")
    m = re.match(r"^(?:type|dictate|write out) (.+)$", text.strip(), re.I)
    if m:
        return Action("type_text", CONFIRM, {"text": m.group(1).strip()}, "type that into the front app")
    if re.search(r"\bunmute\b", t):
        return Action("volume", SAFE, {"mute": False}, "unmuting")
    if re.search(r"\bmute\b", t):
        return Action("volume", SAFE, {"mute": True}, "muting")
    if re.search(r"\bvolume\b|\bturn (it|the sound) (up|down)\b|\b(louder|quieter)\b", t):
        n = _number(t)
        if n is not None and re.search(r"\b(set|to|at)\b", t):
            return Action("volume", SAFE, {"level": n}, f"setting volume to {n} percent")
        if re.search(r"\b(up|louder|increase|raise)\b", t):
            return Action("volume", SAFE, {"delta": 12}, "turning the volume up")
        if re.search(r"\b(down|quieter|lower|decrease|reduce)\b", t):
            return Action("volume", SAFE, {"delta": -12}, "turning the volume down")
    if re.search(r"\b(battery|system status|how is (the|my) (mac|computer))\b", t):
        return Action("status", SAFE, describe="checking the system")
    if re.match(r"^(lock|lock down) (the |my )?(screen|mac|computer)\b", t):
        return Action("lock", CONFIRM, describe="lock the screen")
    m = re.match(r"^(?:open|start|launch|run) claude code(?: (?:in|for|on) (?:the |my )?(.+?))?(?: project)?$", t)
    if m:
        return Action("claude_code", CONFIRM, {"project": (m.group(1) or "").strip()},
                      f"start Claude Code{' in ' + m.group(1) if m.group(1) else ''}")
    m = re.match(r"^(?:search|google|look up|search for|search google for|search the web for) (?:for )?(.+)$", t)
    if m:
        return Action("web_search", SAFE, {"query": m.group(1)}, f"searching for {m.group(1)}")
    m = re.match(r"^(?:open|go to|visit|browse to) (?:the )?(?:website |site |page )?((?:https?://)?[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/\S*)?)$", t)
    if m:
        return Action("open_url", SAFE, {"url": m.group(1)}, f"opening {m.group(1)}")
    m = re.match(r"^(?:open|show) (?:my |the )?(" + "|".join(FOLDERS) + r")(?: folder)?$", t)
    if m:
        return Action("open_folder", SAFE, {"folder": m.group(1)}, f"opening {m.group(1)}")
    m = re.match(r"^(?:create|make|add) (?:a |an )?(?:new )?folder (?:called |named )?(.+?)(?: (?:on|in) (?:my |the )?(desktop|documents|downloads))?$", t)
    if m:
        return Action("create_folder", SAFE, {"name": m.group(1), "where": m.group(2) or "documents"},
                      f"creating folder {m.group(1)}")
    m = re.match(r"^(?:take|create|make|write|add) (?:a |me a )?(?:new )?note(?: (?:that says|saying|called|about|to say)|:)? ?(.*)$", t)
    if m:
        return Action("note", SAFE, {"text": m.group(1)}, "saving a note")
    m = re.match(r"^(?:close|quit|exit|kill) (?:the )?(.+?)(?: app| application)?$", t)
    if m and (m.group(1) in SELF_NAMES):
        return None                                      # the assistant's own names are never an app
    if m and m.group(1) not in ("it", "this", "that"):
        return Action("quit_app", CONFIRM, {"app": m.group(1)}, f"quit {m.group(1)}")
    m = re.match(r"^(?:open|launch|start|switch to|bring up|go to) (?:the )?(.+?)(?: app| application)?$", t)
    if m and m.group(1) in SELF_NAMES:
        return None
    if m:
        return Action("open_app", SAFE, {"app": m.group(1)}, f"opening {m.group(1)}")
    if re.match(r"^(?:fix|create|build|write|refactor|add|implement|update|review|analy[sz]e|debug|document|generate|"
                r"improve|optimi[sz]e|explain|summari[sz]e|investigate|check|test)\b.*\b(code|project|repo|repository|bug|"
                r"tests?|function|file|app|script|module|readme|documentation|errors?)\b", t):
        return _agent(t)                                  # coding-style request: hand it to Claude Code
    return None


def _agent(task: str) -> Action:
    m = re.match(r"^(.*\S) (?:in|for|on|inside) (?:the |my )?([\w .-]+?)(?: project| repo| repository)?$", task)
    project = m.group(2) if m else ""
    return Action("agent_task", CONFIRM, {"task": task, "project": project},
                  f"have Claude Code do this: {task[:90]}")


YES = re.compile(r"^(yes|yeah|yep|yup|sure|confirm|confirmed|do it|go ahead|go for it|proceed|affirmative|please do|yes please|okay|ok|"
                 r"sounds good|that'?s right|correct|absolutely|of course)\b")
NO = re.compile(r"^(no|nope|cancel|don'?t|do not|negative|stop|abort|never ?mind|not now|not yet|no thanks|leave it|forget it|skip it|"
                r"hold on|wait|not)\b")
NEGATED = re.compile(r"^(?:please )?(?:don'?t|do not|never|not|no longer|no)\b")      # a sentence that starts by refusing is never an instruction
SELF_NAMES = {"bot", "the bot", "assistant", "vicktor", "victor", "vector", "doom", "yourself", "jarvis", "you", "do", "doo", "vic", "vick"}
