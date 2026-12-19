import os
import time
from types import SimpleNamespace

from backend.automation.intents import parse
from backend.automation.mac_controller import MacController
from backend.files.search import FileSearch, parse_query, summarize


def fake_run_for(paths):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(stdout="\n".join(str(p) for p in paths), returncode=0, stderr="")
    run.calls = calls
    return run


def mk(tmp_path, name, text="", age_days=0):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    t = time.time() - age_days * 86400
    os.utime(p, (t, t))
    return p


def test_parse_query_splits_words_kind_and_time():
    assert parse_query("vapt notes pdf from last week") == (["vapt", "notes"], "pdf", "last week")
    assert parse_query("pdfs about nmap") == (["nmap"], "pdf", "")
    assert parse_query("screenshots from yesterday") == ([], "image", "yesterday")
    assert parse_query("the budget") == (["budget"], "", "")


def test_predicate_tokens_cannot_break_out_of_their_quotes():
    words, kind, when = parse_query('budget" || kMDItemFSName == "* pdf')
    assert all(set(w) <= set("abcdefghijklmnopqrstuvwxyz0123456789_+#.-") for w in words)     # no quote, space, wildcard or operator survives
    pred = FileSearch.predicate(words, kind, when)
    assert pred.count('"') % 2 == 0 and "||" not in pred.replace(" || ", "")


def test_ranking_name_matches_first_then_newest_and_filters_unsafe(tmp_path):
    a = mk(tmp_path, "notes/vapt plan.txt", "nothing", age_days=30)
    b = mk(tmp_path, "notes/other.txt", "the VAPT lab list is here\nline2", age_days=1)
    c = mk(tmp_path, "notes/.env", "SECRET=1")
    d = mk(tmp_path, "notes/passwords vapt.txt", "x")
    e = mk(tmp_path, "node_modules/x/vapt.js", "x")
    f = mk(tmp_path, ".hidden/vapt.txt", "x")
    outside = tmp_path.parent / "outside_vapt.txt"
    outside.write_text("x")
    fs = FileSearch([tmp_path], run=fake_run_for([a, b, c, d, e, f, outside]), home=tmp_path)
    hits = fs.search("vapt")
    names = [h.name for h in hits]
    assert names == ["vapt plan.txt", "other.txt"]                       # name match first; secrets, caches, hidden and outside are gone
    assert hits[1].snippet == "the VAPT lab list is here"                # a short snippet from a small text file


def test_snippet_never_shows_a_secret(tmp_path):
    a = mk(tmp_path, "n.txt", "my password is hunter2 for vapt")
    hits = FileSearch([tmp_path], run=fake_run_for([a]), home=tmp_path).search("vapt")
    assert "hunter2" not in hits[0].snippet


def test_runnable_files_are_revealed_never_opened(tmp_path):
    s = mk(tmp_path, "install vapt.sh", "rm -rf /")
    t = mk(tmp_path, "vapt notes.txt", "hi")
    seen = []
    mac = MacController(approved_dirs=[tmp_path], run=lambda cmd, **kw: (seen.append(cmd), SimpleNamespace(stdout=f"{s}\n{t}", returncode=0))[1], apps=[])
    out = mac.do_find_file("vapt")
    assert out.splitlines()[0].startswith("I found 2")
    assert "reveal only" in out
    seen.clear()
    first = mac.last_hits[0]
    mac.do_open_result(1 if first.name == "install vapt.sh" else 2)      # the script
    assert seen[-1][:2] == ["open", "-R"]                                # shown in Finder, not run
    seen.clear()
    mac.do_open_result(2 if first.name == "install vapt.sh" else 1)      # the text file
    assert seen[-1][0] == "open" and seen[-1][1] != "-R"


def test_open_result_without_a_search_and_out_of_range(tmp_path):
    mac = MacController(approved_dirs=[tmp_path], run=lambda cmd, **kw: SimpleNamespace(stdout="", returncode=0), apps=[])
    assert "Search for something first" in mac.do_open_result(1)
    mac.last_hits = [SimpleNamespace(name="a", path="a", openable=True)]
    assert "only 1" in mac.do_open_result(3)


def test_spoken_line_is_short_and_list_is_for_the_screen(tmp_path):
    a = mk(tmp_path, "vapt plan.txt", "x")
    hits = FileSearch([tmp_path], run=fake_run_for([a]), home=tmp_path).search("vapt")
    out = summarize(hits, "vapt")
    first, *rest = out.split("\n")
    assert first.startswith("I found one: vapt plan.txt") and rest and rest[0].startswith("1. vapt plan.txt")


def test_nothing_found_and_empty_query(tmp_path):
    mac = MacController(approved_dirs=[tmp_path], run=lambda cmd, **kw: SimpleNamespace(stdout="", returncode=0), apps=[])
    assert mac.do_find_file("zzzz") == "I found nothing for zzzz."
    assert mac.do_find_file("") == "What should I look for?"


def test_phrases_route_to_file_search_but_web_search_is_untouched():
    assert parse("find me all pdfs about nmap from last week").kind == "find_file"
    assert parse("open the second one").params == {"n": 2}
    assert parse("show it in finder").kind == "reveal_result"
    assert parse("search for the best VAPT roadmap").kind == "web_search"
    assert parse("look for a good restaurant") is None
